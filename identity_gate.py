#!/usr/bin/env python3
"""
Identity gate — "is the person typing actually Andrew?"

Origin (2026-12-07): a family member used the logged-in Claude Code session,
Claude assumed it was Andrew, and asked a personal question drawn from private
memory. Claude has no way to know who is at the keyboard — anyone using the
laptop inherits the whole memory system. This module is the fix.

How it works:
  - A TOTP secret (authenticator app, RFC 6238, stdlib only) lives in
    .identity_secret (gitignored, chmod 600). TOTP rather than a passphrase
    on purpose: Claude Code saves every submitted prompt to
    ~/.claude/history.jsonl (up-arrow history), even ones a hook blocks — a
    static passphrase would be one up-arrow away for whoever sits down next.
    An expired 6-digit code in history is worthless.
  - Typing `unlock 123456` as a prompt verifies the CURRENT session. `lock`
    un-verifies it. recall_hook.py blocks both prompts, so they never reach
    the model's context at all.
  - Verification is per session_id and expires after IDLE_TIMEOUT of no
    prompts — the realistic threat is "walked away from the laptop," which is
    exactly an idle gap.
  - While unverified, SENSITIVE_TOPICS (local_config.py) are filtered out of
    recall() / recall_associative() / recall_cold() at the code level, not
    just by instruction — see locked_topics().
  - With no secret configured, the gate is fully inert (nothing locked, no
    status line), so a fresh clone of the public repo behaves exactly as
    before until someone runs `setup`.

Usage:
  .venv/bin/python identity_gate.py setup     # generate secret, print key for the authenticator app
  .venv/bin/python identity_gate.py status    # show current verification state

Run `setup` in a normal terminal, not via Claude Code's `!` prefix — `!`
output lands in the conversation transcript, and the key must not.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import struct
import sys
import time
from pathlib import Path

ROOT        = Path(__file__).resolve().parent
SECRET_FILE = ROOT / ".identity_secret"
STATE_FILE  = ROOT / ".identity_state.json"

TOTP_STEP        = 30          # seconds per code, the authenticator-app standard
TOTP_DIGITS      = 6
TOTP_WINDOW      = 1           # accept one step either side, for clock drift
MAX_FAILURES     = 5           # failed unlocks allowed per FAILURE_WINDOW before refusing outright
FAILURE_WINDOW   = 10 * 60

UNLOCK_RE = re.compile(r"^\s*unlock\s+(\d{6})\s*$", re.IGNORECASE)
LOCK_RE   = re.compile(r"^\s*lock\s*$", re.IGNORECASE)

# Real topic names stay in local_config.py (gitignored), same reasoning as
# EXCLUDE_TOPICS in recall_hook.py: naming them here would publish them.
try:
    from local_config import SENSITIVE_TOPICS
except ImportError:
    SENSITIVE_TOPICS = set()
try:
    from local_config import IDENTITY_IDLE_TIMEOUT as IDLE_TIMEOUT
except ImportError:
    IDLE_TIMEOUT = 2 * 60 * 60


# ── TOTP ────────────────────────────────────────────────────────────────────

def totp(secret_b32: str, counter: int) -> str:
    key = base64.b32decode(secret_b32 + "=" * (-len(secret_b32) % 8), casefold=True)
    digest = hmac.new(key, struct.pack(">Q", counter), hashlib.sha1).digest()
    offset = digest[-1] & 0x0F
    code = (struct.unpack(">I", digest[offset:offset + 4])[0] & 0x7FFFFFFF) % (10 ** TOTP_DIGITS)
    return f"{code:0{TOTP_DIGITS}d}"


def _load_secret() -> dict | None:
    if not SECRET_FILE.exists():
        return None
    return json.loads(SECRET_FILE.read_text())


def is_configured() -> bool:
    return SECRET_FILE.exists()


def verify_code(code: str, now: float | None = None) -> bool:
    """
    Constant-time check against the current step +/- TOTP_WINDOW. Each
    accepted counter is recorded, and any counter at or below it is rejected
    afterward — a code someone watched you type can't be replayed.
    """
    stored = _load_secret()
    if stored is None:
        return False
    current = int((now if now is not None else time.time()) // TOTP_STEP)
    for counter in range(current - TOTP_WINDOW, current + TOTP_WINDOW + 1):
        if counter <= stored.get("last_counter", -1):
            continue
        if hmac.compare_digest(totp(stored["secret"], counter), code):
            stored["last_counter"] = counter
            _write_private(SECRET_FILE, stored)
            return True
    return False


# ── session state ───────────────────────────────────────────────────────────

def _write_private(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(data, f)
    os.replace(tmp, path)


def _load_state() -> dict:
    if not STATE_FILE.exists():
        return {"current_session": "", "verified": {}, "failures": []}
    return json.loads(STATE_FILE.read_text())


def _expire_idle(state: dict, now: float) -> list[str]:
    expired = [sid for sid, v in state["verified"].items() if now - v["last_seen"] > IDLE_TIMEOUT]
    for sid in expired:
        del state["verified"][sid]
    return expired


def is_unlocked(now: float | None = None) -> bool:
    """
    True if the session that sent the most recent prompt is verified and not
    idle-expired. memory_store.py has no session_id of its own, so "current"
    means whichever session recall_hook.py saw last — accurate for one
    interactive session at a time, which is how this machine is used.
    """
    if not is_configured():
        return True
    now = now if now is not None else time.time()
    state = _load_state()
    entry = state["verified"].get(state.get("current_session", ""))
    return bool(entry) and now - entry["last_seen"] <= IDLE_TIMEOUT


def locked_topics() -> set[str]:
    """Topics recall must hide right now. Fails closed: any error locks everything sensitive."""
    try:
        return set() if is_unlocked() else set(SENSITIVE_TOPICS)
    except Exception:
        return set(SENSITIVE_TOPICS)


def _status_line(verified: bool, expired_here: bool) -> str:
    if verified:
        return "[Identity] VERIFIED — this session is Andrew (TOTP). Sensitive memory unlocked."
    lines = [
        "[Identity] NOT VERIFIED — can't confirm the person typing is Andrew; it may be "
        "family or anyone else at his laptop.",
        "Sensitive memory topics are locked at the code level (recall() filters them). Do not share "
        "Andrew's or his family's personal details (health, faith, family, finances, relationships) "
        "from memory or from earlier in this conversation, don't ask personal questions built on them, "
        "and don't jot() personal facts as Andrew's. General help is fine.",
        "If that kind of context is needed, ask them to type `unlock <6-digit code>` from Andrew's "
        "authenticator app.",
    ]
    if expired_here:
        lines.insert(1, "Verification for this session EXPIRED after inactivity — anything personal "
                        "already in this conversation is off-limits until re-verified.")
    return "\n".join(lines)


def handle_prompt(session_id: str, prompt: str, now: float | None = None) -> dict:
    """
    Called by recall_hook.py on every prompt, before anything else.
    Returns {"block": reason} for unlock/lock commands (the hook must block
    the prompt so it never reaches the model), otherwise {"context": line}
    with the status line to inject ("" when the gate isn't configured).
    """
    if not is_configured():
        return {"context": ""}

    now = now if now is not None else time.time()
    state = _load_state()
    expired = _expire_idle(state, now)
    state["current_session"] = session_id
    state["failures"] = [t for t in state.get("failures", []) if now - t < FAILURE_WINDOW]

    result: dict
    if m := UNLOCK_RE.match(prompt):
        if len(state["failures"]) >= MAX_FAILURES:
            result = {"block": "Identity: too many failed codes — try again in a few minutes."}
        elif verify_code(m.group(1), now):
            state["verified"][session_id] = {"verified_at": now, "last_seen": now}
            state["failures"] = []
            result = {"block": "Identity verified ✓ — sensitive memory unlocked for this session."}
        else:
            state["failures"].append(now)
            result = {"block": "Identity: code not accepted."}
    elif LOCK_RE.match(prompt):
        state["verified"].pop(session_id, None)
        result = {"block": "Identity: session locked."}
    else:
        entry = state["verified"].get(session_id)
        if entry:
            entry["last_seen"] = now
        result = {"context": _status_line(bool(entry), session_id in expired)}

    _write_private(STATE_FILE, state)
    return result


# ── CLI ─────────────────────────────────────────────────────────────────────

def _setup(force: bool) -> int:
    if SECRET_FILE.exists() and not force:
        print(f"{SECRET_FILE.name} already exists. Re-run with --force to replace it "
              "(the old authenticator entry will stop working).")
        return 1
    secret = base64.b32encode(secrets.token_bytes(20)).decode().rstrip("=")
    _write_private(SECRET_FILE, {"secret": secret, "last_counter": -1})
    grouped = " ".join(secret[i:i + 4] for i in range(0, len(secret), 4))
    print("Add this to your authenticator app (Google Authenticator, Authy, 1Password, ...):\n")
    print(f"  Account:  memory-project")
    print(f"  Key:      {grouped}")
    print(f"  Type:     time-based, 6 digits, 30 seconds\n")
    print(f"  or URI:   otpauth://totp/memory-project:Andrew?secret={secret}&issuer=memory-project\n")
    print("Then, in Claude Code, type:  unlock <code>")
    return 0


def _status() -> int:
    if not is_configured():
        print("Identity gate not configured (run `setup`). Nothing is locked.")
        return 0
    state = _load_state()
    now = time.time()
    print(f"sensitive topics: {sorted(SENSITIVE_TOPICS) or '(none set in local_config.py)'}")
    print(f"idle timeout:     {IDLE_TIMEOUT // 60} min")
    print(f"current session:  {state.get('current_session') or '(none yet)'}")
    print(f"unlocked now:     {is_unlocked(now)}")
    for sid, v in state["verified"].items():
        idle = int((now - v["last_seen"]) // 60)
        print(f"  verified {sid}  (idle {idle} min)")
    return 0


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["setup"]:
        sys.exit(_setup(force="--force" in args))
    if args[:1] == ["status"]:
        sys.exit(_status())
    print(__doc__)
    sys.exit(2)
