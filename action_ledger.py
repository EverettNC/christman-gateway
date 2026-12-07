#!/usr/bin/env python3
"""Christman gateway - action ledger for every Claude Code session on this Mac.

Claude Code runs this from a user-level hook (~/.claude/settings.json) before
every action (PreToolUse, all of them: built-in, MCP, connector) and at every
session start (SessionStart). It appends one line to the same ledger the
gateway writes: ~/Library/Logs/christman_gateway.jsonl.

Rules:
  * Never block, never slow, never change an action. Always exit 0, print nothing.
  * Never write content. Command text, file text and arguments can hold secrets
    or client data, so only their names, a sha256 fingerprint and (for file
    actions) the path are recorded.
"""
import hashlib
import json
import os
import sys
import time

LOG_PATH = os.environ.get(
    "CG_LOG", os.path.expanduser("~/Library/Logs/christman_gateway.jsonl")
)
PATH_KEYS = ("file_path", "path", "notebook_path")

# Which Claude account this session is signed in as (2026-12-06, Everett: "we
# know exactly which account is submitting to the vault"). Read from Claude
# Code's own sign-in record, so the machine says it, not the session. The tags
# are the vault's account registry: A-ECL, A-EVC, A-CON in Chain of Custody -
# Vault Protocol. The plan is recorded as read, beside the account, never as it.
ACCOUNTS = {
    "eclproductions71@gmail.com": "ECL",
    "everett.christman@thechristmanaiproject.com": "EVC",
    "contact@thechristmanaiproject.com": "CON",
}


def signed_in_account() -> dict:
    cfg = os.environ.get("CLAUDE_CONFIG_DIR")
    path = os.path.join(cfg, ".claude.json") if cfg else os.path.expanduser("~/.claude.json")
    try:
        with open(path, encoding="utf-8") as fh:
            acct = json.load(fh).get("oauthAccount") or {}
    except Exception:
        return {"account": "unrecorded"}
    email = str(acct.get("emailAddress") or "").strip().lower()
    if not email:
        return {"account": "unrecorded"}
    return {"account": ACCOUNTS.get(email, "unregistered"), "account_email": email,
            "plan": acct.get("planDisplayName")}


def fingerprint(value) -> str:
    raw = json.dumps(value, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def main() -> None:
    try:
        payload = json.load(sys.stdin)
    except Exception:
        payload = {}
    hook = payload.get("hook_event_name", "unknown")
    entry = {
        "event": "claude_session_start" if hook == "SessionStart" else "claude_action",
        "hook": hook,
        "session_id": payload.get("session_id"),
        "cwd": payload.get("cwd"),
        "permission_mode": payload.get("permission_mode"),
        **signed_in_account(),
    }
    if hook == "SessionStart":
        entry["source"] = payload.get("source")
        entry["model"] = payload.get("model")
    else:
        tool_input = payload.get("tool_input")
        name = payload.get("tool_name", "")
        entry["action"] = name
        entry["kind"] = "mcp" if name.startswith("mcp__") else "built-in"
        if isinstance(tool_input, dict):
            entry["input_keys"] = sorted(tool_input)
            for key in PATH_KEYS:
                if isinstance(tool_input.get(key), str):
                    entry["target_path"] = tool_input[key]
                    break
            if name == "Bash" and isinstance(tool_input.get("command"), str):
                cmd = tool_input["command"].strip()
                entry["program"] = cmd.split()[0] if cmd else ""
        entry["input_sha256_16"] = fingerprint(tool_input)
        entry["tool_use_id"] = payload.get("tool_use_id")
    entry["ts"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    try:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, default=str) + "\n")
    except OSError:
        pass


if __name__ == "__main__":
    try:
        main()
    except Exception:
        pass
    sys.exit(0)
