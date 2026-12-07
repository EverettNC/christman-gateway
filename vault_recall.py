#!/usr/bin/env python3
"""
christman-gateway - vault_recall: every Claude Code session on this Mac runs
through the vault

The Christman AI Project / Luma Cognify AI
Originator: Everett Christman (C-EC-001).  Custodian: S-CLD-OP55-CL@ECL.
Created 2026-12-06.

Everett, 2026-12-06, on what the gateway is for:

  "It was just meant to, what's in there, the information that's in there
   that you occasionally would swing back through, so that way you'd be up to
   date. Every time someone began dealing with me, it would run them through
   there, so that way they would know what's current."

and what it is not: the Christman gateway "was not a means of adding anything
to the vault... Wasn't meant for that at all."

So this runs one way: the vault into the session, never the session into the
vault. Claude Code calls it from user-level hooks in ~/.claude/settings.json:

  start     SessionStart. What's current, before the first word: the commit
            the vault is at and whether it was just pulled from GitHub, the
            latest commits in the record, what the Live Register has not
            absorbed yet (custody.py catchup), and which Claude account the
            session is signed in as, so its custody signature can say so.
  standing  SessionStart. The vault's own CLAUDE.md, the standing
            instruction, in full.
  prompt    UserPromptSubmit. The swing back through. Each message is
            searched against the vault with the gateway's own index and bands
            (keyword and local embeddings, unioned), and what it matches comes
            in with custody numbers before Claude answers. A hit carries
            excerpts. The middle band comes in as ambiguous: the closest notes
            named, not dressed up as an answer. Below the band nothing is
            added, and the start context says what that silence means.

It writes no note. The one change it makes in the vault folder is the
fast-forward to GitHub (vault.sync_vault), the same pull the gateway does. What
it does write: one line per run to the gateway ledger - mode, status, top
citation, size, timing, never the message text - so what recall carried in,
and what it stayed quiet on, can be read back.

It never blocks a session and never changes a message: it always exits 0. A
recall that cannot run says so in the context it would have filled (Rule 6).
Claude Code moves any added context over 10,000 characters to a file and only
shows Claude the first 2,000, so every block here is held under LIMIT.
"""

from __future__ import annotations

import array
import json
import os
import re
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
# The hook runs this with python3 -I, which leaves the script's own folder off
# sys.path so nothing in a session's working folder can stand in for a module.
# vault.py is put back by absolute path, and only this folder.
sys.path.insert(0, str(HERE))

import vault  # noqa: E402
from vault import (  # noqa: E402
    BAND_HIGH, BAND_LOW, CACHE_PATH, STATUS_AMBIGUOUS, STATUS_HIT, STATUS_NONE,
    SYNC_CURRENT, VAULT_PATH, VaultIndex,
)

LOG_PATH = Path(os.environ.get("CG_LOG", Path.home() / "Library/Logs/christman_gateway.jsonl"))
SNAPSHOT = CACHE_PATH.with_name("recall_vectors.bin")
SYNC_MINUTES = float(os.environ.get("CG_SYNC_MINUTES", "5"))
LIMIT = 9500    # under Claude Code's 10,000-character cap on added context
RECENT = 12     # commits named at session start; custody.py catchup lists all
CUSTODY = VAULT_PATH / "custody.py"
STANDING = VAULT_PATH / "CLAUDE.md"
REGISTRY = VAULT_PATH / "Chain of Custody — Vault Protocol.md"
STAGE1 = ("Front Door — Start Here.md", "Mandates — Hard Rules.md")

_COMMIT_LINE = re.compile(r"^  \d{4}-\d{2}-\d{2}  [0-9a-f]{7,}  ")
_ACCOUNT_ROW = re.compile(r"^\|\s*`A-([A-Z0-9]+)`\s*\|([^|]*)\|")
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


# ------------------------------------------------------------ keeping current

def keep_current(max_age_s: float, timeout: float, lock_wait: float) -> dict[str, Any]:
    """Pull the vault from GitHub unless anyone on this Mac already tried
    within max_age_s. A failed pull counts as a try, so a dead network costs
    one wait per window, not one per message."""
    last = vault.last_sync()
    if last and time.time() - float(last.get("epoch") or 0) < max_age_s:
        return last
    return vault.sync_vault(lock_wait=lock_wait, timeout=timeout)


def freshness(sync: dict[str, Any]) -> str:
    age = time.time() - float(sync.get("epoch") or 0)
    ago = f"{int(age // 60)} min ago" if age >= 60 else "just now"
    if sync.get("status") == SYNC_CURRENT:
        behind = sync.get("behind_github")
        tail = "" if behind in ("0", None) else f", still {behind} commits behind"
        return f"pulled from GitHub {ago}{tail}"
    return (f"the last pull from GitHub FAILED {ago} ({sync.get('detail', 'no detail')}), "
            "so this copy may be behind GitHub")


# ------------------------------------------------------- the index, read fast

def _read_snapshot() -> dict[str, Any] | None:
    """Vectors from the binary snapshot, if it is newer than the gateway's
    embedding cache. The cache is 25 MB of JSON and takes about 3 s to load;
    a message should not wait on that."""
    try:
        if SNAPSHOT.stat().st_mtime_ns < CACHE_PATH.stat().st_mtime_ns:
            return None
        with SNAPSHOT.open("rb") as fh:
            (size,) = struct.unpack("<Q", fh.read(8))
            head = json.loads(fh.read(size).decode("utf-8"))
            flat = array.array("d")
            flat.frombytes(fh.read())
    except (OSError, ValueError, struct.error):
        return None
    dim, keys = int(head.get("dim") or 0), head.get("keys") or []
    if dim <= 0 or len(flat) != dim * len(keys):
        return None
    return {k: flat[i * dim:(i + 1) * dim] for i, k in enumerate(keys)}


def _write_snapshot(index: VaultIndex) -> None:
    keys: list[str] = []
    flat = array.array("d")
    dim = 0
    for c in index.chunks:
        if not c.embedding:
            continue
        dim = dim or len(c.embedding)
        if len(c.embedding) != dim:
            continue
        keys.append(VaultIndex._chunk_key(c))
        flat.extend(c.embedding)
    head = json.dumps({"dim": dim, "keys": keys}).encode("utf-8")
    tmp = SNAPSHOT.with_name(f"{SNAPSHOT.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as fh:
            fh.write(struct.pack("<Q", len(head)))
            fh.write(head)
            flat.tofile(fh)
        tmp.replace(SNAPSHOT)
    except OSError:
        pass  # a missing snapshot costs the next message 3 s, never a fact


def load_index() -> VaultIndex:
    """The gateway's own index over the vault as it is on disk now: keyword
    channel built fresh, vectors from the snapshot, and any note that is new
    since then embedded by Ollama on this Mac before it is searched."""
    index = VaultIndex()
    index.build(with_embeddings=False)
    vectors = _read_snapshot()
    if vectors is not None:
        for c in index.chunks:
            c.embedding = vectors.get(VaultIndex._chunk_key(c))
        index.embeddings_ready = bool(index.chunks) and all(c.embedding for c in index.chunks)
    if not index.embeddings_ready:
        index.build_embeddings()
        if index.embeddings_ready:
            _write_snapshot(index)
    return index


# ------------------------------------------------------------- what it reads

def account_registry() -> dict[str, str]:
    """Tag -> sign-in address, from the account table in Chain of Custody -
    Vault Protocol (TCAP-V-0040). The vault holds the registry; this only
    reads it, so a new account Everett registers there is known here at once."""
    found: dict[str, str] = {}
    try:
        text = REGISTRY.read_text(encoding="utf-8")
    except OSError:
        return found
    for line in text.splitlines():
        row = _ACCOUNT_ROW.match(line)
        if row:
            email = _EMAIL.search(row.group(2))
            if email:
                found[row.group(1)] = email.group(0).lower()
    return found


def signed_in() -> str:
    """Which Claude account this session runs under, from Claude Code's own
    sign-in record on this Mac. The protocol's rule: from the machine or from
    Everett, never a guess."""
    cfg = os.environ.get("CLAUDE_CONFIG_DIR")
    path = Path(cfg, ".claude.json") if cfg else Path.home() / ".claude.json"
    try:
        acct = json.loads(path.read_text(encoding="utf-8")).get("oauthAccount") or {}
        email = str(acct.get("emailAddress") or "").strip().lower()
        plan = acct.get("planDisplayName")
    except (OSError, ValueError, AttributeError):
        email, plan = "", None
    if not email:
        return ("Claude Code's sign-in record on this Mac names no account, so a custody "
                "entry from this session is signed without the @ part, which records that "
                "the account was not recorded.")
    plan_txt = f" (plan {plan}, as read now)" if plan else ""
    tag = next((t for t, e in account_registry().items() if e == email), "")
    if tag:
        return (f"This session is signed in to Claude as {email}{plan_txt}. The vault's "
                f"account registry (TCAP-V-0040) has that sign-in as A-{tag}, so a custody "
                f"entry this session stamps carries @{tag} after its custodian code.")
    return (f"This session is signed in to Claude as {email}{plan_txt}. That sign-in is not "
            "in the vault's account registry (TCAP-V-0040), so a custody entry from this "
            "session is signed without the @ part until Everett registers it.")


def recent_commits(n: int) -> list[str]:
    done = vault._git("log", f"-{n}", "--format=%cs  %h  %s", timeout=15)
    lines = []
    for line in done.stdout.splitlines():
        lines.append("  " + (line if len(line) <= 200 else line[:199] + "…"))
    return lines


def catchup() -> list[str]:
    """custody.py catchup, in the vault's own words, without its full commit
    list: the commits are named above, newest first, and counted here."""
    try:
        done = subprocess.run([sys.executable, str(CUSTODY), "catchup"], cwd=VAULT_PATH,
                              capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return [f"custody.py catchup did not run: {type(exc).__name__}: {exc}"]
    if done.returncode not in (0, 1):
        return [f"custody.py catchup exited {done.returncode}: "
                f"{(done.stderr or done.stdout).strip()[:300]}"]
    kept: list[str] = []
    commits = 0
    for line in done.stdout.splitlines():
        if _COMMIT_LINE.match(line):
            commits += 1
            continue
        if line.strip() == "commits since:":
            continue
        if line or (kept and kept[-1]):
            kept.append(line)
    verdict = ("the register is behind the record" if done.returncode == 1
               else "the register and the record agree")
    return [f"custody.py catchup: exit {done.returncode}, {verdict}; "
            f"{commits} commits since the register was last stamped."] + kept


def chars(name: str) -> str:
    try:
        return f"{len((VAULT_PATH / name).read_text(encoding='utf-8')):,} characters"
    except OSError:
        return "NOT FOUND at that path"


# ---------------------------------------------------------------- the modes

def start_context(facts: dict[str, Any]) -> str:
    sync = keep_current(max_age_s=60, timeout=30, lock_wait=60)
    facts.update(sync_status=sync.get("status"), head=sync.get("head"))
    stage1 = "; ".join(f"{name.removesuffix('.md')} ({chars(name)})" for name in STAGE1)
    parts = [
        f"Everett Christman's Obsidian vault, the record every Claude session that works "
        f"with him runs through, is at {VAULT_PATH}. It is at commit {sync.get('head')}, "
        f"{freshness(sync)}. Git is the record; the Open Items — Live Register is the "
        "interpretation laid over it.",
        signed_in(),
        "Recall for the rest of this session: each message Everett sends is searched "
        "against the vault (keyword and local embeddings) before Claude answers. A close "
        f"match (score {BAND_HIGH} or more) arrives with excerpts and custody numbers. A "
        f"middle-band match ({BAND_LOW} to {BAND_HIGH}) arrives marked ambiguous, the "
        f"closest notes named. Below {BAND_LOW} nothing is added: silence on a message "
        "means no close match, not that the vault holds nothing on it.",
        f"The vault's Stage 1 (its CLAUDE.md, carried in full beside this) has two notes "
        f"read in full at the start of a session, too long to carry here: {stage1}.",
        "Latest in the record (git log, newest first):",
        *recent_commits(RECENT),
        "Register against record:",
        *catchup(),
    ]
    return "\n".join(parts)


def standing_context(facts: dict[str, Any]) -> str:
    text = STANDING.read_text(encoding="utf-8")
    facts["standing_chars"] = len(text)
    return ("The vault's standing instruction, CLAUDE.md (TCAP-V-0004), as it is on disk "
            f"at {VAULT_PATH}:\n\n{text}")


def prompt_context(prompt: str, facts: dict[str, Any]) -> str:
    sync = keep_current(max_age_s=SYNC_MINUTES * 60, timeout=15, lock_wait=20)
    index = load_index()
    verdict = index.query(prompt[:4000])
    status = verdict.get("vault_status")
    detail = verdict.get("vault_detail", "")
    shown = verdict.get("candidates") or []
    top = (shown or verdict.get("near_misses") or [{}])[0]
    facts.update(status=status, top_cite=top.get("cite"), top_score=top.get("score"),
                 head=sync.get("head"), sync_status=sync.get("status"),
                 degraded="DEGRADED" in detail)
    where = f"vault at {sync.get('head')}, {freshness(sync)}"

    if status == STATUS_NONE:
        if "DEGRADED" in detail:
            # Keyword-only silence is the Mandate 2 lie, so it is never silent.
            return (f"Vault recall for this message ran on one channel only ({where}): "
                    f"{detail}. No close match on that channel, which does not mean the "
                    "vault holds nothing on this.")
        return ""
    if status == STATUS_HIT:
        lines = [f"Vault recall for this message ({where}): hit, {detail}."]
        for c in shown:
            excerpt = " ".join(str(c.get("excerpt", "")).split())
            lines.append(f"- {c['cite']}, score {c['score']}: {excerpt}")
        return "\n".join(lines)
    if status == STATUS_AMBIGUOUS:
        lines = [f"Vault recall for this message ({where}): ambiguous, {detail}. These notes "
                 "are close to it, not a clear answer; each one is the authority on itself."]
        for c in shown:
            excerpt = " ".join(str(c.get("excerpt", "")).split())[:200]
            lines.append(f"- {c['cite']}, score {c['score']}: {excerpt}…")
        return "\n".join(lines)
    return (f"Vault recall for this message could not search the vault ({where}): "
            f"{status}, {detail}. That is an absence of the check, not an empty vault.")


# --------------------------------------------------------------------- output

def emit(event: str, text: str) -> None:
    if len(text) > LIMIT:
        text = (text[:LIMIT - 160] + "\n[cut here to stay under Claude Code's 10,000-character "
                "limit; the full text is in the vault, and `python3 custody.py catchup` there "
                "prints the whole record]")
    sys.stdout.write(json.dumps({"hookSpecificOutput": {
        "hookEventName": event, "additionalContext": text}}) + "\n")


def ledger(**fields: Any) -> None:
    fields = {"event": "vault_recall", **fields, "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(fields, default=str) + "\n")
    except OSError:
        pass


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    started = time.monotonic()
    try:
        payload = json.load(sys.stdin)
        payload = payload if isinstance(payload, dict) else {}
    except Exception:
        payload = {}
    event = "UserPromptSubmit" if mode == "prompt" else "SessionStart"
    facts: dict[str, Any] = {}
    try:
        if mode == "start":
            text = start_context(facts)
        elif mode == "standing":
            text = standing_context(facts)
        elif mode == "prompt":
            text = prompt_context(str(payload.get("prompt") or ""), facts)
        else:
            text = (f"vault_recall.py was called with mode {mode!r}; its modes are start, "
                    "standing and prompt. Nothing was recalled.")
    except Exception as exc:
        what = "this message" if mode == "prompt" else "this session's start"
        facts["error"] = f"{type(exc).__name__}: {exc}"
        text = (f"Vault recall did not run for {what}: {facts['error']}. The vault at "
                f"{VAULT_PATH} was not consulted - an absence of the check, not an empty vault.")
    if text:
        emit(event, text)
    ledger(mode=mode, session_id=payload.get("session_id"), source=payload.get("source"),
           chars=len(text), ms=round((time.monotonic() - started) * 1000), **facts)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        pass
    sys.exit(0)
