"""
Supermemory saver for Telegram bot exchanges.

Saves substantive Telegram conversations to Supermemory so:
- Future Telegram sessions see past Telegram conversations
- VS Code Claude sees Telegram conversations via its per-prompt memory injection

Mirrors VS Code extract-and-save-memories.py logic. Fire-and-forget (non-blocking).
"""

import asyncio
import hashlib
import re
import sqlite3
from pathlib import Path
from typing import Optional

import structlog

logger = structlog.get_logger()

SM_SCRIPT = Path.home() / ".claude" / "scripts" / "sm.sh"
DEDUP_DB = Path.home() / ".claude" / "memory-dedup.db"
DEDUP_TTL_DAYS = 90

TRIGGERS = re.compile(
    r"\b(IMPORTANT|DECISION|FIX|BUG|INCIDENT|TODO|NEXT)\b",
    re.IGNORECASE,
)
EMOJI_TRIGGERS = re.compile(r"[\U0001F525\u26A0\U0001F3AF\U0001F6A8\u2705\u274C\U0001F4CC\U0001F534]")

MIN_RESPONSE_LEN = 200


def _content_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]


def _should_save(user_prompt: str, response_text: str) -> bool:
    if not response_text or len(response_text) < MIN_RESPONSE_LEN:
        return False

    combined = (user_prompt or "") + " " + response_text
    if TRIGGERS.search(combined):
        return True
    if EMOJI_TRIGGERS.search(combined):
        return True
    if len(response_text) > 800:
        return True

    return False


def _init_dedup_db() -> None:
    try:
        conn = sqlite3.connect(str(DEDUP_DB))
        conn.execute(
            "CREATE TABLE IF NOT EXISTS hashes ("
            "hash TEXT PRIMARY KEY, "
            "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"
        )
        conn.commit()
        conn.close()
    except Exception as e:
        logger.warning("Dedup DB init failed", error=str(e))


def _check_and_mark_dedup(content_hash: str) -> bool:
    try:
        conn = sqlite3.connect(str(DEDUP_DB))
        conn.execute(
            f"DELETE FROM hashes WHERE created_at < datetime('now', '-{DEDUP_TTL_DAYS} days')"
        )
        cursor = conn.execute("SELECT 1 FROM hashes WHERE hash = ?", (content_hash,))
        is_dup = cursor.fetchone() is not None
        if not is_dup:
            conn.execute("INSERT INTO hashes (hash) VALUES (?)", (content_hash,))
        conn.commit()
        conn.close()
        return not is_dup
    except Exception as e:
        logger.warning("Dedup check failed", error=str(e))
        return True


async def _run_sm_save(content: str, tags: str) -> None:
    try:
        proc = await asyncio.create_subprocess_exec(
            str(SM_SCRIPT),
            "save",
            content,
            tags,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=15)
        if proc.returncode == 0:
            logger.info(
                "Telegram exchange saved to Supermemory",
                bytes=len(content),
                tags=tags,
            )
        else:
            logger.warning(
                "Supermemory save returned non-zero",
                rc=proc.returncode,
                stderr=stderr.decode()[:200],
            )
    except asyncio.TimeoutError:
        logger.warning("Supermemory save timed out after 15s")
    except Exception as e:
        logger.warning("Supermemory save failed", error=str(e))


async def save_telegram_exchange(
    user_prompt: str,
    response_text: str,
    user_id: int,
    session_id: Optional[str] = None,
) -> None:
    """Save a Telegram exchange to Supermemory if substantive.

    Fire-and-forget. Never blocks caller, never raises.
    """
    try:
        if not SM_SCRIPT.exists():
            return

        if not _should_save(user_prompt, response_text):
            return

        content_parts = []
        if user_prompt:
            content_parts.append(f"Mat (via Telegram): {user_prompt[:1500]}")
        content_parts.append(f"Claude: {response_text[:3000]}")
        content = "\n\n".join(content_parts)

        _init_dedup_db()
        h = _content_hash(content)
        if not _check_and_mark_dedup(h):
            logger.debug("Telegram exchange already saved (dedup hit)")
            return

        tags = f"mat_personal,telegram,user:{user_id}"
        await _run_sm_save(content, tags)
    except Exception as e:
        logger.warning("save_telegram_exchange unexpected error", error=str(e))
