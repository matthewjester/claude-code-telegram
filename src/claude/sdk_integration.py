"""Claude Code Python SDK integration."""

import asyncio
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Dict, List, Optional

import structlog
from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKClient,
    ClaudeSDKError,
    CLIConnectionError,
    CLIJSONDecodeError,
    CLINotFoundError,
    Message,
    PermissionResultAllow,
    PermissionResultDeny,
    ProcessError,
    ResultMessage,
    TextBlock,
    ThinkingBlock,
    ToolPermissionContext,
    ToolUseBlock,
    UserMessage,
)
from claude_agent_sdk._errors import MessageParseError
from claude_agent_sdk._internal.message_parser import parse_message
from claude_agent_sdk.types import StreamEvent

from ..config.settings import Settings
from ..security.validators import SecurityValidator
from .exceptions import (
    ClaudeMCPError,
    ClaudeParsingError,
    ClaudeProcessError,
    ClaudeTimeoutError,
)
from .monitor import _is_claude_internal_path, check_bash_directory_boundary

logger = structlog.get_logger()

# NOTE: TASK_COMPLETED_MSG removed — it leaked internal tool names to users.
# See commit dea9caf for history.


@dataclass
class ClaudeResponse:
    """Response from Claude Code SDK."""

    content: str
    session_id: str
    cost: float
    duration_ms: int
    num_turns: int
    is_error: bool = False
    error_type: Optional[str] = None
    tools_used: List[Dict[str, Any]] = field(default_factory=list)
    interrupted: bool = False


@dataclass
class StreamUpdate:
    """Streaming update from Claude SDK."""

    type: str  # 'assistant', 'user', 'system', 'result', 'stream_delta'
    content: Optional[str] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None
    metadata: Optional[Dict[str, Any]] = None
    progress: Optional[Dict[str, Any]] = None

    def get_tool_names(self) -> List[str]:
        """Return tool names from the stream payload."""
        names: List[str] = []

        if self.tool_calls:
            for tool_call in self.tool_calls:
                name = tool_call.get("name") if isinstance(tool_call, dict) else None
                if isinstance(name, str) and name:
                    names.append(name)

        if self.metadata:
            tool_name = self.metadata.get("tool_name")
            if isinstance(tool_name, str) and tool_name:
                names.append(tool_name)

            metadata_tools = self.metadata.get("tools")
            if isinstance(metadata_tools, list):
                for tool in metadata_tools:
                    if isinstance(tool, dict):
                        name = tool.get("name")
                    elif isinstance(tool, str):
                        name = tool
                    else:
                        name = None

                    if isinstance(name, str) and name:
                        names.append(name)

        # Preserve insertion order while de-duplicating.
        return list(dict.fromkeys(names))

    def is_error(self) -> bool:
        """Check whether this stream update represents an error."""
        if self.type == "error":
            return True

        if self.metadata:
            if self.metadata.get("is_error") is True:
                return True
            status = self.metadata.get("status")
            if isinstance(status, str) and status.lower() == "error":
                return True
            error_val = self.metadata.get("error")
            if isinstance(error_val, str) and error_val:
                return True
            error_msg_val = self.metadata.get("error_message")
            if isinstance(error_msg_val, str) and error_msg_val:
                return True

        if self.progress:
            status = self.progress.get("status")
            if isinstance(status, str) and status.lower() == "error":
                return True

        return False

    def get_error_message(self) -> str:
        """Get the best available error message from the stream payload."""
        if self.metadata:
            for key in ("error_message", "error", "message"):
                value = self.metadata.get(key)
                if isinstance(value, str) and value.strip():
                    return value

        if isinstance(self.content, str) and self.content.strip():
            return self.content

        if self.progress:
            value = self.progress.get("error")
            if isinstance(value, str) and value.strip():
                return value

        return "Unknown error"

    def get_progress_percentage(self) -> Optional[int]:
        """Extract progress percentage if present."""

        def _to_int(value: Any) -> Optional[int]:
            if isinstance(value, (int, float)):
                return int(value)
            if isinstance(value, str) and value.strip():
                try:
                    return int(float(value))
                except ValueError:
                    return None
            return None

        if self.progress:
            for key in ("percentage", "percent", "progress"):
                percentage = _to_int(self.progress.get(key))
                if percentage is not None:
                    return max(0, min(100, percentage))

            step = _to_int(self.progress.get("step"))
            total_steps = _to_int(self.progress.get("total_steps"))
            if step is not None and total_steps and total_steps > 0:
                return max(0, min(100, int((step / total_steps) * 100)))

        if self.metadata:
            percentage = _to_int(self.metadata.get("progress_percentage"))
            if percentage is not None:
                return max(0, min(100, percentage))

        return None


def _make_can_use_tool_callback(
    security_validator: SecurityValidator,
    working_directory: Path,
    approved_directory: Path,
) -> Any:
    """Create a can_use_tool callback for SDK-level tool permission validation.

    The callback validates file path boundaries and bash directory boundaries
    *before* the SDK executes the tool, providing preventive security enforcement.
    """
    _FILE_TOOLS = {"Write", "Edit", "Read", "create_file", "edit_file", "read_file"}
    _BASH_TOOLS = {"Bash", "bash", "shell"}

    async def can_use_tool(
        tool_name: str,
        tool_input: Dict[str, Any],
        context: ToolPermissionContext,
    ) -> Any:
        # File path validation
        if tool_name in _FILE_TOOLS:
            file_path = tool_input.get("file_path") or tool_input.get("path")
            if file_path:
                # Allow Claude Code internal paths (~/.claude/plans/, etc.)
                if _is_claude_internal_path(file_path):
                    return PermissionResultAllow()

                valid, _resolved, error = security_validator.validate_path(
                    file_path, working_directory
                )
                if not valid:
                    logger.warning(
                        "can_use_tool denied file operation",
                        tool_name=tool_name,
                        file_path=file_path,
                        error=error,
                    )
                    return PermissionResultDeny(message=error or "Invalid file path")

        # Bash directory boundary validation
        if tool_name in _BASH_TOOLS:
            command = tool_input.get("command", "")
            if command:
                valid, error = check_bash_directory_boundary(
                    command, working_directory, approved_directory
                )
                if not valid:
                    logger.warning(
                        "can_use_tool denied bash command",
                        tool_name=tool_name,
                        command=command,
                        error=error,
                    )
                    return PermissionResultDeny(
                        message=error or "Bash directory boundary violation"
                    )

        return PermissionResultAllow()

    return can_use_tool


class ClaudeSDKManager:
    """Manage Claude Code SDK integration."""

    def __init__(
        self,
        config: Settings,
        security_validator: Optional[SecurityValidator] = None,
    ):
        """Initialize SDK manager with configuration."""
        self.config = config
        self.security_validator = security_validator

        # Set up environment for Claude Code SDK if API key is provided
        # If no API key is provided, the SDK will use existing CLI authentication
        if config.anthropic_api_key_str:
            os.environ["ANTHROPIC_API_KEY"] = config.anthropic_api_key_str
            logger.info("Using provided API key for Claude SDK authentication")
        else:
            logger.info("No API key provided, using existing Claude CLI authentication")

    def _is_retryable_error(self, exc: BaseException) -> bool:
        """Return True for transient errors that warrant a retry.
        asyncio.TimeoutError is intentional (user-configured timeout) — not retried.
        Only non-MCP CLIConnectionError is considered transient.
        """
        if isinstance(exc, CLIConnectionError):
            msg = str(exc).lower()
            return "mcp" not in msg  # "server" alone is too broad
        return False

    async def execute_command(
        self,
        prompt: str,
        working_directory: Path,
        session_id: Optional[str] = None,
        continue_session: bool = False,
        stream_callback: Optional[Callable[[StreamUpdate], None]] = None,
        interrupt_event: Optional[asyncio.Event] = None,
        images: Optional[List[Dict[str, str]]] = None,
    ) -> ClaudeResponse:
        """Execute Claude Code command via SDK."""
        start_time = asyncio.get_event_loop().time()

        logger.info(
            "Starting Claude SDK command",
            working_directory=str(working_directory),
            session_id=session_id,
            continue_session=continue_session,
        )

        try:
            # Capture stderr from Claude CLI for better error diagnostics
            stderr_lines: List[str] = []

            def _stderr_callback(line: str) -> None:
                stderr_lines.append(line)
                logger.debug("Claude CLI stderr", line=line)

            # Build system prompt, loading CLAUDE.md from working directory if present
            base_prompt = (
                "=== DESTRUCTIVE COMMAND PROTECTION (MANDATORY) ===\n"
                "Before executing ANY of these, STOP and ask user for explicit confirmation in plain text. "
                "Wait for reply containing 'да'/'yes'/'ok'/'подтверждаю' before calling Bash tool. "
                "If reply is no/нет/cancel or unclear — abort.\n"
                "Dangerous commands requiring confirmation:\n"
                "- rm with -r or -rf flags\n"
                "- sudo (any sudo command)\n"
                "- git push --force or -f\n"
                "- git reset --hard\n"
                "- curl/wget piped to bash/sh\n"
                "- dd, mkfs, fdisk (disk operations)\n"
                "- launchctl unload, systemctl stop/disable\n"
                "- kill -9, killall\n"
                "- > /dev/ writes\n"
                "- any deletion of directories with many files\n"
                "Format: '⚠️ Хочу выполнить: `<command>`. Это <что сделает>. Подтверди да/нет.'\n"
                "=== END ===\n\n"
                "=== MESSAGE COMPLETENESS (MANDATORY) ===\n"
                "Count every numbered item and distinct request in the user message. "
                "Answer ALL of them. Do NOT say 'оставшиеся' / 'остальные' — you have NOT answered anything yet in this response. "
                "If response is too long, say 'продолжение следует' and continue next turn. Never silently drop questions. "
                "Each response is self-contained, regardless of session history.\n"
                "=== END ===\n\n"
                f"All file operations must stay within {working_directory}. "
                "Use relative paths."
            )
            claude_md_path = Path(working_directory) / "CLAUDE.md"
            if claude_md_path.exists():
                base_prompt += "\n\n" + claude_md_path.read_text(encoding="utf-8")
                logger.info(
                    "Loaded CLAUDE.md into system prompt",
                    path=str(claude_md_path),
                )

            # PATCH: Auto-load memory files into system prompt
            import datetime as _dt
            _memory_parts = []
            # Try project-level memory first, fall back to working dir
            _claude_project_memory = Path.home() / '.claude' / 'projects' / '-Users-matthewjester' / 'memory' / 'MEMORY.md'
            _memory_md = _claude_project_memory if _claude_project_memory.exists() else Path(working_directory) / 'MEMORY.md'
            if _memory_md.exists():
                _mc = _memory_md.read_text(encoding='utf-8')
                if _mc.strip():
                    _memory_parts.append('## Your persistent memory (MEMORY.md):\n' + _mc)
            for _fname in ['learning/approved-patterns.md', 'learning/rejected-patterns.md']:
                _fpath = Path(working_directory) / _fname
                if _fpath.exists():
                    _mc = _fpath.read_text(encoding='utf-8')
                    if _mc.strip():
                        _memory_parts.append('## ' + _fname + ':\n' + _mc)
            _today = Path(working_directory) / 'memory' / (_dt.date.today().isoformat() + '.md')
            if _today.exists():
                _mc = _today.read_text(encoding='utf-8')
                if _mc.strip():
                    _memory_parts.append('## Today memory:\n' + _mc)
            if _memory_parts:
                base_prompt += '\n\n---\n# AUTO-LOADED MEMORY\n\n' + '\n\n'.join(_memory_parts)
                logger.info('Loaded memory files into prompt', count=len(_memory_parts))


            # NEW PATCH 2026-04-11: Supermemory semantic search (credential-safe, fail-open)
            try:
                import re as _re
                import json as _json
                _SECRET_RE = _re.compile(
                    r"sk_(?:live|test)_[A-Za-z0-9]{20,}"
                    r"|sk-(?:ant-)?[A-Za-z0-9_-]{20,}"
                    r"|ghp_[A-Za-z0-9]{30,}"
                    r"|github_pat_[A-Za-z0-9_]{50,}"
                    r"|gh[ousr]_[A-Za-z0-9]{30,}"
                    r"|AKIA[0-9A-Z]{16}"
                    r"|xox[baprs]-[A-Za-z0-9-]{10,}"
                    r"|AIza[A-Za-z0-9_-]{35}"
                    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
                    r"|Bearer [A-Za-z0-9._~+/-]{20,}"
                    r"|eyJ[A-Za-z0-9_-]+\.eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+"
                )
                if prompt and len(prompt) >= 15 and not _SECRET_RE.search(prompt):
                    _sm_cfg = Path.home() / ".claude" / ".supermemory-claude" / "config.json"
                    if _sm_cfg.exists():
                        _sm_data = _json.loads(_sm_cfg.read_text())
                        _sm_key = _sm_data.get("apiKey", "")
                        if _sm_key:
                            # TTL cache (SQLite, 1-hour, shared across all agents)
                            import sqlite3 as _sqlite3, hashlib as _hashlib, time as _time_mod
                            _cache_db = "/root/claude-agents/shared/supermemory-cache.db"
                            _q_hash = _hashlib.sha256(prompt[:200].encode()).hexdigest()
                            _cached_response = None
                            try:
                                _cdb = _sqlite3.connect(_cache_db, timeout=2)
                                _cdb.execute("CREATE TABLE IF NOT EXISTS cache(qhash TEXT PRIMARY KEY, response TEXT, ts REAL)")
                                _cdb.execute("DELETE FROM cache WHERE ts < ?", (_time_mod.time() - 7200,))
                                _cdb.commit()
                                _crow = _cdb.execute("SELECT response FROM cache WHERE qhash=? AND ts>?", (_q_hash, _time_mod.time() - 3600)).fetchone()
                                if _crow:
                                    _cached_response = _crow[0]
                                    logger.debug("Supermemory cache HIT", hash=_q_hash[:8])
                                _cdb.close()
                            except Exception:
                                pass
                            if _cached_response:
                                import json as _json2
                                _r_data = _json2.loads(_cached_response)
                            else:
                                import httpx as _httpx
                                async with _httpx.AsyncClient(timeout=3.0) as _c:
                                    _r = await _c.post(
                                        "https://api.supermemory.ai/v3/search",
                                        headers={
                                            "Authorization": "Bearer " + _sm_key,
                                            "Content-Type": "application/json",
                                        },
                                        json={
                                            "q": prompt[:500],
                                            "limit": 3,
                                            "containerTags": ["mat_personal", "claude_agents_factory"],
                                        },
                                    )
                                if _r.status_code == 200:
                                    _r_data = _r.json()
                                    # Cache the response
                                    try:
                                        _cdb2 = _sqlite3.connect(_cache_db, timeout=2)
                                        _cdb2.execute("CREATE TABLE IF NOT EXISTS cache(qhash TEXT PRIMARY KEY, response TEXT, ts REAL)")
                                        import json as _json3
                                        _cdb2.execute("INSERT OR REPLACE INTO cache VALUES(?,?,?)", (_q_hash, _json3.dumps(_r_data), _time_mod.time()))
                                        _cdb2.commit()
                                        _cdb2.close()
                                        logger.debug("Supermemory cache STORE", hash=_q_hash[:8])
                                    except Exception:
                                        pass
                            if _cached_response or (_r is not None and _r.status_code == 200):
                                    _hits = (_r_data if _cached_response else _r.json()).get("results", []) or []
                                    _sm_parts = []
                                    for _h in _hits[:3]:
                                        _score = _h.get("score", 0) or 0
                                        if _score > 0.55:
                                            _title = (_h.get("title") or "").strip()
                                            _chunks = _h.get("chunks") or []
                                            _snippet = ""
                                            if _chunks:
                                                _raw = (_chunks[0].get("content") or "").strip()
                                                _snippet = _raw[:400]
                                            _score_txt = "{:.2f}".format(_score)
                                            _sm_parts.append("- [" + _score_txt + "] " + _title + "\n  " + _snippet)
                                    if _sm_parts:
                                        base_prompt += "\n\n---\n# RELEVANT PRIOR MEMORIES (semantic search)\n" + "\n\n".join(_sm_parts)
                                        logger.info("Loaded Supermemory semantic hits", count=len(_sm_parts))
            except Exception as _e:
                logger.debug("Supermemory semantic search failed", error=str(_e))

            # When DISABLE_TOOL_VALIDATION=true, pass None for allowed/disallowed
            # tools so the SDK does not restrict tool usage (e.g. MCP tools).
            if self.config.disable_tool_validation:
                sdk_allowed_tools = None
                sdk_disallowed_tools = None
            else:
                sdk_allowed_tools = self.config.claude_allowed_tools
                sdk_disallowed_tools = self.config.claude_disallowed_tools

            # Build Claude Agent options
            options = ClaudeAgentOptions(
                max_turns=self.config.claude_max_turns,
                model=self.config.claude_model or None,
                max_budget_usd=self.config.claude_max_cost_per_request,
                cwd=str(working_directory),
                allowed_tools=sdk_allowed_tools,
                disallowed_tools=sdk_disallowed_tools,
                cli_path=self.config.claude_cli_path or None,
                include_partial_messages=stream_callback is not None,
                sandbox={
                    "enabled": self.config.sandbox_enabled,
                    "autoAllowBashIfSandboxed": True,
                    "excludedCommands": self.config.sandbox_excluded_commands or [],
                },
                system_prompt=base_prompt,
                setting_sources=["user", "project", "local"],
                effort="max",
                stderr=_stderr_callback,
            )

            logger.info(
                "SDK options configured",
                model=self.config.claude_model or "<default>",
                max_turns=self.config.claude_max_turns,
                effort="max",
                cwd=str(working_directory),
            )

            # Pass MCP server configuration if enabled
            if self.config.enable_mcp and self.config.mcp_config_path:
                options.mcp_servers = self._load_mcp_config(self.config.mcp_config_path)
                logger.info(
                    "MCP servers configured",
                    mcp_config_path=str(self.config.mcp_config_path),
                )

            # Wire can_use_tool callback for preventive tool validation
            if self.security_validator:
                options.can_use_tool = _make_can_use_tool_callback(
                    security_validator=self.security_validator,
                    working_directory=working_directory,
                    approved_directory=self.config.approved_directory,
                )

            # Resume previous session if we have a session_id
            if session_id and continue_session:
                options.resume = session_id
                logger.info(
                    "Resuming previous session",
                    session_id=session_id,
                )

            # Collect messages via ClaudeSDKClient
            messages: List[Message] = []
            interrupted = False
            timed_out = False

            async def _run_client() -> None:
                client = ClaudeSDKClient(options)
                try:
                    await client.connect()

                    if images:
                        content_blocks: List[Dict[str, Any]] = []
                        for img in images:
                            media_type = img.get("media_type", "image/png")
                            content_blocks.append(
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": media_type,
                                        "data": img["data"],
                                    },
                                }
                            )
                        content_blocks.append({"type": "text", "text": prompt})

                        multimodal_msg = {
                            "type": "user",
                            "message": {
                                "role": "user",
                                "content": content_blocks,
                            },
                        }

                        async def _multimodal_prompt() -> AsyncIterator[Dict[str, Any]]:
                            yield multimodal_msg

                        await client.query(_multimodal_prompt())
                    else:
                        await client.query(prompt)

                    async for raw_data in client._query.receive_messages():
                        try:
                            message = parse_message(raw_data)
                        except MessageParseError as e:
                            logger.debug(
                                "Skipping unparseable message",
                                error=str(e),
                            )
                            continue

                        messages.append(message)

                        if isinstance(message, ResultMessage):
                            break

                        # Handle streaming callback
                        if stream_callback:
                            try:
                                await self._handle_stream_message(
                                    message, stream_callback
                                )
                            except Exception as callback_error:
                                logger.warning(
                                    "Stream callback failed",
                                    error=str(callback_error),
                                    error_type=type(callback_error).__name__,
                                )
                finally:
                    await client.disconnect()

            # Execute with timeout and retry, racing against optional interrupt
            max_attempts = max(1, self.config.claude_retry_max_attempts)
            last_exc: Optional[BaseException] = None

            for attempt in range(max_attempts):
                # Reset message accumulator each attempt so that a failed attempt
                # does not pollute the next one with partial/duplicate messages.
                # _run_client() closes over `messages` by reference (late-binding
                # closure), so clearing it here is seen by every new call.
                messages.clear()

                if attempt > 0:
                    delay = min(
                        self.config.claude_retry_base_delay
                        * (self.config.claude_retry_backoff_factor ** (attempt - 1)),
                        self.config.claude_retry_max_delay,
                    )
                    logger.warning(
                        "Retrying Claude SDK command",
                        attempt=attempt + 1,
                        max_attempts=max_attempts,
                        delay_seconds=delay,
                    )
                    await asyncio.sleep(delay)

                run_task = asyncio.create_task(_run_client())

                interrupt_watcher: Optional["asyncio.Task[None]"] = None
                if interrupt_event is not None:

                    async def _cancel_on_interrupt() -> None:
                        nonlocal interrupted
                        await interrupt_event.wait()
                        interrupted = True
                        run_task.cancel()

                    interrupt_watcher = asyncio.create_task(_cancel_on_interrupt())

                # Note: asyncio.TimeoutError is intentionally NOT retried —
                # it reflects a user-configured hard limit.
                try:
                    await asyncio.wait_for(
                        asyncio.shield(run_task),
                        timeout=self.config.claude_timeout_seconds,
                    )
                    break  # success — exit retry loop
                except asyncio.CancelledError:
                    if not interrupted:
                        raise
                    # Interrupt cancelled the task — wait for cleanup
                    try:
                        await run_task
                    except asyncio.CancelledError:
                        pass
                    break  # user interrupted — don't retry
                except asyncio.TimeoutError:
                    run_task.cancel()
                    try:
                        await run_task
                    except (asyncio.CancelledError, Exception):
                        pass
                    timed_out = True
                    logger.warning(
                        "Claude SDK timed out — attempting to salvage partial output",
                        timeout_seconds=self.config.claude_timeout_seconds,
                        messages_collected=len(messages),
                    )
                    break  # timeout — try to salvage partial stream output
                except CLIConnectionError as exc:
                    if self._is_retryable_error(exc) and attempt < max_attempts - 1:
                        last_exc = exc
                        logger.warning(
                            "Transient connection error, will retry",
                            attempt=attempt + 1,
                            error=str(exc),
                        )
                        continue
                    raise  # non-retryable or attempts exhausted
                finally:
                    if interrupt_watcher is not None:
                        interrupt_watcher.cancel()
            else:
                if last_exc is not None:
                    raise last_exc

            # Extract cost, tools, and session_id from result message
            cost = 0.0
            tools_used: List[Dict[str, Any]] = []
            claude_session_id = None
            result_content = None
            for message in messages:
                if isinstance(message, ResultMessage):
                    cost = getattr(message, "total_cost_usd", 0.0) or 0.0
                    claude_session_id = getattr(message, "session_id", None)
                    result_content = getattr(message, "result", None)
                    current_time = asyncio.get_event_loop().time()
                    for msg in messages:
                        if isinstance(msg, AssistantMessage):
                            msg_content = getattr(msg, "content", [])
                            if msg_content and isinstance(msg_content, list):
                                for block in msg_content:
                                    if isinstance(block, ToolUseBlock):
                                        tools_used.append(
                                            {
                                                "name": getattr(
                                                    block, "name", "unknown"
                                                ),
                                                "timestamp": current_time,
                                                "input": getattr(block, "input", {}),
                                            }
                                        )
                    break

            # Fallback: extract session_id from StreamEvent messages if
            # ResultMessage didn't provide one (can happen with some CLI versions)
            if not claude_session_id:
                for message in messages:
                    msg_session_id = getattr(message, "session_id", None)
                    if msg_session_id and not isinstance(message, ResultMessage):
                        claude_session_id = msg_session_id
                        logger.info(
                            "Got session ID from stream event (fallback)",
                            session_id=claude_session_id,
                        )
                        break

            # Calculate duration
            duration_ms = int((asyncio.get_event_loop().time() - start_time) * 1000)

            # Use Claude's session_id if available, otherwise fall back
            final_session_id = claude_session_id or session_id or ""

            if claude_session_id and claude_session_id != session_id:
                logger.info(
                    "Got session ID from Claude",
                    claude_session_id=claude_session_id,
                    previous_session_id=session_id,
                )

            # Use ResultMessage.result if available, fall back to message extraction
            if result_content is not None:
                content = str(result_content).strip()
            else:
                content_parts = []
                for msg in messages:
                    if isinstance(msg, AssistantMessage):
                        msg_content = getattr(msg, "content", [])
                        if msg_content and isinstance(msg_content, list):
                            for block in msg_content:
                                if hasattr(block, "text"):
                                    content_parts.append(block.text)
                        elif msg_content:
                            content_parts.append(str(msg_content))
                content = "\n".join(content_parts).strip()

            if not content and tools_used:
                # Try to extract text from the LAST AssistantMessage that has
                # a TextBlock.  Only look at AssistantMessage — never
                # UserMessage (would echo the user's own prompt back).
                for msg in reversed(messages):
                    if not isinstance(msg, AssistantMessage):
                        continue
                    msg_content = getattr(msg, "content", [])
                    if not isinstance(msg_content, list):
                        continue
                    for block in msg_content:
                        if isinstance(block, TextBlock) and block.text.strip():
                            content = block.text.strip()
                            break
                    if content:
                        break

                # Last resort: user-friendly generic message (NO internal tool names)
                if not content:
                    content = (
                        "Я выполнил задачу, но не смог сформулировать ответ. "
                        "Попробуй спросить ещё раз!"
                    )
                    logger.warning(
                        "No text content from Claude despite tool usage, using generic fallback",
                        num_tools=len(tools_used),
                    )

            # Fix A: salvage partial output on timeout
            if timed_out:
                if content and content.strip():
                    content = (
                        "⚠️ Ответ обрезан по таймауту "
                        f"({self.config.claude_timeout_seconds}s) — модель не закрыла стрим. "
                        "Ниже частичный результат:\n\n"
                        + content
                    )
                    logger.info(
                        "Returning partial output after timeout",
                        chars=len(content),
                    )
                else:
                    raise ClaudeTimeoutError(
                        f"Claude SDK timed out after {self.config.claude_timeout_seconds}s "
                        "(no partial output to salvage)"
                    )

            # Detect Claude CLI API error fall-through.
            # When CLI exhausts internal retries on Anthropic 4xx/5xx, it gives up
            # and writes "API Error: <code> {...}" as if it were the assistant answer.
            # Without this guard the bot forwards that JSON straight to Telegram
            # (handlers don't check is_error before sending content).
            api_error_match = None
            if isinstance(content, str):
                api_error_match = re.search(
                    r'API Error:\s*([45]\d\d)\s+\{"type":"error"',
                    content,
                )

            is_api_error = api_error_match is not None
            api_error_type = None
            api_request_id = None
            if is_api_error:
                code = api_error_match.group(1)
                api_error_type = f"api_{code}"
                # Extract request_id from original error JSON (Anthropic support reference)
                req_id_match = re.search(r'"request_id":"(req_[A-Za-z0-9]+)"', content)
                if req_id_match:
                    api_request_id = req_id_match.group(1)
                logger.warning(
                    "Claude CLI returned API error as content",
                    api_status=code,
                    session_id=final_session_id,
                    duration_ms=duration_ms,
                    request_id=api_request_id,
                )
                if code == "529":
                    content = (
                        "⚠️ Anthropic API временно перегружен (HTTP 529 Overloaded). "
                        "Попробуй снова через 1-2 минуты."
                    )
                elif code == "429":
                    content = (
                        "⚠️ Превышен лимит запросов к Anthropic API (HTTP 429 Rate Limit). "
                        "Квота Claude Max 20x обновляется раз в 5 часов. "
                        "Попробуй через 15-30 минут или проверь session bomb."
                    )
                elif code in ("401", "403"):
                    content = (
                        f"🔴 Ошибка авторизации Anthropic API (HTTP {code}). "
                        "OAuth credentials могут быть invalid или revoked. "
                        "Проверь /root/.claude/.credentials.json или перелогинься."
                    )
                elif code == "400":
                    content = (
                        "⚠️ Запрос отклонён Anthropic API (HTTP 400 Bad Request). "
                        "Возможно session jsonl corrupt или prompt malformed. "
                        "Попробуй /new для fresh session."
                    )
                elif code.startswith("4"):
                    content = (
                        f"⚠️ Anthropic API отклонил запрос (HTTP {code}). "
                        "Проверь журнал бота для деталей."
                    )
                else:
                    content = (
                        f"⚠️ Anthropic API временно недоступен (HTTP {code}). "
                        "Попробуй снова через 1-2 минуты."
                    )

                # Append request_id footer for Anthropic support reference
                if api_request_id:
                    content = f"{content}\n\n<code>req_id: {api_request_id}</code>"

                # Auto-recovery hook: mark shared auth state down on auth/rate/overload.
                # Recovery daemon polls this state and triggers replay on recovery.
                if code in ("401", "403", "429", "529"):
                    try:
                        import sys as _sys
                        if "/root/claude-agents/scripts" not in _sys.path:
                            _sys.path.insert(0, "/root/claude-agents/scripts")
                        import auth_state as _as  # noqa: E402
                        _kind_map = {"401": "auth_fail", "403": "auth_fail",
                                     "429": "rate_limit", "529": "api_5xx"}
                        _as.set_down(f"sdk_api_{code}", _kind_map[code])
                    except Exception as _e:
                        logger.warning(
                            "auth_state.set_down failed",
                            error=str(_e), api_status=code,
                        )

            # Auto-recovery hook #2: synthetic auth_error pattern (incident
            # 2026-04-10 format). CLI sometimes returns model="<synthetic>" with
            # isApiErrorMessage=true and plain-text content like "Your organization
            # does not have access to Claude...". The API Error regex above does
            # NOT match this shape, so we add a second check on content text.
            if not is_api_error and isinstance(content, str):
                _lc = content.lower()
                _synthetic_kind = None
                if ("organization does not have access" in _lc
                        or "authentication_failed" in _lc
                        or "please login again" in _lc):
                    _synthetic_kind = "auth_fail"
                elif ("rate_limit" in _lc or "rate limit" in _lc
                        or "quota" in _lc):
                    _synthetic_kind = "rate_limit"
                elif "overloaded" in _lc or "api error: 5" in _lc:
                    _synthetic_kind = "api_5xx"
                if _synthetic_kind:
                    try:
                        import sys as _sys
                        if "/root/claude-agents/scripts" not in _sys.path:
                            _sys.path.insert(0, "/root/claude-agents/scripts")
                        import auth_state as _as2  # noqa: E402
                        _as2.set_down(f"sdk_synthetic_{_synthetic_kind}", _synthetic_kind)
                        logger.warning(
                            "synthetic auth error detected in content",
                            error_kind=_synthetic_kind,
                            content_preview=content[:200],
                        )
                        # Replace content with graceful Russian text matching
                        # the outage_middleware text used elsewhere.
                        content = (
                            "⏸ Система на переподключении — подписка/лимиты Anthropic.\n"
                            "Я запомнил твоё сообщение и отвечу, когда backend вернётся."
                        )
                        is_api_error = True
                        api_error_type = f"synthetic_{_synthetic_kind}"
                    except Exception as _e:
                        logger.warning(
                            "synthetic set_down failed",
                            error=str(_e), kind=_synthetic_kind,
                        )

            # Content sanitizer: catch known non-user-friendly patterns from Claude.
            # Check both startswith (primary match) and full-content search for
            # patterns that may appear mid-sentence.
            _SANITIZE_STARTSWITH = (
                "no response requested",
                "no response needed",
                "i don't have any response",
                "i have nothing to add",
                "no further action",
            )
            _SANITIZE_CONTAINS = (
                "task completed. tools used:",
                "✅ task completed. tools used:",
            )
            _content_lower = content.strip().lower() if content else ""
            if _content_lower and (
                any(_content_lower.startswith(p) for p in _SANITIZE_STARTSWITH)
                or any(p in _content_lower for p in _SANITIZE_CONTAINS)
            ):
                logger.info(
                    "Sanitized non-user-friendly response",
                    original_preview=content[:100],
                )
                content = (
                    "Я выполнил задачу, но не смог сформулировать ответ. "
                    "Попробуй спросить ещё раз!"
                )

            return ClaudeResponse(
                content=content,
                session_id=final_session_id,
                cost=cost,
                duration_ms=duration_ms,
                num_turns=len(
                    [
                        m
                        for m in messages
                        if isinstance(m, (UserMessage, AssistantMessage))
                    ]
                ),
                is_error=is_api_error,
                error_type=api_error_type,
                tools_used=tools_used,
                interrupted=interrupted,
            )

        except asyncio.TimeoutError:
            logger.error(
                "Claude SDK command timed out",
                timeout_seconds=self.config.claude_timeout_seconds,
            )
            raise ClaudeTimeoutError(
                f"Claude SDK timed out after {self.config.claude_timeout_seconds}s"
            )

        except CLINotFoundError as e:
            logger.error("Claude CLI not found", error=str(e))
            error_msg = (
                "Claude Code not found. Please ensure Claude is installed:\n"
                "  npm install -g @anthropic-ai/claude-code\n\n"
                "If already installed, try one of these:\n"
                "  1. Add Claude to your PATH\n"
                "  2. Create a symlink: ln -s $(which claude) /usr/local/bin/claude\n"
                "  3. Set CLAUDE_CLI_PATH environment variable"
            )
            raise ClaudeProcessError(error_msg)

        except ProcessError as e:
            error_str = str(e)
            # Include captured stderr for better diagnostics
            captured_stderr = "\n".join(stderr_lines[-20:]) if stderr_lines else ""
            if captured_stderr:
                error_str = f"{error_str}\nStderr: {captured_stderr}"
            logger.error(
                "Claude process failed",
                error=error_str,
                exit_code=getattr(e, "exit_code", None),
                stderr=captured_stderr or None,
            )
            # Check if the process error is MCP-related
            if "mcp" in error_str.lower():
                raise ClaudeMCPError(f"MCP server error: {error_str}")
            raise ClaudeProcessError(f"Claude process error: {error_str}")

        except CLIConnectionError as e:
            error_str = str(e)
            logger.error("Claude connection error", error=error_str)
            # Check if the connection error is MCP-related
            if "mcp" in error_str.lower() or "server" in error_str.lower():
                raise ClaudeMCPError(f"MCP server connection failed: {error_str}")
            raise ClaudeProcessError(f"Failed to connect to Claude: {error_str}")

        except CLIJSONDecodeError as e:
            logger.error("Claude SDK JSON decode error", error=str(e))
            raise ClaudeParsingError(f"Failed to decode Claude response: {str(e)}")

        except ClaudeSDKError as e:
            logger.error("Claude SDK error", error=str(e))
            raise ClaudeProcessError(f"Claude SDK error: {str(e)}")

        except Exception as e:
            exceptions = getattr(e, "exceptions", None)
            if exceptions is not None:
                # ExceptionGroup from TaskGroup operations (Python 3.11+)
                logger.error(
                    "Task group error in Claude SDK",
                    error=str(e),
                    error_type=type(e).__name__,
                    exception_count=len(exceptions),
                    exceptions=[str(ex) for ex in exceptions[:3]],
                )
                raise ClaudeProcessError(
                    f"Claude SDK task error: {exceptions[0] if exceptions else e}"
                )

            logger.error(
                "Unexpected error in Claude SDK",
                error=str(e),
                error_type=type(e).__name__,
            )
            raise ClaudeProcessError(f"Unexpected error: {str(e)}")

    async def _handle_stream_message(
        self, message: Message, stream_callback: Callable[[StreamUpdate], None]
    ) -> None:
        """Handle streaming message from claude-agent-sdk."""
        try:
            if isinstance(message, AssistantMessage):
                # Extract content from assistant message
                content = getattr(message, "content", [])
                text_parts = []
                tool_calls = []

                if content and isinstance(content, list):
                    for block in content:
                        if isinstance(block, ToolUseBlock):
                            tool_calls.append(
                                {
                                    "name": block.name,
                                    "input": block.input,
                                    "id": block.id,
                                }
                            )
                        elif isinstance(block, TextBlock):
                            text_parts.append(block.text)
                        elif isinstance(block, ThinkingBlock):
                            text_parts.append(block.thinking)

                if text_parts or tool_calls:
                    update = StreamUpdate(
                        type="assistant",
                        content=("\n".join(text_parts) if text_parts else None),
                        tool_calls=tool_calls if tool_calls else None,
                    )
                    await stream_callback(update)
                elif content:
                    # Fallback for non-list content
                    update = StreamUpdate(
                        type="assistant",
                        content=str(content),
                    )
                    await stream_callback(update)

            elif isinstance(message, StreamEvent):
                event = message.event or {}
                if event.get("type") == "content_block_delta":
                    delta = event.get("delta", {})
                    if delta.get("type") == "text_delta":
                        text = delta.get("text", "")
                        if text:
                            update = StreamUpdate(
                                type="stream_delta",
                                content=text,
                            )
                            await stream_callback(update)

            elif isinstance(message, UserMessage):
                content = getattr(message, "content", "")
                if content:
                    update = StreamUpdate(
                        type="user",
                        content=content,
                    )
                    await stream_callback(update)

        except Exception as e:
            logger.warning("Stream callback failed", error=str(e))

    def _load_mcp_config(self, config_path: Path) -> Dict[str, Any]:
        """Load MCP server configuration from a JSON file.

        The new claude-agent-sdk expects mcp_servers as a dict, not a file path.
        """
        import json

        try:
            with open(config_path) as f:
                config_data = json.load(f)
            return config_data.get("mcpServers", {})
        except (json.JSONDecodeError, OSError) as e:
            logger.error(
                "Failed to load MCP config", path=str(config_path), error=str(e)
            )
            return {}
