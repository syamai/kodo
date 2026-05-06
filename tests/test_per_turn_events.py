"""Tests for per-turn event emission in ClaudeCodeOrchestrator.

Covers the four additive JSONL events introduced for per-tool timeline data:
``assistant_text``, ``assistant_thinking``, ``tool_use_start``, ``tool_use_end``.
"""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


# ── Shared scaffolding ─────────────────────────────────────────────────


@contextlib.contextmanager
def _patches(fake_client_cls, done_signal, env_overrides=None):
    """Stub SDK + MCP + log for an in-memory cycle run.

    log is patched with autospec so we can inspect ``emit`` call args without
    touching the filesystem.
    """
    mock_mcp = MagicMock(_mcp_server=MagicMock())
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    if env_overrides:
        env.update(env_overrides)
    with (
        patch.dict(os.environ, env, clear=True),
        patch("claude_agent_sdk.ClaudeSDKClient", fake_client_cls),
        patch(
            "kodo.orchestrators.claude_code.build_mcp_server",
            autospec=True,
            return_value=mock_mcp,
        ),
        patch(
            "kodo.orchestrators.claude_code.build_cycle_prompt",
            autospec=True,
            return_value="go",
        ),
        patch(
            "kodo.orchestrators.claude_code.DoneSignal",
            autospec=True,
            return_value=done_signal,
        ),
        patch("kodo.orchestrators.claude_code.VerificationState", autospec=True),
        patch("kodo.orchestrators.claude_code.log", autospec=True) as mock_log,
    ):
        yield mock_log


def _make_client(messages):
    class FakeClient:
        def __init__(self, options=None):
            self.options = options

        async def connect(self):
            pass

        async def query(self, prompt):
            pass

        async def receive_response(self):
            for msg in messages:
                yield msg

        async def disconnect(self):
            pass

    return FakeClient


def _result_msg(*, result="done", num_turns=1, cost=0.01, is_error=False):
    from claude_agent_sdk import ResultMessage

    return ResultMessage(
        subtype="result",
        duration_ms=10,
        duration_api_ms=5,
        is_error=is_error,
        num_turns=num_turns,
        session_id="s",
        total_cost_usd=cost,
        result=result,
    )


def _orch():
    from kodo.orchestrators.claude_code import ClaudeCodeOrchestrator

    return ClaudeCodeOrchestrator(model="sonnet")


def _events(mock_log) -> list[tuple[str, dict]]:
    """Extract (event_name, payload) tuples from a mocked log.emit call list."""
    out = []
    for call in mock_log.emit.call_args_list:
        args, kwargs = call
        name = args[0] if args else kwargs.get("event")
        payload = dict(kwargs)
        out.append((name, payload))
    return out


# ── Mixed-content message ──────────────────────────────────────────────


def _build_mixed_message():
    """An AssistantMessage with one of each block type, plus a ResultMessage."""
    from claude_agent_sdk import (
        AssistantMessage,
        TextBlock,
        ThinkingBlock,
        ToolResultBlock,
        ToolUseBlock,
    )

    assistant = AssistantMessage(
        content=[
            TextBlock(text="hello world"),
            ThinkingBlock(thinking="I should read a file", signature="sig-xyz"),
            ToolUseBlock(
                id="tu_001",
                name="Read",
                input={"path": "README.md"},
            ),
            ToolResultBlock(
                tool_use_id="tu_001",
                content="file contents",
                is_error=False,
            ),
        ],
        model="claude-sonnet",
        message_id="msg_42",
    )
    return assistant


# ── Tests ──────────────────────────────────────────────────────────────


class TestPerTurnEvents:
    def test_emits_four_event_types(self, tmp_path: Path):
        """All four block types produce their corresponding events with correct fields."""
        done = MagicMock(called=True, success=True, summary="ok")
        msgs = [_build_mixed_message(), _result_msg()]
        FakeClient = _make_client(msgs)

        with _patches(
            FakeClient, done, env_overrides={"KODO_LOG_PER_TURN": "1"}
        ) as mock_log:
            _orch().cycle(
                goal="g",
                project_dir=tmp_path,
                team=MagicMock(spec=dict),
                max_exchanges=5,
            )

        events = _events(mock_log)
        names = [n for n, _ in events]

        assert "assistant_text" in names
        assert "assistant_thinking" in names
        assert "tool_use_start" in names
        assert "tool_use_end" in names

        by_name = {n: p for n, p in events}

        text_evt = by_name["assistant_text"]
        assert text_evt["orchestrator"] == "claude_code"
        assert text_evt["text"] == "hello world"
        assert text_evt["message_id"] == "msg_42"

        think_evt = by_name["assistant_thinking"]
        assert think_evt["orchestrator"] == "claude_code"
        assert think_evt["text"] == "I should read a file"
        assert think_evt["signature"] == "sig-xyz"

        start_evt = by_name["tool_use_start"]
        assert start_evt["orchestrator"] == "claude_code"
        assert start_evt["tool_name"] == "Read"
        assert start_evt["tool_use_id"] == "tu_001"
        assert start_evt["message_id"] == "msg_42"
        # tool_input is truncated/stringified
        assert "README.md" in start_evt["tool_input"]

        end_evt = by_name["tool_use_end"]
        assert end_evt["orchestrator"] == "claude_code"
        assert end_evt["tool_use_id"] == "tu_001"
        assert end_evt["output"] == "file contents"
        assert end_evt["is_error"] is False

    def test_orchestrator_response_still_emitted(self, tmp_path: Path):
        """Adding per-turn handling must not regress the existing ResultMessage path."""
        done = MagicMock(called=True, success=True, summary="ok")
        msgs = [_build_mixed_message(), _result_msg(result="all good", cost=0.02)]
        FakeClient = _make_client(msgs)

        with _patches(FakeClient, done) as mock_log:
            _orch().cycle(
                goal="g",
                project_dir=tmp_path,
                team=MagicMock(spec=dict),
                max_exchanges=5,
            )

        names = [n for n, _ in _events(mock_log)]
        assert "orchestrator_response" in names

    def test_default_off_suppresses_per_turn_events(self, tmp_path: Path):
        """Default (no env var set) is opt-in: per-turn events suppressed, ResultMessage path intact."""
        done = MagicMock(called=True, success=True, summary="ok")
        msgs = [_build_mixed_message(), _result_msg()]
        FakeClient = _make_client(msgs)

        # No env_overrides → KODO_LOG_PER_TURN unset → default-off.
        with _patches(FakeClient, done) as mock_log:
            _orch().cycle(
                goal="g",
                project_dir=tmp_path,
                team=MagicMock(spec=dict),
                max_exchanges=5,
            )

        names = [n for n, _ in _events(mock_log)]
        assert "assistant_text" not in names
        assert "assistant_thinking" not in names
        assert "tool_use_start" not in names
        assert "tool_use_end" not in names
        assert "orchestrator_response" in names

    def test_explicit_opt_out_via_env_var(self, tmp_path: Path):
        """KODO_LOG_PER_TURN=0 explicitly disables per-turn events."""
        done = MagicMock(called=True, success=True, summary="ok")
        msgs = [_build_mixed_message(), _result_msg()]
        FakeClient = _make_client(msgs)

        with _patches(
            FakeClient, done, env_overrides={"KODO_LOG_PER_TURN": "0"}
        ) as mock_log:
            _orch().cycle(
                goal="g",
                project_dir=tmp_path,
                team=MagicMock(spec=dict),
                max_exchanges=5,
            )

        names = [n for n, _ in _events(mock_log)]
        assert "assistant_text" not in names
        assert "tool_use_start" not in names
        assert "orchestrator_response" in names

    def test_long_payloads_are_truncated(self, tmp_path: Path):
        """tool_input and output longer than 5000 chars are clipped with a marker."""
        from claude_agent_sdk import (
            AssistantMessage,
            ToolResultBlock,
            ToolUseBlock,
        )

        long_value = "x" * 10_000
        long_output = "y" * 10_000
        assistant = AssistantMessage(
            content=[
                ToolUseBlock(
                    id="tu_big",
                    name="Edit",
                    input={"path": "a.py", "blob": long_value},
                ),
                ToolResultBlock(
                    tool_use_id="tu_big",
                    content=long_output,
                    is_error=False,
                ),
            ],
            model="claude-sonnet",
            message_id="msg_big",
        )
        done = MagicMock(called=True, success=True, summary="ok")
        FakeClient = _make_client([assistant, _result_msg()])

        with _patches(
            FakeClient, done, env_overrides={"KODO_LOG_PER_TURN": "1"}
        ) as mock_log:
            _orch().cycle(
                goal="g",
                project_dir=tmp_path,
                team=MagicMock(spec=dict),
                max_exchanges=5,
            )

        by_name = {n: p for n, p in _events(mock_log)}
        start = by_name["tool_use_start"]
        end = by_name["tool_use_end"]

        # 5000 chars + suffix
        assert len(start["tool_input"]) == 5000 + len("...(truncated)")
        assert start["tool_input"].endswith("...(truncated)")
        assert len(end["output"]) == 5000 + len("...(truncated)")
        assert end["output"].endswith("...(truncated)")


class TestTruncateHelper:
    """Direct unit tests for the truncation helper."""

    def test_short_value_unchanged(self):
        from kodo.orchestrators.claude_code import _truncate

        assert _truncate("abc", 100) == "abc"

    def test_long_value_clipped(self):
        from kodo.orchestrators.claude_code import _truncate

        out = _truncate("a" * 50, 10)
        assert out == "a" * 10 + "...(truncated)"

    def test_non_str_coerced(self):
        """Non-string inputs (dicts, ints) are stringified before clipping."""
        from kodo.orchestrators.claude_code import _truncate

        assert _truncate({"k": "v"}, 100) == "{'k': 'v'}"
        assert _truncate(12345, 100) == "12345"

    @pytest.mark.parametrize("value", [None, [], {}])
    def test_falsy_values_handled(self, value):
        from kodo.orchestrators.claude_code import _truncate

        # Should not raise; produces the str() of the value.
        assert _truncate(value, 100) == str(value)
