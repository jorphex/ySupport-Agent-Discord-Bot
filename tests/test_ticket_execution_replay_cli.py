import tests as _test_environment  # noqa: F401

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ysupport import config
from ysupport.execution.replay_cli import (
    execute_request_json,
)
from ysupport.execution.transport import build_smoke_transport_request


class TicketExecutionReplayCliTests(unittest.IsolatedAsyncioTestCase):
    async def test_execute_request_json_isolates_state_and_removes_temporary_home(
        self,
    ) -> None:
        original_session_dir = config.TICKET_EXECUTION_CODEX_SESSION_DIR
        original_home = config.TICKET_EXECUTION_CODEX_HOME
        observed = {}

        class _FakeEndpoint:
            async def execute_json_turn(self, request_json: str) -> str:
                assert (observed["home"] / "config.toml").is_file()
                assert config.TICKET_EXECUTION_CODEX_HOME == original_home
                return '{"ok":true}'

        def build_endpoint():
            observed["session_dir"] = config.TICKET_EXECUTION_CODEX_SESSION_DIR
            home = Path(config.TICKET_EXECUTION_CODEX_HOME)
            home.mkdir()
            (home / "config.toml").write_text("replay", encoding="utf-8")
            observed["home"] = home
            return _FakeEndpoint()

        with patch(
            'ysupport.execution.replay_cli.build_ticket_execution_json_endpoint',
            side_effect=build_endpoint,
        ):
            response_json = await execute_request_json(
                '{"request":"demo"}',
                mode="codex_support_exec",
                fallback_mode="",
            )

        self.assertEqual(response_json, '{"ok":true}')
        self.assertIsNone(observed["session_dir"])
        self.assertNotEqual(str(observed["home"]), original_home)
        self.assertFalse(observed["home"].exists())
        self.assertEqual(config.TICKET_EXECUTION_CODEX_HOME, original_home)
        self.assertEqual(
            config.TICKET_EXECUTION_CODEX_SESSION_DIR,
            original_session_dir,
        )

    async def test_fresh_session_requires_explicit_isolated_directory(self) -> None:
        with self.assertRaisesRegex(ValueError, "explicit replay session_dir"):
            await execute_request_json(
                '{"request":"demo"}',
                fresh_session=True,
            )

    async def test_replay_rejects_configured_live_session_directory(self) -> None:
        with tempfile.TemporaryDirectory() as session_dir:
            original_session_dir = config.TICKET_EXECUTION_CODEX_SESSION_DIR
            config.TICKET_EXECUTION_CODEX_SESSION_DIR = session_dir
            try:
                with self.assertRaisesRegex(ValueError, "configured live session"):
                    await execute_request_json(
                        '{"request":"demo"}',
                        session_dir=session_dir,
                    )
            finally:
                config.TICKET_EXECUTION_CODEX_SESSION_DIR = original_session_dir

    async def test_native_replay_home_persists_without_touching_configured_home(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            live = root / "live-home"
            live.mkdir()
            live_config = live / "config.toml"
            live_config.write_text("# live fixture", encoding="utf-8")
            initial = live_config.stat()
            sessions = root / "replay"
            request = build_smoke_transport_request().to_json()
            with patch.multiple(
                config,
                TICKET_EXECUTION_CODEX_HOME=str(live),
                TICKET_EXECUTION_CODEX_SESSION_DIR=str(root / "live-sessions"),
                TICKET_EXECUTION_CODEX_AUTH_LINK_SOURCE=None,
                TICKET_EXECUTION_CODEX_YSUPPORT_MCP_URL="http://127.0.0.1:8001/mcp",
                MCP_SERVER_API_KEY="fixture",
            ):
                for _ in range(2):
                    result = await execute_request_json(
                        request, mode="codex_support_exec", fallback_mode="", session_dir=str(sessions),
                    )
                    self.assertIn("ticket_execution_smoke_ok:", result)
                self.assertTrue((sessions / "codex-home/config.toml").is_file())
                self.assertEqual(live_config.read_text(encoding="utf-8"), "# live fixture")
                self.assertEqual(live_config.stat().st_ino, initial.st_ino)
                alias = root / "alias"
                alias.symlink_to(live, target_is_directory=True)
                with self.assertRaisesRegex(ValueError, "configured live Codex home"):
                    await execute_request_json(request, session_dir=str(alias / "nested"))
                wrong_home = root / "wrong-home"
                wrong_home.mkdir()
                (wrong_home / "codex-home").symlink_to(live, target_is_directory=True)
                with self.assertRaisesRegex(ValueError, "must be contained"):
                    await execute_request_json(request, session_dir=str(wrong_home))
