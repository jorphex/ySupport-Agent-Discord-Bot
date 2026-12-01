import tests as _test_environment  # noqa: F401

import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch


from ysupport import config
from ysupport.execution.codex_support_home import prepare_codex_support_home
from ysupport.execution.status import (
    _build_codex_session_summary,
    _probe_endpoint_smoke,
    build_ticket_execution_status,
    main as ticket_execution_status_main,
)


class ConfigSummaryTests(unittest.TestCase):
    def test_invalid_boolean_env_keeps_safe_default_and_reports_error(self) -> None:
        config._INVALID_ENV_ERRORS.pop("TEST_BOOLEAN_SETTING", None)
        try:
            with patch.dict(
                os.environ,
                {"TEST_BOOLEAN_SETTING": "treu"},
            ):
                value = config._env_bool("TEST_BOOLEAN_SETTING", default=True)

            self.assertTrue(value)
            self.assertEqual(
                config._INVALID_ENV_ERRORS["TEST_BOOLEAN_SETTING"],
                "TEST_BOOLEAN_SETTING must be a boolean",
            )
        finally:
            config._INVALID_ENV_ERRORS.pop("TEST_BOOLEAN_SETTING", None)

    def test_invalid_integer_env_keeps_default_and_reports_error(self) -> None:
        config._INVALID_ENV_ERRORS.pop("TEST_INTEGER_SETTING", None)
        try:
            with patch.dict(
                os.environ,
                {"TEST_INTEGER_SETTING": "sixty"},
            ):
                value = config._env_int("TEST_INTEGER_SETTING", 60)

            self.assertEqual(value, 60)
            self.assertEqual(
                config._INVALID_ENV_ERRORS["TEST_INTEGER_SETTING"],
                "TEST_INTEGER_SETTING must be an integer",
            )
        finally:
            config._INVALID_ENV_ERRORS.pop("TEST_INTEGER_SETTING", None)

    def test_ticket_execution_runtime_validation_covers_active_shadow_codex(
        self,
    ) -> None:
        with patch.multiple(
            config,
            TICKET_EXECUTION_ENDPOINT="subprocess",
            TICKET_EXECUTION_SUBPROCESS_COMMAND=["external-worker"],
            TICKET_EXECUTION_FALLBACK_ENDPOINT="",
            TICKET_EXECUTION_SHADOW_ENDPOINT="codex_support_exec",
            TICKET_EXECUTION_CANARY_ENDPOINT="",
            TICKET_EXECUTION_CODEX_HOME=None,
        ):
            with self.assertRaisesRegex(
                ValueError,
                "requires TICKET_EXECUTION_CODEX_HOME",
            ):
                config.validate_ticket_execution_runtime_config()

    def test_ticket_execution_runtime_validation_requires_explicit_mcp_url(
        self,
    ) -> None:
        with patch.multiple(
            config,
            TICKET_EXECUTION_ENDPOINT="codex_support_exec",
            TICKET_EXECUTION_FALLBACK_ENDPOINT="",
            TICKET_EXECUTION_SHADOW_ENDPOINT="",
            TICKET_EXECUTION_CANARY_ENDPOINT="",
            TICKET_EXECUTION_CODEX_HOME="/tmp/codex-home",
            MCP_SERVER_API_KEY="mcp-key",
            TICKET_EXECUTION_CODEX_YSUPPORT_MCP_URL="",
        ):
            with self.assertRaisesRegex(
                ValueError,
                "requires TICKET_EXECUTION_CODEX_YSUPPORT_MCP_URL",
            ):
                config.validate_ticket_execution_runtime_config()

    def test_ticket_execution_runtime_validation_covers_active_canary_codex(
        self,
    ) -> None:
        with patch.multiple(
            config,
            TICKET_EXECUTION_ENDPOINT="subprocess",
            TICKET_EXECUTION_SUBPROCESS_COMMAND=["external-worker"],
            TICKET_EXECUTION_FALLBACK_ENDPOINT="",
            TICKET_EXECUTION_SHADOW_ENDPOINT="",
            TICKET_EXECUTION_CANARY_ENDPOINT="codex_support_exec",
            TICKET_EXECUTION_CANARY_CHANNEL_IDS={"42"},
            TICKET_EXECUTION_CANARY_INTENTS=set(),
            TICKET_EXECUTION_CODEX_HOME=None,
        ):
            with self.assertRaisesRegex(
                ValueError,
                "requires TICKET_EXECUTION_CODEX_HOME",
            ):
                config.validate_ticket_execution_runtime_config()

    def test_unselected_canary_is_not_an_active_execution_mode(self) -> None:
        with patch.multiple(
            config,
            TICKET_EXECUTION_ENDPOINT="subprocess",
            TICKET_EXECUTION_SUBPROCESS_COMMAND=["external-worker"],
            TICKET_EXECUTION_FALLBACK_ENDPOINT="",
            TICKET_EXECUTION_SHADOW_ENDPOINT="",
            TICKET_EXECUTION_CANARY_ENDPOINT="codex_support_exec",
            TICKET_EXECUTION_CANARY_CHANNEL_IDS=set(),
            TICKET_EXECUTION_CANARY_INTENTS=set(),
            TICKET_EXECUTION_CODEX_HOME=None,
        ):
            self.assertEqual(config.ticket_execution_endpoint_modes(), ("subprocess",))
            config.validate_ticket_execution_runtime_config()

    def test_runtime_environment_validation_requires_core_bot_settings(self) -> None:
        original_openai = config.OPENAI_API_KEY
        original_token = config.DISCORD_BOT_TOKEN
        original_category = config.YEARN_TICKET_CATEGORY_ID
        original_trigger = config.YEARN_PUBLIC_TRIGGER_CHAR
        original_pr_channel = config.PR_MARKETING_CHANNEL_ID
        try:
            config.OPENAI_API_KEY = None
            config.DISCORD_BOT_TOKEN = None
            config.YEARN_TICKET_CATEGORY_ID = None
            config.YEARN_PUBLIC_TRIGGER_CHAR = None
            config.PR_MARKETING_CHANNEL_ID = None
            with self.assertRaises(ValueError) as exc:
                config.validate_runtime_environment_config()
        finally:
            config.OPENAI_API_KEY = original_openai
            config.DISCORD_BOT_TOKEN = original_token
            config.YEARN_TICKET_CATEGORY_ID = original_category
            config.YEARN_PUBLIC_TRIGGER_CHAR = original_trigger
            config.PR_MARKETING_CHANNEL_ID = original_pr_channel

        self.assertIn("OPENAI_API_KEY is required", str(exc.exception))
        self.assertIn("DISCORD_BOT_TOKEN is required", str(exc.exception))




class TicketExecutionStatusTests(unittest.TestCase):
    def test_smoke_probe_does_not_modify_the_configured_codex_state(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            home = Path(temp_dir) / "home"
            home.mkdir()
            managed_config = home / "config.toml"
            managed_config.write_text("# operator fixture", encoding="utf-8")
            sessions = Path(temp_dir) / "sessions"
            with patch.multiple(
                config,
                TICKET_EXECUTION_ENDPOINT="codex_support_exec",
                TICKET_EXECUTION_FALLBACK_ENDPOINT="",
                TICKET_EXECUTION_CANARY_ENDPOINT="",
                TICKET_EXECUTION_SHADOW_ENDPOINT="",
                TICKET_EXECUTION_CODEX_HOME=str(home),
                TICKET_EXECUTION_CODEX_SESSION_DIR=str(sessions),
                TICKET_EXECUTION_CODEX_AUTH_LINK_SOURCE=None,
                TICKET_EXECUTION_CODEX_YSUPPORT_MCP_URL="http://127.0.0.1:8001/mcp",
                MCP_SERVER_API_KEY="fixture",
            ):
                result = _probe_endpoint_smoke()
                missing_home = Path(temp_dir) / "new" / "home"
                with patch.object(config, "TICKET_EXECUTION_CODEX_HOME", str(missing_home)):
                    before_first_boot = _probe_endpoint_smoke()
            self.assertTrue(result["ok"], result["error"])
            self.assertTrue(before_first_boot["ok"], before_first_boot["error"])
            self.assertEqual(managed_config.read_text(encoding="utf-8"), "# operator fixture")
            self.assertEqual(list(home.iterdir()), [managed_config])
            self.assertFalse(missing_home.parent.exists())
            self.assertFalse(sessions.exists())

    def test_smoke_probe_rejects_unusable_configured_codex_state(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            blocked = root / "file"
            blocked.write_text("# fixture", encoding="utf-8")
            with patch.multiple(
                config,
                TICKET_EXECUTION_ENDPOINT="codex_support_exec",
                TICKET_EXECUTION_FALLBACK_ENDPOINT="",
                TICKET_EXECUTION_CANARY_ENDPOINT="",
                TICKET_EXECUTION_SHADOW_ENDPOINT="",
                TICKET_EXECUTION_CODEX_HOME=str(root / "home"),
                TICKET_EXECUTION_CODEX_SESSION_DIR=str(root / "sessions"),
                TICKET_EXECUTION_CODEX_AUTH_LINK_SOURCE=None,
                TICKET_EXECUTION_CODEX_YSUPPORT_MCP_URL="http://127.0.0.1:8001/mcp",
                MCP_SERVER_API_KEY="fixture",
            ):
                for setting in ("TICKET_EXECUTION_CODEX_HOME", "TICKET_EXECUTION_CODEX_SESSION_DIR"):
                    with self.subTest(setting=setting), patch.object(config, setting, str(blocked)):
                        result = _probe_endpoint_smoke()
                        self.assertFalse(result["ok"])
                        self.assertIn("is not a directory", result["error"])
            self.assertEqual(list(root.iterdir()), [blocked])
            self.assertEqual(blocked.read_text(encoding="utf-8"), "# fixture")

    def test_smoke_probe_detects_blocked_home_files_without_writing(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            auth_source = root / "auth-source.json"
            auth_source.write_text("{}", encoding="utf-8")
            with patch.multiple(
                config,
                TICKET_EXECUTION_ENDPOINT="codex_support_exec",
                TICKET_EXECUTION_FALLBACK_ENDPOINT="",
                TICKET_EXECUTION_CANARY_ENDPOINT="",
                TICKET_EXECUTION_SHADOW_ENDPOINT="",
                TICKET_EXECUTION_CODEX_SESSION_DIR=str(root / "sessions"),
                TICKET_EXECUTION_CODEX_YSUPPORT_MCP_URL="http://127.0.0.1:8001/mcp",
                MCP_SERVER_API_KEY="fixture",
            ):
                for filename in ("config.toml", "ysupport_instructions.md", "auth.json"):
                    with self.subTest(filename=filename):
                        home = root / f"home-{filename}"
                        blocked = home / filename
                        blocked.mkdir(parents=True)
                        with patch.multiple(
                            config,
                            TICKET_EXECUTION_CODEX_HOME=str(home),
                            TICKET_EXECUTION_CODEX_AUTH_LINK_SOURCE=str(auth_source),
                        ):
                            result = _probe_endpoint_smoke()
                        self.assertFalse(result["ok"])
                        self.assertIn(filename, result["error"])
                        self.assertEqual(list(home.iterdir()), [blocked])

                home = root / "replaceable"
                (home / "auth.json").mkdir(parents=True)
                linked = home / "config.toml"
                linked.symlink_to(home / "auth.json", target_is_directory=True)
                with patch.multiple(
                    config,
                    TICKET_EXECUTION_CODEX_HOME=str(home),
                    TICKET_EXECUTION_CODEX_AUTH_LINK_SOURCE=None,
                ):
                    result = _probe_endpoint_smoke()
                self.assertTrue(result["ok"], result["error"])
                self.assertTrue(linked.is_symlink())
                self.assertFalse((root / "sessions").exists())
                self.assertEqual(auth_source.read_text(encoding="utf-8"), "{}")

    def test_preparing_another_users_codex_home_leaves_it_untouched(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            home = Path(temp_dir)
            with patch("ysupport.execution.codex_support_home.os.geteuid", return_value=home.stat().st_uid + 1):
                with self.assertRaises(PermissionError):
                    prepare_codex_support_home(
                        codex_home=home,
                        ysupport_mcp_url="",
                        mcp_server_api_key="",
                    )
            self.assertEqual(list(home.iterdir()), [])

    def test_smoke_and_startup_handle_a_looping_auth_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            home = root / "home"
            home.mkdir()
            source = root / "operator-auth.json"
            source.write_text("{}", encoding="utf-8")
            link = home / "auth.json"
            link.symlink_to(link.name)
            with patch.multiple(
                config,
                TICKET_EXECUTION_ENDPOINT="codex_support_exec",
                TICKET_EXECUTION_FALLBACK_ENDPOINT="",
                TICKET_EXECUTION_CANARY_ENDPOINT="",
                TICKET_EXECUTION_SHADOW_ENDPOINT="",
                TICKET_EXECUTION_CODEX_HOME=str(home),
                TICKET_EXECUTION_CODEX_SESSION_DIR=str(root / "sessions"),
                TICKET_EXECUTION_CODEX_AUTH_LINK_SOURCE=str(source),
                TICKET_EXECUTION_CODEX_YSUPPORT_MCP_URL="http://127.0.0.1:8001/mcp",
                MCP_SERVER_API_KEY="fixture",
            ):
                smoke = _probe_endpoint_smoke()
            self.assertTrue(smoke["ok"], smoke["error"])
            self.assertEqual(list(home.iterdir()), [link])
            self.assertEqual(link.readlink(), Path(link.name))

            prepare_codex_support_home(
                codex_home=home, ysupport_mcp_url="", mcp_server_api_key="", auth_link_source=source,
            )
            self.assertEqual(link.resolve(strict=True), source)
            link_metadata = link.lstat()
            prepare_codex_support_home(
                codex_home=home, ysupport_mcp_url="", mcp_server_api_key="", auth_link_source=source,
            )
            self.assertEqual(link.lstat().st_ino, link_metadata.st_ino)
            self.assertEqual(source.read_text(encoding="utf-8"), "{}")

    def test_missing_session_directory_is_reported_without_creation(self) -> None:
        original_session_dir = config.TICKET_EXECUTION_CODEX_SESSION_DIR
        try:
            with tempfile.TemporaryDirectory() as temp_dir:
                missing_path = Path(temp_dir) / "missing-sessions"
                config.TICKET_EXECUTION_CODEX_SESSION_DIR = str(missing_path)

                summary = _build_codex_session_summary()

                self.assertEqual(summary["active_sessions"], 0)
                self.assertFalse(missing_path.exists())
        finally:
            config.TICKET_EXECUTION_CODEX_SESSION_DIR = original_session_dir

    def test_ticket_execution_status_main_returns_nonzero_without_codex_home(
        self,
    ) -> None:
        original_mode = config.TICKET_EXECUTION_ENDPOINT
        original_fallback = config.TICKET_EXECUTION_FALLBACK_ENDPOINT
        original_home = config.TICKET_EXECUTION_CODEX_HOME
        try:
            config.TICKET_EXECUTION_ENDPOINT = "codex_support_exec"
            config.TICKET_EXECUTION_FALLBACK_ENDPOINT = ""
            config.TICKET_EXECUTION_CODEX_HOME = None
            captured = io.StringIO()
            with patch(
                'ysupport.execution.status.get_repo_context_status',
                return_value={"state": "disabled", "fresh": False},
            ):
                with redirect_stdout(captured):
                    exit_code = ticket_execution_status_main([])
        finally:
            config.TICKET_EXECUTION_ENDPOINT = original_mode
            config.TICKET_EXECUTION_FALLBACK_ENDPOINT = original_fallback
            config.TICKET_EXECUTION_CODEX_HOME = original_home

        self.assertEqual(exit_code, 1)
        payload = json.loads(captured.getvalue())
        self.assertFalse(payload["ticket_execution"]["validation_ok"])
        self.assertIn(
            "requires TICKET_EXECUTION_CODEX_HOME",
            payload["ticket_execution"]["validation_error"],
        )

    def test_ticket_execution_status_main_returns_nonzero_for_invalid_runtime_env(
        self,
    ) -> None:
        original_token = config.DISCORD_BOT_TOKEN
        original_category = config.YEARN_TICKET_CATEGORY_ID
        try:
            config.DISCORD_BOT_TOKEN = None
            config.YEARN_TICKET_CATEGORY_ID = None
            captured = io.StringIO()
            with patch(
                'ysupport.execution.status.get_repo_context_status',
                return_value={"state": "disabled", "fresh": False},
            ):
                with redirect_stdout(captured):
                    exit_code = ticket_execution_status_main([])
        finally:
            config.DISCORD_BOT_TOKEN = original_token
            config.YEARN_TICKET_CATEGORY_ID = original_category

        self.assertEqual(exit_code, 1)
        payload = json.loads(captured.getvalue())
        self.assertFalse(payload["runtime_environment"]["validation_ok"])
        self.assertIn(
            "DISCORD_BOT_TOKEN is required",
            payload["runtime_environment"]["validation_error"],
        )

    def test_build_ticket_execution_status_resolves_relative_command_against_configured_cwd(
        self,
    ) -> None:
        original_mode = config.TICKET_EXECUTION_ENDPOINT
        original_fallback = config.TICKET_EXECUTION_FALLBACK_ENDPOINT
        original_command = config.TICKET_EXECUTION_SUBPROCESS_COMMAND
        original_cwd = config.TICKET_EXECUTION_SUBPROCESS_CWD
        try:
            with tempfile.TemporaryDirectory() as temp_dir:
                worker_path = os.path.join(temp_dir, "worker.sh")
                with open(worker_path, "w", encoding="utf-8") as worker_file:
                    worker_file.write("#!/bin/sh\nexit 0\n")
                os.chmod(worker_path, 0o755)
                config.TICKET_EXECUTION_ENDPOINT = "subprocess"
                config.TICKET_EXECUTION_FALLBACK_ENDPOINT = ""
                config.TICKET_EXECUTION_SUBPROCESS_COMMAND = ["./worker.sh", "--json"]
                config.TICKET_EXECUTION_SUBPROCESS_CWD = temp_dir
                with patch(
                    'ysupport.execution.status.get_repo_context_status',
                    return_value={"state": "ready", "fresh": True},
                ):
                    status = build_ticket_execution_status()
        finally:
            config.TICKET_EXECUTION_ENDPOINT = original_mode
            config.TICKET_EXECUTION_FALLBACK_ENDPOINT = original_fallback
            config.TICKET_EXECUTION_SUBPROCESS_COMMAND = original_command
            config.TICKET_EXECUTION_SUBPROCESS_CWD = original_cwd

        primary_probe = status["ticket_execution"]["primary_command_probe"]
        self.assertIsNotNone(primary_probe)
        assert primary_probe is not None
        self.assertTrue(primary_probe["available"])
        self.assertEqual(primary_probe["resolved_path"], os.path.realpath(worker_path))
