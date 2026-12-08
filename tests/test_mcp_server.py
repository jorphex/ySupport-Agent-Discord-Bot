import tests as _test_environment  # noqa: F401

import asyncio
import logging
import socket
import unittest
import urllib.error
import urllib.request

import uvicorn

from ysupport.integrations.mcp_server import (
    _EventDrivenUvicornServer,
    _HealthcheckAccessLogFilter,
    _StaticBearerTokenVerifier,
    _build_mcp_server,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class StaticBearerTokenVerifierTests(unittest.IsolatedAsyncioTestCase):
    async def test_missing_configured_token_fails_closed(self) -> None:
        verifier = _StaticBearerTokenVerifier(None)

        self.assertIsNone(await verifier.verify_token(""))
        self.assertIsNone(await verifier.verify_token("any-token"))


class HealthcheckAndServerTests(unittest.IsolatedAsyncioTestCase):
    def test_access_log_filter_suppresses_only_ok_healthcheck(self) -> None:
        log_filter = _HealthcheckAccessLogFilter()

        def make_record(path: str, status: int) -> logging.LogRecord:
            return logging.LogRecord(
                name="uvicorn.access",
                level=logging.INFO,
                pathname=__file__,
                lineno=1,
                msg='%s - "%s %s HTTP/%s" %d',
                args=("127.0.0.1:12345", "GET", path, "1.1", status),
                exc_info=None,
            )

        self.assertFalse(log_filter.filter(make_record("/health", 200)))
        self.assertTrue(log_filter.filter(make_record("/health", 500)))
        self.assertTrue(log_filter.filter(make_record("/mcp", 401)))

    async def test_health_route_unauthenticated_and_mcp_requires_auth(self) -> None:
        port = _free_port()
        mcp_app = _build_mcp_server(
            host="127.0.0.1",
            port=port,
            api_key="test-token",
        ).streamable_http_app()
        server = _EventDrivenUvicornServer(
            uvicorn.Config(
                mcp_app,
                host="127.0.0.1",
                port=port,
                log_level="warning",
                date_header=False,
            )
        )
        serve_task = asyncio.create_task(server.serve())
        try:
            for _ in range(50):
                if server.started:
                    break
                await asyncio.sleep(0.02)
            self.assertTrue(server.started)

            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

            def get_health() -> tuple[int, str]:
                with opener.open(f"http://127.0.0.1:{port}/health", timeout=2) as resp:
                    return resp.status, resp.read().decode("utf-8")

            status, body = await asyncio.to_thread(get_health)
            self.assertEqual(status, 200)
            self.assertEqual(body, "ok")

            def post_mcp_unauth() -> int:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/mcp", method="POST"
                )
                try:
                    opener.open(req, timeout=2)
                    return 200
                except urllib.error.HTTPError as exc:
                    return exc.code

            self.assertEqual(await asyncio.to_thread(post_mcp_unauth), 401)
        finally:
            server.should_exit = True
            await asyncio.wait_for(serve_task, timeout=3.0)
