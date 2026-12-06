import tests as _test_environment  # noqa: F401

import unittest

from ysupport.integrations.mcp_server import _StaticBearerTokenVerifier


class StaticBearerTokenVerifierTests(unittest.IsolatedAsyncioTestCase):
    async def test_missing_configured_token_fails_closed(self) -> None:
        verifier = _StaticBearerTokenVerifier(None)

        self.assertIsNone(await verifier.verify_token(""))
        self.assertIsNone(await verifier.verify_token("any-token"))
