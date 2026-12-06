import tests as _test_environment  # noqa: F401

import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch


import discord

from ysupport import config
from ysupport.bot.state import (
    TicketInvestigationJob,
    clear_public_conversation,
    public_conversations,
    PublicConversation,
)
from ysupport.integrations.handoff import (
    TelegramSentMessage,
)
from ysupport.execution.contracts import (
    TicketAgentFlowOutcome,
)
from ysupport.bot.client import (
    TicketBot,
)
from tests.ticket_flow_test_support import (
    FakeInvestigationExecutor as _FakeInvestigationExecutor,
    TicketFlowTestCase,
)
from tests.test_ticket_intake import (
    _FakeOriginalMessage,
    _FakePublicChannel,
    _FakeTriggerMessage,
)


class TicketFlowTests(TicketFlowTestCase):
    async def test_public_trigger_applies_outer_boundary_before_executor(self) -> None:
        original_author_id = 70
        channel_id = 71
        original_message = _FakeOriginalMessage(
            author_id=original_author_id,
            content="We want a marketing partnership with Yearn",
        )
        trigger_channel = _FakePublicChannel(channel_id, original_message)
        trigger_message = _FakeTriggerMessage(
            trigger_channel,
            reference_message_id=12345,
        )

        class _FailingExecutor:
            async def execute_turn(self, request, hooks=None):
                raise AssertionError("Boundary reply should stop before executor runs.")

        async def fake_boundary(_text: str, **_context):
            return {
                "classification": "business_boundary",
                "tripwire_triggered": True,
                "message": "Boundary reply",
            }

        bot = TicketBot(intents=discord.Intents.none())
        bot.investigation_executor = _FailingExecutor()

        with patch('ysupport.bot.client._outer_support_boundary_result', new=fake_boundary):
            handled = await bot._handle_public_trigger_message(trigger_message, "y")

        self.assertTrue(handled)
        self.assertEqual(len(original_message.replies), 1)
        self.assertEqual(original_message.replies[0][0], "Boundary reply")
        self.assertFalse(original_message.replies[0][1]["mention_author"])

    async def test_public_trigger_outer_setup_failure_replies_and_clears_state(
        self,
    ) -> None:
        original_author_id = 201
        original_message = _FakeOriginalMessage(
            author_id=original_author_id,
            content="Can you check my Yearn vault?",
        )
        trigger_channel = _FakePublicChannel(202, original_message)
        trigger_message = _FakeTriggerMessage(
            trigger_channel,
            reference_message_id=12345,
        )
        public_conversations[original_author_id] = PublicConversation(
            history=[{"role": "assistant", "content": "stale context"}],
            last_interaction_time=datetime.now(timezone.utc),
        )
        bot = TicketBot(intents=discord.Intents.none())

        try:
            with patch(
                'ysupport.bot.client._outer_support_boundary_result',
                side_effect=RuntimeError("classifier unavailable"),
            ):
                handled = await bot._handle_public_trigger_message(trigger_message, "y")

            self.assertTrue(handled)
            self.assertNotIn(original_author_id, public_conversations)
            self.assertEqual(len(original_message.replies), 1)
            self.assertIn("preparing that request", original_message.replies[0][0])
            self.assertIn("Please try again", original_message.replies[0][0])
            self.assertFalse(original_message.replies[0][1]["mention_author"])
            self.assertTrue(original_message.replies[0][1]["suppress_embeds"])
        finally:
            clear_public_conversation(original_author_id)


    async def test_public_trigger_runtime_error_does_not_create_handoff(self) -> None:
        original_author_id = 196
        original_message = _FakeOriginalMessage(
            author_id=original_author_id,
            content="Check my Yearn position",
        )
        trigger_channel = _FakePublicChannel(197, original_message)
        trigger_message = _FakeTriggerMessage(
            trigger_channel,
            reference_message_id=12345,
        )
        bot = TicketBot(intents=discord.Intents.none())
        bot.investigation_executor = _FakeInvestigationExecutor(
            exc=RuntimeError("boom")
        )

        with (
            patch(
                'ysupport.bot.client._outer_support_boundary_result',
                return_value={"tripwire_triggered": False},
            ),
            patch('ysupport.bot.client._notify_handoff') as mock_notify,
        ):
            handled = await bot._handle_public_trigger_message(trigger_message, "y")

        self.assertTrue(handled)
        mock_notify.assert_not_called()
        self.assertNotIn(original_author_id, public_conversations)
        self.assertIn("Please try again", original_message.replies[0][0])
        self.assertNotIn("I've notified", original_message.replies[0][0])

