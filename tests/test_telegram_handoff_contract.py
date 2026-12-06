import tests as _test_environment  # noqa: F401

from types import SimpleNamespace
from unittest.mock import patch


import discord

from ysupport import config
from ysupport.integrations import handoff
from ysupport.bot.discord_support_runtime import InternalInstructionTurnResult
from ysupport.bot.state import (
    TeamHandoffNotice,
    channel_intent_after_button,
    clear_team_handoff_notice,
    clear_ticket_investigation_job,
    conversation_threads,
    get_or_create_ticket_investigation_job,
    last_bot_reply_ts_by_channel,
    team_handoff_notice_by_channel,
    ticket_investigation_jobs,
    ticket_owner_user_id_by_channel,
)
from ysupport.integrations.handoff import (
    DISMISS_HANDOFF_CALLBACK_DATA,
    build_closed_handoff_notice,
    build_handoff_notice,
    build_pending_delivery_handoff_notice,
)
from ysupport.bot.client import (
    TicketBot,
)
from tests.ticket_flow_test_support import TicketFlowTestCase
from tests.test_ticket_intake import (
    _FakeTicketWithHistory,
)


class TicketFlowTests(TicketFlowTestCase):
    async def test_handoff_send_and_poll_payloads_enable_ticket_dismissal_only(
        self,
    ) -> None:
        api_calls: list[tuple[str, dict[str, object]]] = []

        async def fake_telegram_api_call(method: str, payload: dict[str, object]):
            api_calls.append((method, payload))
            if method == "sendMessage":
                return {
                    "ok": True,
                    "result": {
                        "message_id": len(api_calls),
                        "chat": {"id": 123},
                    },
                }
            return {"ok": True, "result": []}

        with (
            patch.dict("os.environ", {"YSUPPORT_ALLOW_TEST_TELEGRAM": "1"}),
            patch.object(config, "TELEGRAM_BOT_TOKEN", "test-token"),
            patch.object(config, "TELEGRAM_YSUPPORT_CHAT", "123"),
            patch('ysupport.integrations.handoff._telegram_api_call', new=fake_telegram_api_call),
        ):
            await handoff.send_handoff_notice(
                "ticket handoff",
                dismiss_enabled=True,
            )
            await handoff.send_handoff_notice(
                "public alert",
                dismiss_enabled=False,
            )
            await handoff.fetch_telegram_updates(offset=42)
            await handoff.edit_handoff_notice(
                chat_id="123",
                message_id=7,
                message_text="closed",
            )
            await handoff.answer_telegram_callback_query(
                callback_query_id="callback-1",
                message_text="dismissed",
            )
            await handoff.delete_telegram_message(
                chat_id="123",
                message_id=7,
            )

        ticket_payload = api_calls[0][1]
        self.assertEqual(
            ticket_payload["reply_markup"],
            {
                "inline_keyboard": [
                    [
                        {
                            "text": "Dismiss and handle in Discord",
                            "callback_data": DISMISS_HANDOFF_CALLBACK_DATA,
                        }
                    ]
                ]
            },
        )
        self.assertNotIn("reply_markup", api_calls[1][1])
        self.assertEqual(api_calls[2][0], "getUpdates")
        self.assertEqual(
            api_calls[2][1]["allowed_updates"],
            ["message", "callback_query"],
        )
        self.assertEqual(api_calls[2][1]["offset"], 42)
        self.assertEqual(api_calls[3][0], "editMessageText")
        self.assertEqual(
            api_calls[3][1]["reply_markup"],
            {"inline_keyboard": []},
        )
        self.assertEqual(
            api_calls[4],
            (
                "answerCallbackQuery",
                {
                    "callback_query_id": "callback-1",
                    "text": "dismissed",
                },
            ),
        )
        self.assertEqual(
            api_calls[5],
            (
                "deleteMessage",
                {
                    "chat_id": "123",
                    "message_id": 7,
                },
            ),
        )
