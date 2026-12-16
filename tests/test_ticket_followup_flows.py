import tests as _test_environment  # noqa: F401

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch


import discord

from ysupport import config
from ysupport.bot import state
from ysupport.bot.state import (
    BotRunContext,
    TicketInvestigationJob,
    TeamHandoffNotice,
    clear_ticket_channel_state,
    conversation_threads,
    get_or_create_ticket_investigation_job,
    is_ticket_waiting_for_team,
    last_bot_reply_ts_by_channel,
    pending_messages,
    stopped_channels,
    team_handoff_notice_by_channel,
    ticket_owner_user_id_by_channel,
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
    _FakeDiscordChannel,
)


class TicketFlowTests(TicketFlowTestCase):
    async def test_failed_ticket_handoff_notification_does_not_park_or_claim_success(
        self,
    ) -> None:
        channel_id = 193
        fake_channel = _FakeDiscordChannel(channel_id)
        updated_job = TicketInvestigationJob(channel_id=channel_id)
        updated_job.mark_escalated_to_human()
        fake_executor = _FakeInvestigationExecutor(
            result=type(
                "_Result",
                (),
                {
                    "flow_outcome": TicketAgentFlowOutcome(
                        raw_final_reply=(
                            "This needs manual review. "
                            f"{config.HUMAN_HANDOFF_TAG_PLACEHOLDER}"
                        ),
                        conversation_history=[],
                        completed_agent_key=None,
                        requires_human_handoff=True,
                    ),
                    "updated_job": updated_job,
                },
            )()
        )
        bot = TicketBot(intents=discord.Intents.none())
        bot.get_channel = lambda _channel_id: fake_channel
        bot.investigation_executor = fake_executor
        run_context = BotRunContext(
            channel_id=channel_id,
            project_context="yearn",
            initial_button_intent="investigate_issue",
            conversation_owner_id=777,
        )
        pending_messages[channel_id] = "manual review needed"

        async def fake_send_long_message(channel, message, **kwargs):
            await channel.send(message, **kwargs)

        try:
            with (
                patch('ysupport.bot.client.send_long_message', new=fake_send_long_message),
                patch('ysupport.bot.discord_support_runtime.send_handoff_notice', return_value=None),
                patch('ysupport.bot.client.discord.TextChannel', _FakeDiscordChannel),
                patch.object(bot.telegram_handoffs, "_wake_delivery_worker"),
            ):
                await bot.process_ticket_message(channel_id, run_context, skip_debounce=True)
                self.assertIn("I’ll ask", fake_channel.sent_messages[0])
                await bot.telegram_handoffs._resume_pending_telegram_handoff_replies()

            self.assertFalse(is_ticket_waiting_for_team(channel_id))
            self.assertEqual(
                get_or_create_ticket_investigation_job(channel_id).mode,
                "waiting_for_user",
            )
            self.assertNotIn(channel_id, team_handoff_notice_by_channel)
            self.assertIn(
                "couldn’t confirm the team notification",
                fake_channel.sent_messages[-1],
            )
            self.assertNotIn("I've notified", fake_channel.sent_messages[0])
        finally:
            clear_ticket_channel_state(channel_id, delete_persisted=True)

    async def test_uncertain_initial_send_recovers_without_resending_telegram(self) -> None:
        channel_id = 195
        channel = _FakeDiscordChannel(channel_id)
        bot = TicketBot(intents=discord.Intents.none())
        bot.get_channel = lambda _id: channel
        message = SimpleNamespace(content="One result. I’ll ask the support team to follow up in this ticket.")

        async def edit(*, content):
            message.content = content

        async def fetch_message(message_id):
            self.assertEqual(message_id, 888)
            return message

        message.edit = edit
        channel.fetch_message = fetch_message
        state.get_or_create_ticket_investigation_job(channel_id).mark_escalated_to_human()
        state.remember_team_handoff_notice(channel_id, TeamHandoffNotice(
            telegram_chat_id="123", telegram_message_id=0, reason="Review", status="opening_uncertain",
            opening=state.OpeningTeamHandoff("Original question", "One result.", [], 888),
        ))
        with patch.object(state, "persist_ticket_state", return_value=True):
            state.clear_ticket_channel_state(channel_id)
        try:
            self.assertEqual(state.hydrate_persisted_ticket_work(), (1, []))
            with patch('ysupport.bot.telegram_handoff_controller._send_ticket_handoff_notice') as telegram_send:
                await bot.telegram_handoffs._resume_pending_telegram_handoff_replies()
            telegram_send.assert_not_awaited()
            self.assertIn("One result. I couldn’t confirm", message.content)
            self.assertNotIn(channel_id, team_handoff_notice_by_channel)
            self.assertFalse(is_ticket_waiting_for_team(channel_id))
        finally:
            await bot.close()
            clear_ticket_channel_state(channel_id, delete_persisted=True)

    async def test_waiting_for_team_ticket_saves_requester_followup_for_delivery(
        self,
    ) -> None:
        channel_id = 94
        fake_channel = _FakeDiscordChannel(channel_id)
        fake_channel.category = SimpleNamespace(id=1)
        fake_channel.guild = SimpleNamespace(id=2)
        owner = SimpleNamespace(id=777, bot=False, name="owner")
        message = SimpleNamespace(
            id=654,
            author=owner,
            content="here are more details",
            channel=fake_channel,
            reference=None,
            created_at=datetime.now(timezone.utc),
            attachments=[
                SimpleNamespace(
                    id=321,
                    filename="details.png",
                    url="https://cdn.example/details.png",
                    content_type="image/png",
                    size=123,
                )
            ],
        )

        bot = TicketBot(intents=discord.Intents.none())
        conversation_threads[channel_id] = [
            {"role": "assistant", "content": "Team notified."}
        ]
        ticket_owner_user_id_by_channel[channel_id] = 777
        job = get_or_create_ticket_investigation_job(channel_id)
        job.mark_escalated_to_human()
        team_handoff_notice_by_channel[channel_id] = TeamHandoffNotice(
            telegram_chat_id="123",
            telegram_message_id=456,
            reason="manual follow-up needed",
        )
        last_bot_reply_ts_by_channel.pop(channel_id, None)

        try:
            with patch('ysupport.bot.client.discord.TextChannel', _FakeDiscordChannel):
                with patch.object(config, "CATEGORY_CONTEXT_MAP", {1: "yearn"}):
                    await bot.on_message(message)
            self.assertTrue(is_ticket_waiting_for_team(channel_id))
            self.assertEqual(
                conversation_threads[channel_id][-1]["content"],
                "here are more details",
            )
            self.assertEqual(fake_channel.sent_messages, [])
            self.assertEqual(team_handoff_notice_by_channel[channel_id].requester_update_ids, [message.id])
            self.assertEqual(
                team_handoff_notice_by_channel[channel_id].followup_attachments,
                [
                    {
                        "filename": "details.png",
                        "url": "https://cdn.example/details.png",
                        "content_type": "image/png",
                        "size": 123,
                        "is_image": True,
                        "attachment_id": 321,
                        "source_message_id": 654,
                    }
                ],
            )
        finally:
            clear_ticket_channel_state(channel_id, delete_persisted=True)

    async def test_failed_reply_delivery_does_not_commit_unseen_turn(self) -> None:
        channel_id = 497
        channel = _FakeDiscordChannel(channel_id)
        previous_history = [
            {"role": "assistant", "content": "Previously delivered answer."}
        ]
        conversation_threads[channel_id] = previous_history
        live_job = get_or_create_ticket_investigation_job(channel_id)
        live_job.mark_waiting_for_user()
        updated_job = TicketInvestigationJob(channel_id=channel_id)
        updated_job.begin_collecting()
        bot = TicketBot(intents=discord.Intents.none())
        bot.get_channel = lambda _channel_id: channel
        bot.investigation_executor = _FakeInvestigationExecutor(
            result=SimpleNamespace(
                flow_outcome=TicketAgentFlowOutcome(
                    raw_final_reply="Unseen answer.",
                    conversation_history=previous_history
                    + [
                        {"role": "user", "content": "new question"},
                        {"role": "assistant", "content": "Unseen answer."},
                    ],
                    completed_agent_key=None,
                    requires_human_handoff=False,
                ),
                updated_job=updated_job,
            )
        )
        run_context = BotRunContext(
            channel_id=channel_id,
            project_context="yearn",
        )
        pending_messages[channel_id] = "new question"

        try:
            with (
                patch.object(config, "COOLDOWN_SECONDS", 0),
                patch('ysupport.bot.client.discord.TextChannel', _FakeDiscordChannel),
                patch(
                    'ysupport.bot.client.send_long_message',
                    side_effect=RuntimeError("Discord send failed"),
                ),
                patch('ysupport.bot.client.reset_ticket_codex_session') as reset_session,
            ):
                await bot.process_ticket_message(
                    channel_id,
                    run_context,
                )

            self.assertEqual(conversation_threads[channel_id], previous_history)
            self.assertEqual(live_job.mode, "waiting_for_user")
            self.assertIn(channel_id, stopped_channels)
            reset_session.assert_called_once_with(channel_id)
            self.assertEqual(
                channel.sent_messages,
                [
                    "I couldn't deliver my complete response. Please continue "
                    "with the support team here."
                ],
            )
        finally:
            clear_ticket_channel_state(channel_id, delete_persisted=True)

    async def test_discord_delivery_failure_does_not_open_a_handoff(
        self,
    ) -> None:
        channel_id = 499
        channel = _FakeDiscordChannel(channel_id)
        updated_job = TicketInvestigationJob(channel_id=channel_id)
        bot = TicketBot(intents=discord.Intents.none())
        bot.get_channel = lambda _channel_id: channel
        bot.investigation_executor = _FakeInvestigationExecutor(
            result=SimpleNamespace(
                flow_outcome=TicketAgentFlowOutcome(
                    raw_final_reply="The team needs to review this.",
                    conversation_history=[
                        {"role": "user", "content": "manual review needed"},
                        {
                            "role": "assistant",
                            "content": "The team needs to review this.",
                        },
                    ],
                    completed_agent_key=None,
                    requires_human_handoff=True,
                    handoff_reason="manual action required",
                ),
                updated_job=updated_job,
            )
        )
        run_context = BotRunContext(
            channel_id=channel_id,
            project_context="yearn",
        )
        pending_messages[channel_id] = "manual review needed"

        try:
            with (
                patch.object(config, "COOLDOWN_SECONDS", 0),
                patch('ysupport.bot.client.discord.TextChannel', _FakeDiscordChannel),
                patch(
                    'ysupport.bot.client.send_long_message',
                    side_effect=RuntimeError("Discord send failed"),
                ),
                patch(
                    'ysupport.bot.discord_support_runtime.send_handoff_notice',
                    return_value=TelegramSentMessage(
                        chat_id="123",
                        message_id=456,
                        message_text="notice",
                    ),
                ) as telegram_send,
                patch('ysupport.bot.client.reset_ticket_codex_session') as reset_session,
            ):
                await bot.process_ticket_message(
                    channel_id,
                    run_context,
                )

            self.assertFalse(is_ticket_waiting_for_team(channel_id))
            self.assertNotIn(channel_id, team_handoff_notice_by_channel)
            telegram_send.assert_not_awaited()
            reset_session.assert_called_once_with(channel_id)
            self.assertEqual(
                channel.sent_messages,
                ["I couldn't deliver my complete response. Please continue with the support team here."],
            )
        finally:
            clear_ticket_channel_state(channel_id, delete_persisted=True)
