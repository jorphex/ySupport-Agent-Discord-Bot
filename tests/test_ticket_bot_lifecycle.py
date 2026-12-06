import tests as _test_environment  # noqa: F401

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch, PropertyMock


import discord

from ysupport import config
from ysupport.bot import state
from ysupport.bot.state import (
    channels_awaiting_initial_button_press,
    TeamHandoffNotice,
    clear_ticket_channel_state,
    pending_tasks,
    stopped_channels,
    team_handoff_notice_by_channel,
    ticket_owner_user_id_by_channel,
)
from ysupport.integrations.handoff import (
    build_dismissed_handoff_notice,
    build_handoff_notice,
)
from ysupport.bot.views import InitialInquiryView, StopBotView
from ysupport.bot.discord_support_runtime import (
    _notify_handoff,
    _refresh_discord_attachment_urls,
)
from ysupport.bot.client import (
    TicketBot,
    _build_discord_intents,
    _run_ticket_bot_with_fatal_startup_backoff,
)
from ysupport.bot.ticket_channel_lifecycle import (
    initialize_ticket_channel,
)

from tests.ticket_flow_test_support import TicketFlowTestCase


class TicketFlowTests(TicketFlowTestCase):
    async def test_ticket_channel_initialization_records_owner_and_sends_intake(
        self,
    ) -> None:
        channel_id = 91001

        class _TextChannel:
            def __init__(self) -> None:
                self.id = channel_id
                self.name = "ticket-91001"
                self.category = SimpleNamespace(id=92001)
                self.sent = []

            async def send(self, content, **kwargs):
                self.sent.append((content, kwargs))

        channel = _TextChannel()

        async def pending_turn() -> None:
            await asyncio.Event().wait()

        old_task = asyncio.create_task(pending_turn())
        pending_tasks[channel_id] = old_task
        try:
            with (
                patch('ysupport.bot.ticket_channel_lifecycle.discord.TextChannel', _TextChannel),
                patch.object(config, "CATEGORY_CONTEXT_MAP", {92001: "yearn"}),
                patch(
                    'ysupport.bot.ticket_channel_lifecycle.asyncio.sleep',
                    new=AsyncMock(),
                ) as sleep,
                patch(
                    'ysupport.bot.ticket_channel_lifecycle._detect_ticket_owner_user_id',
                    new=AsyncMock(return_value=93001),
                ) as detect_owner,
            ):
                await initialize_ticket_channel(channel)

            self.assertTrue(old_task.cancelled)
            self.assertNotIn(channel_id, pending_tasks)
            self.assertEqual(ticket_owner_user_id_by_channel[channel_id], 93001)
            self.assertIn(channel_id, channels_awaiting_initial_button_press)
            sleep.assert_awaited_once_with(1.5)
            detect_owner.assert_awaited_once_with(channel)
            self.assertEqual(len(channel.sent), 1)
            welcome, send_kwargs = channel.sent[0]
            self.assertIn("Welcome to Yearn Support", welcome)
            self.assertIsInstance(send_kwargs["view"], InitialInquiryView)
            self.assertTrue(send_kwargs["suppress_embeds"])
        finally:
            clear_ticket_channel_state(channel_id, delete_persisted=True)

    async def test_on_ready_starts_services_and_close_cancels_cleanup(self) -> None:
        bot = TicketBot(intents=discord.Intents.none())
        cleanup_started = asyncio.Event()
        ticket_task_started = asyncio.Event()

        async def cleanup_loop() -> None:
            cleanup_started.set()
            await asyncio.Event().wait()

        async def ticket_turn() -> None:
            ticket_task_started.set()
            await asyncio.Event().wait()

        ticket_task = asyncio.create_task(ticket_turn())
        pending_tasks[95002] = ticket_task

        with (
            patch.object(
                type(bot),
                "user",
                new_callable=PropertyMock,
                return_value=SimpleNamespace(id=95001),
            ),
            patch(
                'ysupport.bot.client.hydrate_persisted_ticket_work',
                return_value=(2, []),
            ) as hydrate,
            patch.object(bot.telegram_handoffs, "start", return_value=True) as start,
            patch.object(
                bot.telegram_handoffs,
                "close",
                new=AsyncMock(),
            ) as controller_close,
            patch.object(bot, "_state_cleanup_loop", new=cleanup_loop),
            patch.object(discord.Client, "close", new=AsyncMock()) as client_close,
        ):
            await bot.on_ready()
            cleanup_task = bot._state_cleanup_task
            self.assertIsNotNone(cleanup_task)
            await cleanup_started.wait()
            await ticket_task_started.wait()
            await bot.close()

        hydrate.assert_called_once_with()
        start.assert_called_once_with()
        controller_close.assert_awaited_once_with()
        client_close.assert_awaited_once_with()
        self.assertIsNone(bot._state_cleanup_task)
        assert cleanup_task is not None
        with self.assertRaises(asyncio.CancelledError):
            await cleanup_task
        self.assertTrue(ticket_task.cancelled())
        self.assertNotIn(95002, pending_tasks)

    async def test_parked_attachment_urls_refresh_from_source_message(self) -> None:
        current_attachment = SimpleNamespace(
            id=456,
            filename="evidence.png",
            url="https://cdn.discordapp.com/attachments/1/2/refreshed.png",
            content_type="image/png",
            size=321,
        )
        source_message = SimpleNamespace(attachments=[current_attachment])

        class _RefreshChannel:
            id = 123

            async def fetch_message(self, message_id: int):
                self.fetched_message_id = message_id
                return source_message

        channel = _RefreshChannel()
        attachments = await _refresh_discord_attachment_urls(
            channel,
            [
                {
                    "attachment_id": 456,
                    "source_message_id": 789,
                    "filename": "evidence.png",
                    "url": "https://cdn.discordapp.com/attachments/1/2/expired.png",
                    "content_type": "image/png",
                    "size": 123,
                    "is_image": True,
                }
            ],
        )

        self.assertEqual(channel.fetched_message_id, 789)
        self.assertEqual(
            attachments[0]["url"],
            "https://cdn.discordapp.com/attachments/1/2/refreshed.png",
        )
        self.assertEqual(attachments[0]["attachment_id"], 456)
        self.assertEqual(attachments[0]["source_message_id"], 789)

    async def test_persistent_ticket_views_separate_intake_and_stop_authority(
        self,
    ) -> None:
        channel_id = 194

        class _FakeInteractionResponse:
            def __init__(self) -> None:
                self.messages: list[tuple[str, bool]] = []

            def is_done(self) -> bool:
                return False

            async def send_message(self, message: str, *, ephemeral: bool) -> None:
                self.messages.append((message, ephemeral))

        def interaction(
            user_id: int,
            *,
            contributor: bool = False,
            administrator: bool = False,
        ):
            return SimpleNamespace(
                channel_id=channel_id,
                user=SimpleNamespace(
                    id=user_id,
                    roles=(
                        [SimpleNamespace(id=config.TICKET_CONTRIBUTOR_ROLE_ID)]
                        if contributor
                        else []
                    ),
                    guild_permissions=SimpleNamespace(
                        administrator=administrator,
                    ),
                ),
                response=_FakeInteractionResponse(),
            )

        ticket_owner_user_id_by_channel[channel_id] = 777
        try:
            owner_interaction = interaction(777)
            contributor_interaction = interaction(888, contributor=True)
            administrator_interaction = interaction(999, administrator=True)
            other_interaction = interaction(111)

            self.assertTrue(
                await InitialInquiryView().interaction_check(owner_interaction)
            )
            self.assertFalse(
                await InitialInquiryView().interaction_check(contributor_interaction)
            )
            self.assertTrue(await StopBotView().interaction_check(owner_interaction))
            self.assertTrue(
                await StopBotView().interaction_check(contributor_interaction)
            )
            self.assertTrue(
                await StopBotView().interaction_check(administrator_interaction)
            )
            self.assertFalse(await StopBotView().interaction_check(other_interaction))
            self.assertEqual(
                other_interaction.response.messages,
                [
                    (
                        "Only the ticket owner or support team can stop the bot.",
                        True,
                    )
                ],
            )
        finally:
            ticket_owner_user_id_by_channel.pop(channel_id, None)

    async def test_persistent_ticket_views_explain_unknown_owner_recovery(self) -> None:
        channel_id = 195

        class _FakeInteractionResponse:
            def __init__(self) -> None:
                self.messages: list[tuple[str, bool]] = []

            def is_done(self) -> bool:
                return False

            async def send_message(self, message: str, *, ephemeral: bool) -> None:
                self.messages.append((message, ephemeral))

        fake_interaction = SimpleNamespace(
            channel_id=channel_id,
            user=SimpleNamespace(id=777),
            response=_FakeInteractionResponse(),
        )
        ticket_owner_user_id_by_channel.pop(channel_id, None)

        self.assertFalse(await InitialInquiryView().interaction_check(fake_interaction))
        self.assertIn("Send one message", fake_interaction.response.messages[0][0])
        self.assertTrue(fake_interaction.response.messages[0][1])

        administrator_interaction = SimpleNamespace(
            channel_id=channel_id,
            user=SimpleNamespace(
                id=888,
                roles=[],
                guild_permissions=SimpleNamespace(administrator=True),
            ),
            response=_FakeInteractionResponse(),
        )
        self.assertTrue(
            await StopBotView().interaction_check(administrator_interaction)
        )

    async def test_stop_button_does_not_claim_durable_success_when_save_fails(
        self,
    ) -> None:
        channel_id = 196

        class _FakeResponse:
            def __init__(self) -> None:
                self.deferred = False

            def is_done(self) -> bool:
                return False

            async def defer(self) -> None:
                self.deferred = True

        class _FakeFollowup:
            def __init__(self) -> None:
                self.messages: list[tuple[str, bool]] = []

            async def send(
                self,
                message: str,
                *,
                ephemeral: bool,
                suppress_embeds: bool,
            ) -> None:
                self.messages.append((message, ephemeral))

        async def active_ticket_turn() -> None:
            await asyncio.Event().wait()

        active_task = asyncio.create_task(active_ticket_turn())
        pending_tasks[channel_id] = active_task
        response = _FakeResponse()
        followup = _FakeFollowup()
        interaction = SimpleNamespace(
            channel=SimpleNamespace(id=channel_id),
            user=SimpleNamespace(id=777, name="owner"),
            response=response,
            followup=followup,
            message=None,
        )

        try:
            with (
                patch('ysupport.bot.views.stop_ticket_channel', return_value=False),
                patch('ysupport.bot.views.logging.error') as log_error,
            ):
                await StopBotView().children[0].callback(interaction)

            self.assertTrue(response.deferred)
            self.assertEqual(
                followup.messages,
                [
                    (
                        "The bot stopped, but I couldn't save that setting for a "
                        "restart. Please try Stop Bot again.",
                        True,
                    )
                ],
            )
            self.assertNotIn(channel_id, pending_tasks)
            log_error.assert_called_once()
            with self.assertRaises(asyncio.CancelledError):
                await active_task
        finally:
            pending_tasks.pop(channel_id, None)
            if not active_task.done():
                active_task.cancel()

    def test_run_ticket_bot_with_fatal_startup_backoff_retries_after_login_failure(
        self,
    ) -> None:
        attempts = {"count": 0}

        def fake_run_once():
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise discord.errors.LoginFailure("bad token")
            return None

        with (
            patch('ysupport.bot.client._reload_runtime_env_and_config') as mock_reload,
            patch(
                'ysupport.bot.client._run_ticket_bot_once',
                side_effect=fake_run_once,
            ) as mock_run_once,
            patch('ysupport.bot.client.time.sleep') as mock_sleep,
        ):
            with patch.object(config, "DISCORD_FATAL_STARTUP_BACKOFF_SECONDS", 123.0):
                _run_ticket_bot_with_fatal_startup_backoff()

        self.assertEqual(mock_reload.call_count, 2)
        self.assertEqual(mock_run_once.call_count, 2)
        mock_sleep.assert_called_once_with(123.0)
