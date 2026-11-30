import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, PropertyMock, patch

import discord

from tests.test_ticket_intake import _FakeDiscordChannel
from tests.ticket_flow_test_support import TicketFlowTestCase
from ysupport import config
from ysupport.bot import state
from ysupport.bot.client import TicketBot
from ysupport.bot.views import InitialInquiryView
from ysupport.execution.contracts import TicketAgentFlowOutcome


class _Channel(_FakeDiscordChannel):
    def __init__(self):
        super().__init__(99001)
        self.name = "ticket-99001"
        self.category_id = 99002
        self.category = SimpleNamespace(id=self.category_id)
        self.guild = SimpleNamespace(me=object())
        self.welcome_started = asyncio.Event()
        self.welcome_release = asyncio.Event()
        self.read_started = asyncio.Event()
        self.read_release = asyncio.Event()
        self.hold_history = False
        self.history_failed = False
        self.history_allowed = True

    async def send(self, content, **kwargs):
        if content.startswith("Welcome"):
            self.welcome_started.set()
            await self.welcome_release.wait()
        await super().send(content, **kwargs)

    async def history(self, **kwargs):
        if self.history_failed:
            raise OSError("history unavailable")
        if not self.history_allowed:
            return
        snapshot = [message async for message in super().history(**kwargs)]
        if self.hold_history:
            self.read_started.set()
            await self.read_release.wait()
        for message in snapshot:
            yield message

    def permissions_for(self, member):
        return SimpleNamespace(read_message_history=self.history_allowed)


class TicketCategoryIntakeTests(TicketFlowTestCase):
    async def asyncSetUp(self):
        self.channel = _Channel()
        self.owner = SimpleNamespace(id=98001, bot=False, name="owner")
        self.staff = SimpleNamespace(
            id=98002, bot=False, name="staff", guild_permissions=SimpleNamespace(administrator=True),
        )
        for patcher in (
            patch.object(config, "CATEGORY_CONTEXT_MAP", {self.channel.category.id: "yearn"}),
            patch.object(config, "COOLDOWN_SECONDS", 0),
            patch("ysupport.bot.client.discord.TextChannel", _Channel),
            patch("ysupport.bot.ticket_channel_lifecycle._detect_ticket_owner_user_id", return_value=self.owner.id),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.bot = TicketBot(intents=discord.Intents.none())
        self.bot.get_channel = lambda _: self.channel
        self.requests = []

        async def execute(request, hooks=None):
            self.requests.append(request)
            return SimpleNamespace(
                updated_job=request.investigation_job,
                flow_outcome=TicketAgentFlowOutcome(
                    raw_final_reply="A first answer.",
                    conversation_history=[],
                    completed_agent_key=None,
                    requires_human_handoff=False,
                ),
            )

        self.bot.investigation_executor = SimpleNamespace(execute_turn=execute)
        self.addAsyncCleanup(self.cleanup_ticket)

    async def cleanup_ticket(self):
        self.channel.welcome_release.set()
        self.channel.read_release.set()
        await self.bot.close()
        state.clear_ticket_channel_state(self.channel.id, delete_persisted=True)

    def message(self, message_id, content, *, author=None, attachments=(), edited_at=None):
        entry = SimpleNamespace(
            id=message_id, content=content, author=author or self.owner, reference=None,
            attachments=attachments, channel=self.channel, reply=AsyncMock(), edited_at=edited_at,
        )
        self.channel.history_messages.append(entry)
        return entry

    def screenshot(self):
        return SimpleNamespace(
            id=99004, url="https://cdn.discordapp.com/attachments/1/2/details.png",
            filename="details.png", content_type="image/png", size=2048,
        )

    async def ready(self):
        self.channel.welcome_release.set()
        await self.bot.on_guild_channel_create(self.channel)

    async def connect(self):
        with (
            patch.object(TicketBot, "user", new_callable=PropertyMock, return_value=self.staff),
            patch.object(self.bot.telegram_handoffs, "start", return_value=True),
            patch.object(self.bot, "_state_cleanup_loop", new=AsyncMock()),
        ):
            await self.bot.on_ready()

    async def restart(self):
        channel_id = self.channel.id
        record = state._TICKET_STATE_DIR / f"{channel_id}.json"
        saved = record.read_bytes()
        executor = self.bot.investigation_executor
        await self.bot.close()
        state.clear_ticket_channel_state(channel_id)
        record.write_bytes(saved)
        self.bot = TicketBot(intents=discord.Intents.none())
        self.bot.get_channel = lambda key: self.channel if key == channel_id else None
        self.bot.investigation_executor = executor
        return record

    async def restart_with_queued_request(self):
        async def pause_turn(*args, **kwargs):
            await asyncio.Event().wait()

        with patch.object(self.bot, "process_ticket_message", new=pause_turn):
            await self.click()
            return await self.restart()

    async def click(self, button="general_info_button"):
        view = InitialInquiryView()
        interaction = SimpleNamespace(
            client=self.bot, channel=self.channel, channel_id=self.channel.id,
            user=self.owner, message=SimpleNamespace(id=99003, components=[]),
            response=SimpleNamespace(defer=AsyncMock()),
            followup=SimpleNamespace(send=AsyncMock()),
            edit_original_response=AsyncMock(),
        )
        self.assertTrue(await view.interaction_check(interaction))
        # Use the same callback the Discord View dispatches.
        await getattr(view, button).callback(interaction)
        return interaction

    async def test_first_reply_uses_early_and_concurrent_details_once(self):
        opening = asyncio.create_task(self.bot.on_guild_channel_create(self.channel))
        await asyncio.wait_for(self.channel.welcome_started.wait(), 5)
        before_welcome = self.message(1001, "How does this vault work?", edited_at=datetime.now(timezone.utc))
        await self.bot.on_message(before_welcome)
        before_welcome.reply.assert_not_awaited()
        self.assertNotIn(self.channel.id, state.pending_tasks)
        self.channel.welcome_release.set()
        await opening

        early = self.message(1002, "I added a screenshot.")
        await self.bot.on_message(early)
        obsolete = self.message(1003, "Removed detail")
        await self.bot.on_message(obsolete)
        self.assertIn("what you’ve already shared", early.reply.await_args.args[0])
        obsolete.reply.assert_not_awaited()
        self.assertFalse(self.requests)

        self.channel.hold_history = True
        selection = asyncio.create_task(self.click())
        await asyncio.wait_for(self.channel.read_started.wait(), 5)
        await self.click("other_issue_button")
        await self.bot.on_message(early)  # This ID is also in the history snapshot.
        late = self.message(1004, "", attachments=[self.screenshot()])
        await self.bot.on_message(late)
        await self.bot.on_raw_message_edit(SimpleNamespace(
            channel_id=self.channel.id, message_id=1001, data={"content": "Older draft"},
            message=SimpleNamespace(content="Older draft", edited_at=before_welcome.edited_at - timedelta(seconds=1)),
        ))
        await self.bot.on_raw_message_edit(SimpleNamespace(
            channel_id=self.channel.id, message_id=1002, data={"content": "Here is the latest screenshot."},
            message=SimpleNamespace(content="Here is the latest screenshot.", edited_at=datetime.now(timezone.utc)),
        ))
        await self.bot.on_raw_message_delete(SimpleNamespace(channel_id=self.channel.id, message_id=1003))
        self.channel.read_release.set()
        await selection
        await state.pending_tasks[self.channel.id]
        await self.bot.on_message(early)  # A delayed delivery of an imported message.
        await self.click()

        self.assertEqual(len(self.requests), 1)
        request = self.requests[0]
        self.assertEqual(request.run_context.initial_button_intent, "docs_qa")
        self.assertEqual(
            request.aggregated_text, "How does this vault work?\nHere is the latest screenshot.\n(attachment only)",
        )
        self.assertEqual([item["source_message_id"] for item in request.attachments], [late.id])
        self.assertEqual(len(self.channel.sent_messages), 2)
        self.assertEqual(self.channel.sent_messages[-1], "A first answer.")

    async def test_category_first_prompts_then_processes_first_message(self):
        await self.ready()
        await self.click("other_issue_button")
        self.assertIn("please describe", self.channel.sent_messages[-1])
        self.assertFalse(self.requests)
        await self.bot.on_message(self.message(1011, "What is a Yearn vault?"))
        await state.pending_tasks[self.channel.id]
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(self.requests[0].run_context.initial_button_intent, "other_free_form")

    async def test_delayed_edit_after_category_preserves_newest_text(self):
        await self.ready()
        timestamp = datetime.now(timezone.utc)
        message = self.message(1012, "The latest version", edited_at=timestamp)
        await self.bot.on_message(message)
        await self.click()
        await self.bot.on_raw_message_edit(SimpleNamespace(
            channel_id=self.channel.id, message_id=message.id, data={"content": "An older version"},
            message=SimpleNamespace(content="An older version", edited_at=timestamp - timedelta(seconds=1)),
        ))
        await state.pending_tasks[self.channel.id]
        self.assertEqual(self.requests[0].aggregated_text, message.content)

    async def test_edit_retry_keeps_selected_category(self):
        await self.ready()
        channel_id = self.channel.id
        first = self.message(1013, "How do I withdraw?")
        await self.bot.on_message(first)
        classifier_started = asyncio.Event()
        classifier_release = asyncio.Event()
        calls = []

        async def classify(text, *, project_context, initial_button_intent):
            calls.append((text, initial_button_intent))
            if len(calls) == 1:
                classifier_started.set()
                await classifier_release.wait()
            return {"classification": "yearn_support", "tripwire_triggered": False}

        edited = "How do I withdraw from this vault?"
        with patch("ysupport.bot.client._outer_support_boundary_result", new=classify):
            await self.click("deposits_withdrawals_button")
            await asyncio.wait_for(classifier_started.wait(), 5)
            first_task = state.pending_tasks[channel_id]
            await self.bot.on_raw_message_edit(SimpleNamespace(
                channel_id=channel_id, message_id=first.id, data={"content": edited},
                message=SimpleNamespace(content=edited, edited_at=datetime.now(timezone.utc)),
            ))
            classifier_release.set()
            await first_task
            await state.pending_tasks[channel_id]

        intent = "data_deposits_withdrawals_start"
        self.assertEqual(calls, [(first.content, intent), (edited, intent)])
        self.assertEqual([request.aggregated_text for request in self.requests], [edited])

    async def test_screenshot_alone_starts_intake_on_category_click(self):
        await self.ready()
        image = self.message(1015, "", attachments=[self.screenshot()])
        await self.bot.on_message(image)
        self.assertFalse(self.requests)
        await self.click("other_issue_button")
        await state.pending_tasks[self.channel.id]
        self.assertEqual(len(self.requests), 1)
        self.assertEqual([row["source_message_id"] for row in self.requests[0].attachments], [image.id])
        self.assertEqual(self.channel.sent_messages[-1], "A first answer.")

    async def test_waiting_ticket_recovers_welcome_after_restart(self):
        channel_id = self.channel.id
        state.remember_ticket_owner_user_id(channel_id, self.owner.id)
        state.mark_ticket_awaiting_initial_button(channel_id)
        record = state._TICKET_STATE_DIR / f"{channel_id}.json"
        saved = record.read_bytes()
        state.clear_ticket_channel_state(channel_id)
        record.write_bytes(saved)

        self.channel.welcome_release.set()
        first = self.message(1017, "What is a Yearn vault?")
        await self.bot.on_message(first)
        first.reply.assert_not_awaited()
        self.assertTrue(self.channel.sent_messages[0].startswith("Welcome"))
        self.assertFalse(self.requests)
        await self.click()
        await state.pending_tasks[channel_id]
        self.assertEqual(self.requests[0].aggregated_text, first.content)

    async def test_first_queue_resumes_once_with_edit_versions_and_attachments(self):
        await self.ready()
        channel_id = self.channel.id
        edited_at = datetime.now(timezone.utc)
        first = self.message(1016, "What is a Yearn vault?", edited_at=edited_at)
        await self.bot.on_message(first)

        async def pause_turn(*args, **kwargs):
            await asyncio.Event().wait()

        with patch.object(self.bot, "process_ticket_message", new=pause_turn):
            await self.click()
            screenshot = self.message(1017, "", attachments=[self.screenshot()])
            await self.bot.on_message(screenshot)
            await self.restart()

        revised_text = "What is a Yearn V3 vault?"
        await self.bot.on_raw_message_edit(SimpleNamespace(
            channel_id=channel_id, message_id=first.id, data={"content": revised_text},
            message=SimpleNamespace(content=revised_text, edited_at=edited_at + timedelta(seconds=1)),
        ))
        self.channel.history_allowed = False
        await self.connect()
        await state.pending_tasks[channel_id]
        self.assertIn(revised_text, state.pending_messages[channel_id])
        self.assertFalse(self.requests)

        self.channel.history_allowed = True
        self.channel.history_failed = True
        await self.connect()
        await state.pending_tasks[channel_id]
        self.assertFalse(self.requests)
        self.assertIn(channel_id, state.channel_intent_after_button)

        self.channel.history_failed = False
        self.channel.hold_history = True
        offline = self.message(1018, "It was on Base.")
        deleted = self.message(1019, "Disregard this.")
        await self.connect()
        task = state.pending_tasks[channel_id]
        await asyncio.wait_for(self.channel.read_started.wait(), 5)
        await self.connect()
        self.assertIs(state.pending_tasks[channel_id], task)
        await self.bot.on_message(screenshot)  # This delivery was saved during the first queue.
        followup = self.message(1020, "I mean the USDC vault.")
        await self.bot.on_message(followup)
        await self.bot.on_message(offline)  # Present in both the history and the live queue.
        await self.bot.on_raw_message_edit(SimpleNamespace(
            channel_id=channel_id, message_id=first.id, data={"content": "An older version"},
            message=SimpleNamespace(content="An older version", edited_at=edited_at - timedelta(seconds=1)),
        ))
        corrected_chain = "It was on Katana."
        await self.bot.on_raw_message_edit(SimpleNamespace(
            channel_id=channel_id, message_id=offline.id, data={"content": corrected_chain},
            message=SimpleNamespace(content=corrected_chain, edited_at=edited_at + timedelta(seconds=2)),
        ))
        await self.bot.on_raw_message_delete(SimpleNamespace(channel_id=channel_id, message_id=deleted.id))
        self.channel.read_release.set()
        await task
        self.assertEqual(
            [request.aggregated_text for request in self.requests],
            [f"{revised_text}\n(attachment only)\n{corrected_chain}\n{followup.content}"],
        )
        self.assertEqual([row["source_message_id"] for row in self.requests[0].attachments], [screenshot.id])
        self.assertEqual(self.requests[0].run_context.initial_button_intent, "docs_qa")
        await self.connect()
        self.assertNotIn(channel_id, state.pending_tasks)
        self.assertEqual(self.channel.sent_messages[-1], "A first answer.")

    async def test_restart_checks_edits_and_deletions_made_while_offline(self):
        await self.ready()
        first = self.message(1020, "How do I withdraw on Base?")
        screenshot = self.message(1021, "", attachments=[self.screenshot()])
        await self.bot.on_message(first)
        await self.bot.on_message(screenshot)
        await self.restart_with_queued_request()
        first.content = "How do I withdraw on Katana?"
        first.edited_at = datetime.now(timezone.utc)
        self.channel.history_messages.remove(screenshot)
        correction = self.message(1022, "It's the USDC vault.")

        await self.connect()
        await state.pending_tasks[self.channel.id]
        await self.bot.on_message(correction)
        self.assertNotIn(self.channel.id, state.pending_tasks)
        self.assertEqual([request.aggregated_text for request in self.requests], [f"{first.content}\n{correction.content}"])
        self.assertFalse(self.requests[0].attachments)

    async def test_restart_honors_offline_staff_takeover_with_uncached_roles(self):
        await self.ready()
        channel_id = self.channel.id
        await self.bot.on_message(self.message(1020, "How do I withdraw?"))
        await self.restart_with_queued_request()

        class UncachedAuthor(SimpleNamespace):
            pass

        staff = UncachedAuthor(id=self.staff.id, bot=False)
        self.channel.guild.fetch_member = AsyncMock(return_value=self.staff)
        self.message(1021, "I’ll take a look.", author=staff)
        with patch("ysupport.bot.client.discord.User", UncachedAuthor):
            await self.connect()
            await state.pending_tasks[channel_id]

        self.channel.guild.fetch_member.assert_awaited_once_with(self.staff.id)
        self.assertIn(channel_id, state.stopped_channels)
        self.assertEqual(len(self.channel.sent_messages), 1)
        self.assertFalse(self.requests)

    async def test_unsuccessful_claim_keeps_first_queue_available(self):
        await self.ready()
        channel_id = self.channel.id
        first = self.message(1023, "What is a Yearn vault?")
        await self.bot.on_message(first)
        await self.click()
        with patch.object(state, "persist_ticket_state", return_value=False):
            await state.pending_tasks[channel_id]

        self.assertFalse(self.requests)
        self.assertEqual(state.pending_messages[channel_id], first.content)
        self.assertEqual(state.channel_intent_after_button[channel_id], "docs_qa")
        await self.restart()
        await self.connect()
        await state.pending_tasks[channel_id]
        self.assertEqual([request.aggregated_text for request in self.requests], [first.content])

    async def test_restart_skips_previously_claimed_input(self):
        await self.ready()
        channel_id = self.channel.id
        await self.bot.on_message(self.message(1024, "What is a Yearn vault?"))
        await self.click()
        preparation_started = asyncio.Event()

        async def pause_preparation(**kwargs):
            preparation_started.set()
            await asyncio.Event().wait()

        with patch.object(self.bot, "_build_ticket_turn_input", new=pause_preparation):
            await asyncio.wait_for(preparation_started.wait(), 5)
            record = await self.restart()

        await self.connect()
        self.assertNotIn(channel_id, state.pending_tasks)
        self.assertFalse(self.requests)
        self.assertIsNotNone(state._read_json(record)["pending_ticket_input"])

    async def test_restart_skips_stopped_handoff_and_missing_tickets(self):
        await self.ready()
        channel_id = self.channel.id
        await self.bot.on_message(self.message(1025, "What is a Yearn vault?"))

        record = await self.restart_with_queued_request()
        queued = state._read_json(record)

        for overrides, accessible in (
            ({"stopped": True, "stop_reason": "staff_takeover"}, True),
            ({"team_handoff_notice": {"telegram_chat_id": "1", "telegram_message_id": 2}}, True),
            ({}, False),
        ):
            with self.subTest(overrides=overrides, accessible=accessible):
                state.clear_ticket_channel_state(channel_id)
                state._write_json(record, {**queued, **overrides})
                self.bot.get_channel = lambda _: self.channel if accessible else None
                await self.connect()
                self.assertNotIn(channel_id, state.pending_tasks)
        self.bot.get_channel = lambda _: self.channel
        await self.connect()
        self.channel.category = None  # Moved after scheduling, before the first claim.
        await state.pending_tasks[channel_id]
        self.assertEqual(state.pending_messages[channel_id], "What is a Yearn vault?")
        self.assertFalse(self.requests)

    async def test_category_click_during_staff_summon_explains_retry(self):
        await self.ready()
        channel_id = self.channel.id
        message = self.message(1018, "I have a question.")
        await self.bot.on_message(message)
        started = asyncio.Event()
        release = asyncio.Event()

        async def summon(*args, **kwargs):
            started.set()
            await release.wait()

        with patch.object(self.bot, "_handle_ticket_staff_summon", new=summon):
            await self.bot.on_message(self.message(1019, "y: Check the question", author=self.staff))
            await asyncio.wait_for(started.wait(), 5)
            blocked = await self.click()
            release.set()
            await state.pending_tasks[channel_id]

        self.assertIn(channel_id, state.channels_awaiting_initial_button_press)
        blocked.followup.send.assert_awaited_once()
        self.assertIn("staff request", blocked.followup.send.await_args.args[0])
        self.assertTrue(blocked.followup.send.await_args.kwargs["ephemeral"])
        blocked.edit_original_response.assert_not_awaited()
        await self.click()
        await state.pending_tasks[channel_id]
        self.assertEqual([request.aggregated_text for request in self.requests], [message.content])

    async def test_missing_history_permission_keeps_category_available(self):
        await self.ready()
        channel_id = self.channel.id
        first = self.message(1028, "Please explain what happened.")
        await self.bot.on_message(first)

        self.channel.history_allowed = False
        missing = await self.click()
        self.assertIn(channel_id, state.channels_awaiting_initial_button_press)
        missing.followup.send.assert_awaited_once()
        missing.edit_original_response.assert_not_awaited()

        self.channel.history_allowed = True
        self.channel.hold_history = True
        selection = asyncio.create_task(self.click())
        await asyncio.wait_for(self.channel.read_started.wait(), 5)
        self.channel.history_allowed = False
        self.channel.read_release.set()
        revoked = await selection
        self.assertIn(channel_id, state.channels_awaiting_initial_button_press)
        revoked.followup.send.assert_awaited_once()
        revoked.edit_original_response.assert_not_awaited()
        self.assertFalse(self.requests)

        self.channel.history_allowed = True
        await self.click()
        await state.pending_tasks[channel_id]
        self.assertEqual([request.aggregated_text for request in self.requests], [first.content])

    async def test_history_failure_leaves_category_available_and_staff_can_take_over(self):
        await self.ready()
        await self.bot.on_message(self.message(1021, "I need help."))
        self.channel.history_failed = True
        failed = await self.click()
        failed.followup.send.assert_awaited_once()
        failed.edit_original_response.assert_not_awaited()
        self.assertIn(self.channel.id, state.channels_awaiting_initial_button_press)

        self.channel.history_failed = False
        with patch.object(state, "persist_ticket_state", return_value=False):
            unavailable = await self.click()
        unavailable.followup.send.assert_awaited_once()
        self.assertIn(self.channel.id, state.channels_awaiting_initial_button_press)
        self.assertNotIn(self.channel.id, state.pending_messages)
        self.assertNotIn(self.channel.id, state.initial_ticket_message_ids)

        self.channel.hold_history = True
        selection = asyncio.create_task(self.click())
        await asyncio.wait_for(self.channel.read_started.wait(), 5)
        await self.bot.on_message(self.message(1022, "I’ll take a look.", author=self.staff))
        self.channel.read_release.set()
        await selection
        self.assertIn(self.channel.id, state.stopped_channels)
        self.assertFalse(self.requests)
        self.assertEqual(len(self.channel.sent_messages), 1)
