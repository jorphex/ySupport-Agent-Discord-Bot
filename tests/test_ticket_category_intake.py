import asyncio
from datetime import datetime, timedelta, timezone
from types import MethodType, SimpleNamespace
from unittest.mock import AsyncMock, PropertyMock, patch

import discord

from tests.test_ticket_intake import _FakeDiscordChannel
from tests.ticket_flow_test_support import TicketFlowTestCase
from ysupport import config
from ysupport.bot import state
from ysupport.bot.bot_behavior import BUSINESS_INQUIRY_REDIRECT_MESSAGE
from ysupport.bot.client import TicketBot
from ysupport.bot.views import InitialInquiryView
from ysupport.execution.contracts import PRIVATE_TICKET_CONTEXT_LIMIT, TicketAgentFlowOutcome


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
        self.history_access_revoked = False

    async def send(self, content, **kwargs):
        if content.startswith("Welcome"):
            self.welcome_started.set()
            await self.welcome_release.wait()
            self.history_messages.append(SimpleNamespace(id=99003, author=SimpleNamespace(bot=True, id=98003), content=content))
        await super().send(content, **kwargs)

    async def history(self, **kwargs):
        if self.history_failed:
            raise OSError("history unavailable")
        if not self.history_allowed or self.history_access_revoked:
            return
        snapshot = [message async for message in super().history(**kwargs)]
        if self.hold_history:
            self.read_started.set()
            await self.read_release.wait()
        for message in snapshot:
            yield message

    def permissions_for(self, member):
        return SimpleNamespace(read_message_history=self.history_allowed)

    def channel_metadata(self, channel_id):
        last_message_id = max((message.id for message in self.history_messages), default=None)
        return {"id": str(channel_id), "last_message_id": str(last_message_id) if last_message_id is not None else None}

    async def fetch_message(self, message_id):
        if self.history_access_revoked:
            raise discord.Forbidden(SimpleNamespace(status=403, reason="Forbidden"), "Missing Permissions")
        for message in self.history_messages:
            if message.id == message_id:
                return message
        raise discord.NotFound(
            SimpleNamespace(status=404, reason="Not Found"), {"code": 10008, "message": "Unknown Message"},
        )

    def use_paginated_history(self, *, empty_second_page=False, empty_continuations=False):
        messages = {}
        page_sizes = []

        async def logs_from(channel_id, limit, *, before=None, after=None):
            if (
                self.history_access_revoked
                or (empty_second_page and len(page_sizes) == 1)
                or (empty_continuations and (before or after))
            ):
                page_sizes.append(0)
                return []
            messages.clear()
            messages.update((message.id, message) for message in self.history_messages)
            eligible = [
                message_id for message_id in messages
                if (before is None or message_id < before) and (after is None or message_id > after)
            ]
            page = sorted(eligible, reverse=after is None)[:limit]
            page_sizes.append(len(page))
            return [{"id": str(message_id)} for message_id in sorted(page, reverse=True)]

        self._get_channel = AsyncMock(return_value=self)
        self._state = SimpleNamespace(
            http=SimpleNamespace(logs_from=logs_from),
            create_message=lambda *, channel, data: messages[int(data["id"])],
        )
        self.history = MethodType(discord.abc.Messageable.history, self)
        return page_sizes

    def delete_after_first_history_page(self, *message_ids):
        pages = self.use_paginated_history()
        logs_from = self._state.http.logs_from

        async def delete_then_read(channel_id, limit, *, before=None, after=None):
            if len(pages) == 1:
                self.history_messages[:] = [message for message in self.history_messages if message.id not in message_ids]
            return await logs_from(channel_id, limit, before=before, after=after)

        self._state.http.logs_from = delete_then_read
        return pages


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
            patch("discord.http.HTTPClient.get_channel", new_callable=AsyncMock, side_effect=self.channel.channel_metadata),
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
        older = self.message(1019, "Older owner detail outside the saved queue.")
        self.channel.history_messages.remove(older)
        self.channel.history_messages.insert(0, older)
        correction = self.message(1022, "It's the USDC vault.")

        await self.connect()
        await state.pending_tasks[self.channel.id]
        await self.bot.on_message(correction)
        self.assertNotIn(self.channel.id, state.pending_tasks)
        self.assertEqual([request.aggregated_text for request in self.requests], [f"{first.content}\n{correction.content}"])
        self.assertFalse(self.requests[0].attachments)

    async def test_restart_preserves_queue_until_discord_history_access_returns(self):
        await self.ready()
        channel_id = self.channel.id
        first = self.message(1020, "How do I withdraw?")
        await self.bot.on_message(first)
        record = await self.restart_with_queued_request()
        saved = state._read_json(record)["pending_ticket_input"]

        self.channel.history_access_revoked = True
        await self.connect()
        await state.pending_tasks[channel_id]
        self.assertEqual(state._read_json(record)["pending_ticket_input"], saved)
        self.assertFalse(self.requests)

        self.channel.history_access_revoked = False
        await self.connect()
        await state.pending_tasks[channel_id]
        self.assertEqual([request.aggregated_text for request in self.requests], [first.content])

    async def test_restart_honors_staff_takeover_on_fresh_scan_after_access_returns(self):
        await self.ready()
        channel_id = self.channel.id
        await self.bot.on_message(self.message(100000, "How do I withdraw?"))
        await self.restart_with_queued_request()
        log_bot = SimpleNamespace(id=98004, bot=True)
        for offset in range(98):
            self.message(100001 + offset, "Ticket log message", author=log_bot)
        self.message(200001, "I’ll take it from here.", author=self.staff)
        # Access has already returned by the time the empty REST response arrives.
        pages = self.channel.use_paginated_history(empty_second_page=True)

        await self.connect()
        await state.pending_tasks[channel_id]
        self.assertEqual(pages, [100, 0, 100, 3])
        self.assertEqual(state.stop_reasons_by_channel[channel_id], "manual_stop")
        self.assertFalse(self.requests)

    async def _recover_after_empty_rescan(self, *, staff_takeover=False, history_unavailable=False):
        await self.ready()
        original = self.message(100000, "How do I withdraw on Base?")
        await self.bot.on_message(original)
        record = await self.restart_with_queued_request()
        self.channel.history_messages.remove(original)
        log_bot = SimpleNamespace(id=98004, bot=True)
        for offset in range(99):
            self.message(100001 + offset, "Ticket log message", author=log_bot)
        correction = self.message(200001, "How do I withdraw on Katana?")
        if staff_takeover:
            self.message(200002, "I’ll take it from here.", author=self.staff)
        pages = self.channel.use_paginated_history()
        logs_from = self.channel._state.http.logs_from

        async def change_history_access(*args, **kwargs):
            if pages == [100] or (pages and history_unavailable):
                self.channel.history_access_revoked = True
            response = await logs_from(*args, **kwargs)
            if history_unavailable or pages == [100, 0, 0]:
                self.channel.history_access_revoked = False
            if staff_takeover and pages == [100, 0, 0]:
                await self.bot.on_message(self.message(200003, "Here is the vault address."))
            return response

        with patch.object(self.channel._state.http, "logs_from", new=change_history_access):
            await self.connect()
            await state.pending_tasks[self.channel.id]
        return correction, pages, record

    async def test_empty_rescan_recovers_offline_correction_after_saved_input_was_deleted(self):
        correction, pages, _ = await self._recover_after_empty_rescan()

        self.assertEqual([request.aggregated_text for request in self.requests], [correction.content])
        self.assertEqual(pages, [100, 0, 0, 100, 3])

    async def test_empty_rescan_honors_offline_staff_takeover_with_live_followup(self):
        _, pages, _ = await self._recover_after_empty_rescan(staff_takeover=True)

        self.assertFalse(self.requests)
        self.assertEqual(state.stop_reasons_by_channel[self.channel.id], "manual_stop")
        self.assertEqual(pages, [100, 0, 0, 100, 5])

    async def test_empty_scans_preserve_recovery_when_channel_still_reports_messages(self):
        _, pages, record = await self._recover_after_empty_rescan(history_unavailable=True)

        self.assertIsNotNone(state._read_json(record)["pending_ticket_input"])
        self.assertFalse(self.requests)
        self.assertEqual(pages, [100, 0, 0, 0, 0])

    async def test_live_input_after_empty_verification_triggers_another_scan(self):
        await self.ready()
        await self.bot.on_message(self.message(1020, "Original question."))
        await self.restart_with_queued_request()
        self.channel.history_messages.clear()
        pages = self.channel.use_paginated_history()
        logs_from = self.channel._state.http.logs_from
        correction = "Here is my corrected question."

        async def deliver_after_history_response(*args, **kwargs):
            response = await logs_from(*args, **kwargs)
            if pages == [0, 0]:
                await self.bot.on_message(self.message(1021, correction))
            return response

        with patch.object(self.channel._state.http, "logs_from", new=deliver_after_history_response):
            await self.connect()
            await state.pending_tasks[self.channel.id]

        self.assertEqual([request.aggregated_text for request in self.requests], [correction])
        self.assertEqual(pages, [0, 0, 1])

    async def _recover_live_input_arriving_after_final_empty_read(self, *, history_unavailable=False):
        await self.ready()
        original = self.message(1020, "Original question.")
        await self.bot.on_message(original)
        record = await self.restart_with_queued_request()
        self.channel.history_messages.clear()
        pages = self.channel.use_paginated_history()
        logs_from = self.channel._state.http.logs_from
        correction = "Here is my corrected question."

        async def deliver_after_history_response(*args, **kwargs):
            self.channel.history_access_revoked = history_unavailable and len(pages) >= 3
            response = await logs_from(*args, **kwargs)
            self.channel.history_access_revoked = False
            if len(pages) == 3:
                await self.bot.on_message(self.message(1021, correction))
            if history_unavailable and len(pages) == 6:
                await self.bot.on_message(self.channel.history_messages[-1])
            return response

        metadata = {"id": str(self.channel.id), "last_message_id": str(original.id)}
        with (
            patch.object(self.channel._state.http, "logs_from", new=deliver_after_history_response),
            patch.object(self.bot.http, "get_channel", new=AsyncMock(return_value=metadata)),
        ):
            await self.connect()
            await asyncio.wait_for(state.pending_tasks[self.channel.id], 5)
        return correction, pages, record

    async def test_owner_input_after_final_empty_scan_retries_recovery(self):
        correction, pages, _ = await self._recover_live_input_arriving_after_final_empty_read()

        self.assertEqual([request.aggregated_text for request in self.requests], [correction])
        self.assertEqual(pages, [0, 0, 0, 1])

    async def test_duplicate_owner_delivery_during_recovery_retry_does_not_repeat_it(self):
        correction, pages, record = await self._recover_live_input_arriving_after_final_empty_read(
            history_unavailable=True,
        )

        self.assertFalse(self.requests)
        self.assertNotIn(self.channel.id, state.pending_tasks)
        self.assertIn(correction, state._read_json(record)["pending_ticket_input"]["text"])
        self.assertEqual(pages, [0, 0, 0, 0, 0, 0])

    async def test_restart_accepts_empty_history_when_saved_messages_are_deleted(self):
        await self.ready()
        channel_id = self.channel.id
        await self.bot.on_message(self.message(1020, "This question is obsolete."))
        record = await self.restart_with_queued_request()
        self.channel.history_messages.clear()

        await self.connect()
        await state.pending_tasks[channel_id]

        self.assertIsNone(state._read_json(record)["pending_ticket_input"])
        self.assertFalse(self.requests)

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

    async def test_restart_honors_staff_takeover_before_legacy_queue_cutoff(self):
        await self.ready()
        channel_id = self.channel.id
        self.message(1019, "I’ll take it from here.", author=self.staff)
        for offset in range(PRIVATE_TICKET_CONTEXT_LIMIT):
            self.message(1020 + offset, f"Additional detail {offset + 1}")
        read_history = self.channel.history

        def read_only_recent_history(**kwargs):
            return read_history(**{**kwargs, "limit": PRIVATE_TICKET_CONTEXT_LIMIT})

        with patch.object(self.channel, "history", new=read_only_recent_history):
            await self.restart_with_queued_request()

        await self.connect()
        await state.pending_tasks[channel_id]
        self.assertIn(channel_id, state.stopped_channels)
        self.assertFalse(self.requests)
        self.assertEqual(len(self.channel.sent_messages), 1)

    async def test_category_click_honors_staff_takeover_before_opt_in(self):
        await self.ready()
        await self.bot.on_message(self.message(1020, "How do I withdraw?"))
        await self.restart()

        class UncachedAuthor(SimpleNamespace):
            pass

        self.channel.guild.fetch_member = AsyncMock(return_value=self.staff)
        self.message(1021, "I’ll take a look.", author=UncachedAuthor(id=self.staff.id, bot=False))
        for offset in range(PRIVATE_TICKET_CONTEXT_LIMIT):
            self.message(1022 + offset, f"Additional detail {offset + 1}")
        with patch("ysupport.bot.client.discord.User", UncachedAuthor):
            await self.connect()
            interaction = await self.click()

        self.assertIn(self.channel.id, state.stopped_channels)
        self.channel.guild.fetch_member.assert_awaited_once_with(self.staff.id)
        self.assertNotIn(self.channel.id, state.pending_tasks)
        self.assertFalse(self.requests)
        self.assertEqual(len(self.channel.sent_messages), 1)
        interaction.edit_original_response.assert_awaited_once()

    async def test_category_click_keeps_the_owner_context_bounded(self):
        await self.ready()
        self.message(1019, "Older detail outside the context window.")
        recent = [
            self.message(1020 + offset, f"Additional detail {offset + 1}")
            for offset in range(PRIVATE_TICKET_CONTEXT_LIMIT)
        ]
        await self.click()
        await state.pending_tasks[self.channel.id]
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(self.requests[0].aggregated_text, "\n".join(message.content for message in recent))

    async def test_failed_business_redirect_can_be_retried(self):
        await self.ready()
        channel_id = self.channel.id
        send = self.channel.send
        started = asyncio.Event()
        release = asyncio.Event()
        nonces = []

        async def send_redirect(content, **kwargs):
            if content == BUSINESS_INQUIRY_REDIRECT_MESSAGE:
                nonces.append(kwargs.get("nonce"))
                if len(nonces) == 1:
                    started.set()
                    await release.wait()
                    raise OSError("fixture: send failed")
                self.channel.category = None  # The ticket moved while Discord accepted the redirect.
            return await send(content, **kwargs)

        bot_user = SimpleNamespace(id=98003, bot=True)
        with (
            patch.object(self.channel, "send", new=send_redirect),
            patch.object(TicketBot, "user", new_callable=PropertyMock, return_value=bot_user),
        ):
            first = asyncio.create_task(self.click("bd_partner_button"))
            try:
                await asyncio.wait_for(started.wait(), 5)
                competing = await self.click()
            finally:
                release.set()
            failed = await first
            competing.edit_original_response.assert_not_awaited()
            failed.followup.send.assert_awaited_once()
            self.assertTrue(failed.followup.send.await_args.kwargs["ephemeral"])
            failed.edit_original_response.assert_not_awaited()
            self.assertIn(channel_id, state.channels_awaiting_initial_button_press)
            self.assertNotIn(channel_id, state.stopped_channels)
            self.assertFalse(self.requests)

            retried = await self.click("bd_partner_button")
            retried.edit_original_response.assert_awaited_once()
            self.assertEqual(state.stop_reasons_by_channel[channel_id], "boundary_stop")
            self.assertEqual(self.channel.sent_messages.count(BUSINESS_INQUIRY_REDIRECT_MESSAGE), 1)
            self.assertIsNotNone(nonces[0])
            self.assertEqual(nonces, [nonces[0], nonces[0]])
            await self.restart()
            state.hydrate_ticket_state(channel_id)
            self.assertEqual(state.stop_reasons_by_channel[channel_id], "boundary_stop")

    async def test_business_redirect_recovers_after_failed_stop_write(self):
        await self.ready()
        channel_id = self.channel.id
        send = self.channel.send
        write = state._write_json
        bot_user = SimpleNamespace(id=98003, bot=True)

        async def send_redirect(content, **kwargs):
            await send(content, **kwargs)
            if content == BUSINESS_INQUIRY_REDIRECT_MESSAGE:
                self.message(1020, content, author=bot_user)

        def fail_stop_write(path, payload):
            if payload["stop_reason"] == "boundary_stop":
                return False
            return write(path, payload)

        with (
            patch.object(self.channel, "send", new=send_redirect),
            patch.object(TicketBot, "user", new_callable=PropertyMock, return_value=bot_user),
        ):
            with patch.object(state, "_write_json", return_value=False):
                could_not_start = await self.click("bd_partner_button")
            could_not_start.followup.send.assert_awaited_once()
            could_not_start.edit_original_response.assert_not_awaited()
            self.assertNotIn(BUSINESS_INQUIRY_REDIRECT_MESSAGE, self.channel.sent_messages)

            with patch.object(state, "_write_json", side_effect=fail_stop_write):
                could_not_stop = await self.click("bd_partner_button")
            self.assertEqual(self.channel.sent_messages.count(BUSINESS_INQUIRY_REDIRECT_MESSAGE), 1)
            could_not_stop.followup.send.assert_awaited_once()
            could_not_stop.edit_original_response.assert_not_awaited()
            self.assertNotIn(channel_id, state.stopped_channels)

            await self.restart()
            self.channel.history_allowed = False
            unavailable = await self.click("bd_partner_button")
            unavailable.followup.send.assert_awaited_once()
            unavailable.edit_original_response.assert_not_awaited()
            self.assertEqual(self.channel.sent_messages.count(BUSINESS_INQUIRY_REDIRECT_MESSAGE), 1)

            self.channel.history_allowed = True
            self.channel.history_access_revoked = True
            unavailable = await self.click("bd_partner_button")
            unavailable.followup.send.assert_awaited_once()
            unavailable.edit_original_response.assert_not_awaited()
            self.assertIn(channel_id, state.pending_business_redirects)
            self.assertEqual(self.channel.sent_messages.count(BUSINESS_INQUIRY_REDIRECT_MESSAGE), 1)

            self.channel.history_access_revoked = False
            updated = BUSINESS_INQUIRY_REDIRECT_MESSAGE + " Updated instructions."
            with patch("ysupport.bot.client.BUSINESS_INQUIRY_REDIRECT_MESSAGE", updated):
                retried = await self.click("bd_partner_button")
            retried.edit_original_response.assert_awaited_once()
            self.assertEqual(self.channel.sent_messages.count(BUSINESS_INQUIRY_REDIRECT_MESSAGE), 1)
            self.assertNotIn(updated, self.channel.sent_messages)
            self.assertFalse(self.requests)
            await self.restart()
            state.hydrate_ticket_state(channel_id)
            self.assertEqual(state.stop_reasons_by_channel[channel_id], "boundary_stop")

    async def test_redirect_retry_requires_a_complete_scan_to_find_existing_delivery(self):
        await self.ready()
        channel_id = self.channel.id
        redirect = state.PendingBusinessRedirect(BUSINESS_INQUIRY_REDIRECT_MESSAGE)
        state.save_business_redirect(channel_id, redirect)
        bot_user = SimpleNamespace(id=98003, bot=True)
        self.message(100000, redirect.text, author=bot_user)
        log_bot = SimpleNamespace(id=98004, bot=True)
        for offset in range(100):
            self.message(200000 + offset, "Ticket log message", author=log_bot)
        await self.restart()

        with patch.object(TicketBot, "user", new_callable=PropertyMock, return_value=bot_user):
            incomplete_pages = self.channel.use_paginated_history(empty_continuations=True)
            paused = await self.click("bd_partner_button")
            self.assertEqual(incomplete_pages, [100, 0, 100, 0])
            self.assertNotIn(redirect.text, self.channel.sent_messages)
            self.assertEqual(state.pending_business_redirects[channel_id], redirect)
            paused.followup.send.assert_awaited_once()
            paused.edit_original_response.assert_not_awaited()

            pages = self.channel.use_paginated_history(empty_second_page=True)
            recovered = await self.click("bd_partner_button")

        self.assertEqual(pages, [100, 0, 100, 4])
        self.assertNotIn(redirect.text, self.channel.sent_messages)
        self.assertEqual(state.stop_reasons_by_channel[channel_id], "boundary_stop")
        recovered.edit_original_response.assert_awaited_once()

    async def test_full_history_page_with_no_more_messages_allows_category_selection(self):
        await self.ready()
        log_bot = SimpleNamespace(id=98004, bot=True)
        for offset in range(99):
            self.message(100000 + offset, "Ticket log message", author=log_bot)
        pages = self.channel.use_paginated_history()

        selection = await self.click("bd_partner_button")

        self.assertEqual(pages, [100, 2])
        self.assertEqual(self.channel.sent_messages.count(BUSINESS_INQUIRY_REDIRECT_MESSAGE), 1)
        selection.edit_original_response.assert_awaited_once()

    async def test_category_selection_rescans_history_after_both_overlap_messages_are_deleted(self):
        await self.ready()
        log_bot = SimpleNamespace(id=98004, bot=True)
        for message_id in (98000, 98001):
            self.message(message_id, "Opening ticket log message", author=log_bot)
        for offset in range(97):
            self.message(100000 + offset, "Ticket log message", author=log_bot)
        pages = self.channel.delete_after_first_history_page(98000, 98001)

        selection = await self.click("bd_partner_button")

        selection.edit_original_response.assert_awaited_once()
        self.assertEqual(pages, [100, 0, 98])
        self.assertEqual(self.channel.sent_messages.count(BUSINESS_INQUIRY_REDIRECT_MESSAGE), 1)

    async def test_restart_continues_when_an_unrelated_page_boundary_message_is_deleted(self):
        await self.ready()
        channel_id = self.channel.id
        question = self.message(100000, "How do I withdraw?")
        await self.bot.on_message(question)
        await self.restart_with_queued_request()
        log_bot = SimpleNamespace(id=98004, bot=True)
        for offset in range(98):
            self.message(100001 + offset, "Ticket log message", author=log_bot)
        pages = self.channel.delete_after_first_history_page(self.channel.history_messages[-1].id)

        await self.connect()
        await state.pending_tasks[channel_id]

        self.assertEqual(pages, [100, 1])
        self.assertEqual([request.aggregated_text for request in self.requests], [question.content])

    async def test_restart_rescans_history_after_both_overlap_messages_are_deleted(self):
        await self.ready()
        channel_id = self.channel.id
        question = self.message(100000, "How do I withdraw?")
        await self.bot.on_message(question)
        await self.restart_with_queued_request()
        log_bot = SimpleNamespace(id=98004, bot=True)
        for offset in range(96):
            self.message(100001 + offset, "Ticket log message", author=log_bot)
        deleted_detail = self.message(100100, "This extra detail is obsolete.")
        deleted_log = self.message(100101, "Ticket log message", author=log_bot)
        pages = self.channel.delete_after_first_history_page(deleted_detail.id, deleted_log.id)

        await self.connect()
        await state.pending_tasks[channel_id]

        self.assertEqual([request.aggregated_text for request in self.requests], [question.content])
        self.assertEqual(pages, [100, 0, 98])

    async def test_restart_recovers_a_redirect_recorded_without_its_text(self):
        await self.ready()
        channel_id = self.channel.id
        path = state._TICKET_STATE_DIR / f"{channel_id}.json"
        payload = state._read_json(path)
        payload["business_redirect_pending"] = True
        self.assertTrue(state._write_json(path, payload))
        bot_user = SimpleNamespace(id=98003, bot=True)
        original = (
            "Thank you for your interest!\n\n"
            "Yearn Finance ($YFI) is permissionlessly listable on exchanges. Yearn does not pay listing fees, "
            "nor does it provide liquidity for exchange listings. No proposal is necessary for listing.\n\n"
            "For partnership, marketing, or other business development proposals, go to <#99004>, "
            "share your proposal in **5 sentences** describing how it benefits both parties.\n\n"
            "No follow up inquiries or responses necessary."
        )
        self.message(1020, original, author=bot_user)
        await self.restart()

        with (
            patch.object(TicketBot, "user", new_callable=PropertyMock, return_value=bot_user),
            patch("ysupport.bot.client.BUSINESS_INQUIRY_REDIRECT_MESSAGE", "Updated redirect."),
        ):
            recovered = await self.click()

        recovered.edit_original_response.assert_awaited_once()
        self.assertEqual(len(self.channel.sent_messages), 1)
        self.assertEqual(state.stop_reasons_by_channel[channel_id], "boundary_stop")
        self.assertFalse(self.requests)

    async def test_rejected_business_redirect_releases_other_categories(self):
        error = discord.Forbidden(SimpleNamespace(status=403, reason="Forbidden"), "fixture send rejected")
        await self._assert_rejected_redirect_releases_other_categories(error)

    async def test_switch_after_rejected_redirect_keeps_concurrent_message(self):
        await self.ready()
        question = self.message(1020, "How do I withdraw?")
        error = discord.Forbidden(SimpleNamespace(status=403, reason="Forbidden"), "fixture send rejected")
        with patch.object(self.channel, "send", side_effect=error):
            await self.click("bd_partner_button")
        await self.restart()

        self.channel.hold_history = True
        bot_user = SimpleNamespace(id=98003, bot=True)
        with patch.object(TicketBot, "user", new_callable=PropertyMock, return_value=bot_user):
            selection = asyncio.create_task(self.click())
            try:
                await asyncio.wait_for(self.channel.read_started.wait(), 5)
                detail = self.message(1021, "The transaction is pending.", attachments=[self.screenshot()])
                await self.bot.on_message(detail)
            finally:
                self.channel.read_release.set()
                switched = await selection

        switched.edit_original_response.assert_awaited_once()
        await state.pending_tasks[self.channel.id]
        self.assertEqual([request.aggregated_text for request in self.requests], [f"{question.content}\n{detail.content}"])
        self.assertEqual([attachment["source_message_id"] for attachment in self.requests[0].attachments], [detail.id])

    async def test_failed_category_switch_keeps_redirect_journal_for_restart(self):
        await self.ready()
        channel_id = self.channel.id
        bot_user = SimpleNamespace(id=98003, bot=True)
        error = discord.Forbidden(SimpleNamespace(status=403, reason="Forbidden"), "fixture retry rejected")
        write = state._write_json

        def fail_category_write(path, payload):
            if payload["channel_intent_after_button"] == "docs_qa":
                return False
            return write(path, payload)

        with (
            patch.object(TicketBot, "user", new_callable=PropertyMock, return_value=bot_user),
            patch.object(self.channel, "send", side_effect=error) as send,
        ):
            await self.click("bd_partner_button")
            attempted = state.pending_business_redirects[channel_id]

            with patch.object(state, "_write_json", side_effect=fail_category_write):
                failed_selection = await self.click()
            failed_selection.followup.send.assert_awaited_once()
            failed_selection.edit_original_response.assert_not_awaited()
            self.assertEqual(state.pending_business_redirects.get(channel_id), attempted)

            record = await self.restart()
            self.assertEqual(state._read_json(record).get("business_redirect_text"), attempted.text)
            # The first POST succeeded before the SDK retry failed. Its message is now visible.
            self.message(1020, attempted.text, author=bot_user)
            recovered = await self.click("bd_partner_button")

        recovered.edit_original_response.assert_awaited_once()
        send.assert_awaited_once()
        self.assertEqual(state._read_json(record)["stop_reason"], "boundary_stop")

    async def test_http_429_business_redirect_releases_other_categories(self):
        error = discord.HTTPException(SimpleNamespace(status=429, reason="Too Many Requests"), "fixture rate limit")
        await self._assert_rejected_redirect_releases_other_categories(error)

    async def test_typed_rate_limited_business_redirect_releases_other_categories(self):
        await self._assert_rejected_redirect_releases_other_categories(discord.RateLimited(60))

    async def _assert_rejected_redirect_releases_other_categories(self, error: Exception):
        await self.ready()
        question = self.message(1020, "How do I withdraw?")
        with patch.object(self.channel, "send", side_effect=error):
            failed = await self.click("bd_partner_button")
        failed.followup.send.assert_awaited_once()
        failed.edit_original_response.assert_not_awaited()
        record = await self.restart()

        bot_user = SimpleNamespace(id=98003, bot=True)
        with patch.object(TicketBot, "user", new_callable=PropertyMock, return_value=bot_user):
            switched = await self.click()
            if task := state.pending_tasks.get(self.channel.id):
                await task

        switched.edit_original_response.assert_awaited_once()
        self.assertEqual([request.aggregated_text for request in self.requests], [question.content])
        self.assertEqual(self.requests[0].run_context.initial_button_intent, "docs_qa")
        self.assertNotIn(BUSINESS_INQUIRY_REDIRECT_MESSAGE, self.channel.sent_messages)
        self.assertNotIn(self.channel.id, state.pending_business_redirects)
        self.assertNotIn("business_redirect_pending", state._read_json(record))

    async def test_first_business_redirect_yields_to_offline_staff(self):
        await self.ready()
        await self.restart()
        self.message(1020, "I’ll take it from here.", author=self.staff)
        await self.connect()

        selection = await self.click("bd_partner_button")

        selection.edit_original_response.assert_awaited_once()
        self.assertEqual(state.stop_reasons_by_channel[self.channel.id], "manual_stop")
        self.assertNotIn(BUSINESS_INQUIRY_REDIRECT_MESSAGE, self.channel.sent_messages)

    async def test_pending_business_redirect_yields_to_offline_staff(self):
        await self.ready()
        with patch.object(self.channel, "send", side_effect=OSError("fixture: uncertain send")):
            await self.click("bd_partner_button")
        await self.restart()
        self.message(1020, "I’ll take it from here.", author=self.staff)
        await self.connect()

        bot_user = SimpleNamespace(id=98003, bot=True)
        with patch.object(TicketBot, "user", new_callable=PropertyMock, return_value=bot_user):
            selection = await self.click("bd_partner_button")

        selection.edit_original_response.assert_awaited_once()
        self.assertEqual(state.stop_reasons_by_channel[self.channel.id], "manual_stop")
        self.assertNotIn(BUSINESS_INQUIRY_REDIRECT_MESSAGE, self.channel.sent_messages)

    async def test_rejected_business_redirect_retries_with_current_destination(self):
        await self.ready()
        original = "Please use the marketing channel <#99004>."
        updated = "Please use the marketing channel <#99005>."
        error = discord.Forbidden(SimpleNamespace(status=403, reason="Forbidden"), "fixture send rejected")
        with (
            patch("ysupport.bot.client.BUSINESS_INQUIRY_REDIRECT_MESSAGE", original),
            patch.object(self.channel, "send", side_effect=error),
        ):
            await self.click("bd_partner_button")
        await self.restart()

        bot_user = SimpleNamespace(id=98003, bot=True)
        with (
            patch("ysupport.bot.client.BUSINESS_INQUIRY_REDIRECT_MESSAGE", updated),
            patch.object(TicketBot, "user", new_callable=PropertyMock, return_value=bot_user),
        ):
            retried = await self.click("bd_partner_button")

        retried.edit_original_response.assert_awaited_once()
        self.assertEqual(state.stop_reasons_by_channel[self.channel.id], "boundary_stop")
        self.assertEqual(self.channel.sent_messages[-1], updated)
        self.assertNotIn(original, self.channel.sent_messages)

    async def test_redirect_rejection_preserves_an_earlier_delivery(self):
        await self.ready()
        self.message(1020, "How do I withdraw?")
        bot_user = SimpleNamespace(id=98003, bot=True)
        send = self.channel.send

        async def send_with_later_rejection(content, **kwargs):
            # A Discord client retry can fail after an earlier request posted the message.
            await send(content, **kwargs)
            self.message(1021, content, author=bot_user)
            raise discord.Forbidden(SimpleNamespace(status=403, reason="Forbidden"), "fixture retry rejected")

        with patch.object(self.channel, "send", new=send_with_later_rejection):
            failed = await self.click("bd_partner_button")
        failed.edit_original_response.assert_not_awaited()
        await self.restart()

        with patch.object(TicketBot, "user", new_callable=PropertyMock, return_value=bot_user):
            recovered = await self.click()
            if task := state.pending_tasks.get(self.channel.id):
                await task

        self.assertFalse(self.requests)
        recovered.edit_original_response.assert_awaited_once()
        self.assertEqual(state.stop_reasons_by_channel[self.channel.id], "boundary_stop")
        self.assertEqual(self.channel.sent_messages.count(BUSINESS_INQUIRY_REDIRECT_MESSAGE), 1)

    async def test_nonce_reuse_recovers_earlier_redirect_after_failed_stop_write(self):
        await self.ready()
        channel_id = self.channel.id
        bot_user = SimpleNamespace(id=98003, bot=True)
        original = "Please use the marketing channel <#99004>."
        updated = "Please use the marketing channel <#99005>."
        attempts = []
        posts = []
        write = state._write_json

        async def send_with_nonce(content, **kwargs):
            self.assertEqual(kwargs["nonce"], f"bd:{channel_id}")
            attempts.append(content)
            if len(attempts) == 1:
                # The SDK retry fails after Discord accepted the original POST.
                posts.append(content)
                raise discord.Forbidden(SimpleNamespace(status=403, reason="Forbidden"), "fixture retry rejected")
            if len(attempts) == 2:
                # Discord returns the original message when the nonce is reused.
                return self.message(1020, original, author=bot_user)
            posts.append(content)  # The nonce window has expired after restart.
            return self.message(1021, content, author=bot_user)

        def fail_stop_write(path, payload):
            return False if payload["stop_reason"] == "boundary_stop" else write(path, payload)

        with (
            patch.object(TicketBot, "user", new_callable=PropertyMock, return_value=bot_user),
            patch.object(self.channel, "send", new=send_with_nonce),
        ):
            with patch("ysupport.bot.client.BUSINESS_INQUIRY_REDIRECT_MESSAGE", original):
                rejected = await self.click("bd_partner_button")
            rejected.edit_original_response.assert_not_awaited()

            with patch("ysupport.bot.client.BUSINESS_INQUIRY_REDIRECT_MESSAGE", updated):
                with patch.object(state, "_write_json", side_effect=fail_stop_write):
                    interrupted = await self.click("bd_partner_button")
                interrupted.edit_original_response.assert_not_awaited()
                record = await self.restart()
                recovered = await self.click("bd_partner_button")

        recovered.edit_original_response.assert_awaited_once()
        self.assertEqual(posts, [original])
        self.assertEqual(attempts, [original, updated])
        self.assertEqual(state._read_json(record)["stop_reason"], "boundary_stop")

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
