"""Exercise cancellation and notice ordering through real local HTTP requests.

Production controllers, urllib and worker threads run normally. Only Telegram's
destination is redirected to a controlled local server; no live messages are sent.
Run: python -B -m tests.telegram_http_e2e --artifact .cache/verification/telegram-http-e2e.json
"""

import argparse
import asyncio
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
from urllib import request
from unittest.mock import patch

from openai import AsyncOpenAI

from tests.optimization_e2e import eventually
from ysupport import config
from ysupport.integrations import handoff
from ysupport.bot import state
from tests.test_ticket_intake import (
    _FakeDiscordChannel,
    _FakeOriginalMessage,
    _FakePublicChannel,
    _FakeTriggerMessage,
)
from tests.ticket_flow_test_support import FakeInvestigationExecutor
from ysupport.bot.ticket_channel_lifecycle import clear_deleted_ticket_channel
from ysupport.bot.views import stop_ticket_for_manual_support
from ysupport.bot.client import TicketBot
from ysupport.execution.codex_support_contract import SupportTurnRequest
from ysupport.execution.codex_support_sessions import CodexSupportSessionManager
from ysupport.execution.contracts import TELEGRAM_HANDOFF_TURN_SOURCE, TicketAgentFlowOutcome
from ysupport.execution.transport import TicketExecutionTransportRequest


class TelegramHttpFixture:
    def __init__(self, *, held_method="editMessageText", held_text=None, fail=False,
                 summary_error=False, summary_output=None):
        self.held_method, self.held_text = held_method, held_text
        self.entered, self.release, self.finished = (threading.Event() for _ in range(3))
        self.requests, self.applied = [], []
        self.fail_methods = set()
        self.enforce_idempotence = False
        self.deleted_messages = set()
        self.updates = []
        fixture = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):
                method = self.path.rsplit("/", 1)[-1]
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fixture.requests.append((method, payload))
                request_index = len(fixture.requests)
                held = method == fixture.held_method and (
                    fixture.held_text is None or payload.get("text") == fixture.held_text)
                if held:
                    fixture.entered.set()
                    released = fixture.release.wait(8)
                else:
                    released = True
                already_applied = fixture.enforce_idempotence and (method, payload) in fixture.applied
                deleted = (payload.get('chat_id'), payload.get('message_id')) in fixture.deleted_messages
                if fixture.enforce_idempotence and method in {'editMessageText', 'deleteMessage'} and (already_applied or deleted):
                    result = {'ok': False, 'error_code': 400, 'description': 'Bad Request: ' + (
                        ('message to edit not found' if deleted else 'message is not modified')
                        if method == 'editMessageText' else 'message to delete not found')}
                    response = json.dumps(result).encode()
                    self.send_response(400)
                    self.send_header('Content-Length', str(len(response)))
                    self.end_headers()
                    self.wfile.write(response)
                    return
                failed = not released or (held and fail) or method in fixture.fail_methods or (method == "responses" and summary_error)
                if not failed:
                    fixture.applied.append((method, payload))
                    if method == 'deleteMessage':
                        fixture.deleted_messages.add((payload.get('chat_id'), payload.get('message_id')))
                if method == "responses":
                    result = {"id": "resp_fixture", "object": "response", "created_at": 0,
                        "model": "fixture", "status": "completed", "output": [
                            {"id": "msg_fixture", "type": "message", "role": "assistant",
                             "status": "completed", "content": [{"type": "output_text",
                                 "text": summary_output or "invalid fixture JSON", "annotations": []}]}]}
                else:
                    result = {"ok": not failed, "result": [u for u in fixture.updates
                        if u.get('update_id', 0) >= (payload.get('offset') or 0)] if method == "getUpdates" else (
                        {"message_id": 9000 + request_index, "chat": {"id": 123}}
                        if method == "sendMessage" else True)}
                response = json.dumps(result).encode()
                self.send_response(503 if failed else 200)
                self.send_header("Content-Length", str(len(response)))
                self.end_headers()
                try:
                    self.wfile.write(response)
                finally:
                    if held:
                        fixture.finished.set()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.serving = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.original_urlopen = request.urlopen

    def __enter__(self):
        self.serving.start()
        self.patches = ExitStack()
        self.patches.enter_context(patch.object(config, "TELEGRAM_BOT_TOKEN", "fixture"))
        self.patches.enter_context(patch.object(config, "TELEGRAM_YSUPPORT_CHAT", "123"))
        self.patches.enter_context(patch.object(config, "TICKET_EXECUTION_MAX_CONCURRENT_TURNS", 1))
        self.patches.enter_context(patch.dict(os.environ, {"YSUPPORT_ALLOW_TEST_TELEGRAM": "1"}))
        self.patches.enter_context(patch('ysupport.integrations.handoff.request.urlopen', new=self.urlopen))
        self.patches.enter_context(patch('ysupport.bot.ticket_channel_lifecycle.discord.TextChannel', _FakeDiscordChannel))
        return self

    def urlopen(self, req, *, timeout):
        method = req.full_url.rsplit("/", 1)[-1]
        local = request.Request(f"http://127.0.0.1:{self.server.server_port}/{method}",
            data=req.data, headers=dict(req.headers), method="POST")
        return self.original_urlopen(local, timeout=timeout)

    def __exit__(self, *_args):
        self.release.set()
        self.server.shutdown()
        self.server.server_close()
        self.serving.join(timeout=2)
        self.patches.close()


async def verify_terminal_notice(*, status, fail, stop=False):
    channel = _FakeDiscordChannel(7601)
    notice = state.TeamHandoffNotice(telegram_chat_id="123", telegram_message_id=channel.id,
        reason="HTTP fixture", message_text="Ticket needs a team reply", status=status,
        pending_reply_text="The issue is fixed.")
    if status == "dismissed_pending_edit":
        held_text = archived_text = handoff.build_dismissed_handoff_notice(notice.message_text)
    else:
        held_text = (handoff.build_pending_delivery_handoff_notice(notice.message_text)
            if status == "pending_delivery" else handoff.build_closed_handoff_notice(notice.message_text))
        archived_text = handoff.build_archived_handoff_notice(notice.message_text)
    terminal_method = "deleteMessage" if stop else "editMessageText"

    def is_terminal(method, payload):
        return (method == terminal_method and payload.get("message_id") == channel.id
            and (stop or payload.get("text") == archived_text))
    tasks = []
    bot = TicketBot(intents=__import__("discord").Intents.none())
    bot.get_channel = lambda _channel_id: None
    with TelegramHttpFixture(held_text=held_text, fail=fail) as http:
        try:
            state.remember_team_handoff_notice(channel.id, notice)
            bot.telegram_handoffs._wake_delivery_worker()
            await eventually(http.entered.is_set)
            deletion = asyncio.create_task(stop_ticket_for_manual_support(channel.id)
                if stop else clear_deleted_ticket_channel(channel))
            tasks.append(deletion)
            await eventually(lambda: channel.id not in state.team_handoff_notice_by_channel)
            # Cancel the persistent worker too, exercising repeated child cancellation.
            closing = asyncio.create_task(bot.telegram_handoffs.close())
            tasks.append(closing)
            assert await asyncio.wait_for(handoff.edit_handoff_notice(
                chat_id="123", message_id=7602, message_text="Independent update"), timeout=1)
            queued = asyncio.create_task(handoff.edit_handoff_notice(
                chat_id="123", message_id=channel.id, message_text="Canceled queued update"))
            tasks.append(queued)
            await asyncio.sleep(.05)
            queued.cancel()
            queued_result, = await asyncio.gather(queued, return_exceptions=True)
            terminal_overtook = any(is_terminal(method, payload) for method, payload in http.requests[1:])
            http.release.set()
            await asyncio.wait_for(asyncio.gather(deletion, closing), timeout=3)
            await eventually(http.finished.is_set)
            target_operations = [(method, payload) for method, payload in http.applied
                if payload.get("message_id") == channel.id]
            failures = []
            if terminal_overtook or not target_operations or not is_terminal(*target_operations[-1]):
                failures.append("Terminal notice operation overtook the in-flight edit")
            if not isinstance(queued_result, asyncio.CancelledError) or any(
                payload.get("text") == "Canceled queued update" for _, payload in http.requests
            ):
                failures.append("Canceled queued edit reached Telegram")
            state_path = state._TICKET_STATE_DIR / f"{channel.id}.json"
            if stop:
                assert json.loads(state_path.read_text())["stopped"] is True
            else:
                assert not state_path.exists()
            assert channel.id not in state.handoff_delivery_tasks
            assert not channel.sent_messages
            assert not any("Delivery needs review" in payload.get("text", "") for _, payload in http.requests)
            assert not failures, "; ".join(failures)
            return {"terminal_notice_operation_last": True, "independent_notice_progressed": True,
                "queued_cancellation_sent_nothing": True, "worker_and_child_reaped": True,
                "ticket_state_correct": True, "http_application_order": [
                    {"method": method, "text": payload.get("text")} for method, payload in target_operations]}
        finally:
            http.release.set()
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await bot.close()
            state.clear_ticket_channel_state(channel.id, delete_persisted=True)


async def verify_polling_cancellation():
    with TelegramHttpFixture(held_method="getUpdates") as http:
        task = asyncio.create_task(handoff.fetch_telegram_updates())
        try:
            await eventually(http.entered.is_set)
            task.cancel()
            result, = await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=1)
            assert isinstance(result, asyncio.CancelledError)
            assert not http.release.is_set()
            assert await asyncio.wait_for(handoff.edit_handoff_notice(
                chat_id="123", message_id=7602, message_text="Independent update"), timeout=1)
            return {"polling_cancellation_prompt": True, "edits_independent_of_polling": True}
        finally:
            http.release.set()
            await asyncio.gather(task, return_exceptions=True)
            await eventually(http.finished.is_set)


async def verify_private_ticket_update(mode):
    import discord
    from ysupport.bot.discord_support_runtime import _record_waiting_for_team_followup

    channel = _FakeDiscordChannel(7610)
    channel.category = SimpleNamespace(id=1)
    owner = SimpleNamespace(id=7611, bot=False)
    bot_user = SimpleNamespace(id=7612, bot=True)
    staff = SimpleNamespace(id=7613, bot=False, guild_permissions=SimpleNamespace(administrator=True))
    messages = [SimpleNamespace(id=7620, author=owner, content="Check the old hash.", attachments=[])]
    entered, release = asyncio.Event(), asyncio.Event()
    image_modes = {"late_image", "late_image_summon", "late_image_reference", "late_image_text_reference", "staff_ack", "first_staff_ack",
                   "image_refresh_timeout", "image_refresh_deleted", "text_only_summon"}
    interrupted = {"restart", "ambiguous", "ambiguous_notice_retry", "recovery_gateway_ahead", "bounded_recovery",
                   "reconcile_timeout"}
    if mode in {"bounded_history", "bounded_recovery", "history_collision", "late_image_summon", "second_handoff_edited"}:
        messages[:0] = [SimpleNamespace(id=7500+i, author=owner, content=f"Earlier detail {i}", attachments=[])
                        for i in range(40)]
    if mode in {"staff_owner", "staff_owner_summon"}:
        owner.guild_permissions = staff.guild_permissions
    if mode == "older_recorded_edited":
        messages[0].content = "Later message 0"
    if mode == "assistant_revision":
        messages.append(SimpleNamespace(id=7621, author=bot_user, content="Approval complete.", attachments=[]))
    if mode == "linked_old_image":
        channel.guild = SimpleNamespace(id=2)
        messages[0].attachments = [SimpleNamespace(
            id=91, filename="old.png", url="https://cdn.discordapp.com/attachments/1/2/old.png",
            content_type="image/png", size=5,
        )]
        messages.extend(SimpleNamespace(id=7621+i, author=staff, content=f"Staff note {i}", attachments=[])
                        for i in range(35))
    if mode == "native_context":
        messages.extend(SimpleNamespace(id=7621+i, author=staff, content=f"Staff note {i}", attachments=[])
                        for i in range(13))

    def image(attachment_id, name):
        return SimpleNamespace(id=attachment_id, filename=f"{name}.png", size=5, content_type="image/png",
                               url=f"https://cdn.discordapp.com/attachments/1/{attachment_id}/{name}.png")

    reconciliation_reads = 0

    async def history(*, limit, after=None, oldest_first=False):
        nonlocal reconciliation_reads
        if mode == "reconcile_timeout" and after is not None:
            reconciliation_reads += 1
            if reconciliation_reads == 1:
                raise asyncio.TimeoutError("First reconciliation read timed out")
        rows = [message for message in messages if after is None or message.id > after.id]
        for message in (rows if oldest_first else reversed(rows)):
            if limit <= 0:
                break
            yield message
            limit -= 1

    async def send(content, **kwargs):
        await _FakeDiscordChannel.send(channel, content, **kwargs)
        message = SimpleNamespace(id=(messages[-1].id if messages else 7620) + 1, author=bot_user,
                                  content=content, attachments=[], nonce=kwargs.get("nonce"),
                                  reference=kwargs.get("reference"))
        messages.append(message)
        if mode == "close_notice_retry":
            http.fail_methods.add("editMessageText")
        if mode == "notice_deleted":
            http.deleted_messages.add(("123", channel.id))
        if mode == "late_gateway_duplicate":
            _record_waiting_for_team_followup(channel.id, messages[1])
        if mode in image_modes and len(channel.sent_messages) == 1:
            followup = SimpleNamespace(id=message.id + 1, author=owner, content="See the new screenshot.", attachments=[
                SimpleNamespace(id=92, filename="late.png", size=5, content_type="image/png",
                                url="https://cdn.discordapp.com/attachments/1/2/late.png")])
            messages.append(followup)
            _record_waiting_for_team_followup(channel.id, followup)
        if mode in interrupted and len(channel.sent_messages) == 1:
            raise ConnectionError("Discord accepted the message before the connection ended")
        return message

    async def fetch_message(message_id):
        if mode == "summon_reference_timeout":
            raise asyncio.TimeoutError("Discord request timed out")
        if mode == "older_recorded_deleted":
            raise discord.NotFound(SimpleNamespace(status=404, reason="Not Found"), "Unknown message")
        if mode == "text_only_summon":
            raise TimeoutError("An unrelated saved screenshot is temporarily unavailable")
        if mode == "image_refresh_timeout" and executor.calls == 1 and not channel.sent_messages[1:]:
            raise TimeoutError("Controlled Discord screenshot timeout")
        if mode == "image_refresh_deleted":
            return SimpleNamespace(attachments=[])
        return next(message for message in messages if message.id == message_id)

    channel.history, channel.send, channel.fetch_message = history, send, fetch_message

    class Executor:
        calls = 0

        async def execute_turn(self, request, hooks=None):
            self.calls += 1
            self.last_request = request
            if mode == "stale_session":
                assert sessions.load(f"ticket:{channel.id}") is None, "Draft reused a pre-handoff native session"
            context = json.dumps(request.input_list)
            if self.calls == 1 and mode == "freshness":
                entered.set()
                await release.wait()
            if mode == "gateway_ahead" and self.calls == 1:
                _record_waiting_for_team_followup(channel.id, SimpleNamespace(
                    id=7623, content="The new hash replaces the old one.", attachments=[]))
            if mode in {"keeps_changing", "review_notice_retry"}:
                messages[0].content = f"The transaction changed again ({self.calls})."
                if mode == "review_notice_retry" and self.calls == 2:
                    http.fail_methods.add("editMessageText")
            if mode == "older_recorded_edited" and self.calls == 1:
                messages[1].content = "Corrected again after a new wallet check."
            if mode == "native_context":
                support = SupportTurnRequest.from_ticket_execution_request(
                    TicketExecutionTransportRequest.from_turn_request(request))
                answer = ("I can see the original question." if any(
                    row["role"] == "user" for row in support.recent_transcript
                ) else "The original question is missing.")
            elif mode == "assistant_revision":
                answer = "Approval is paused." if "Approval paused." in context else "Approval is complete."
                messages[1].content = "Approval paused."
            elif "corrected hash" in context:
                assert "Keeper is checking the new transaction" in context
                assert [item["filename"] for item in request.attachments] == ["current.png"]
                answer = "I checked the corrected hash."
            else:
                answer = "I checked the old hash."
            return SimpleNamespace(flow_outcome=TicketAgentFlowOutcome(
                raw_final_reply=answer, conversation_history=request.current_history + [
                    {"role": "assistant", "content": answer}], completed_agent_key=None,
                requires_human_handoff=False,
                handoff_reply_action="close" if request.turn_source == TELEGRAM_HANDOFF_TURN_SOURCE else None),
                updated_job=request.investigation_job)

    executor = Executor()

    def start_bot():
        bot = TicketBot(intents=discord.Intents.none())
        bot._connection.user = bot_user
        bot.get_channel = lambda _channel_id: channel
        bot.investigation_executor = executor
        return bot

    with (
        TelegramHttpFixture(held_method=None) as http,
        tempfile.TemporaryDirectory(prefix="ysupport-handoff-sessions-") as session_dir,
        patch.object(config, "TICKET_EXECUTION_CODEX_SESSION_DIR", session_dir),
    ):
        sessions = CodexSupportSessionManager(session_dir, max_age_hours=1)
        if mode == "stale_session":
            sessions.record_success(conversation_key=f"ticket:{channel.id}",
                session_id="550e8400-e29b-41d4-a716-446655440000", human_handoff_active=True)
        http.enforce_idempotence = mode == "notice_deleted"
        bot = start_bot()
        task = None
        try:
            state.remember_ticket_owner_user_id(channel.id, owner.id)
            initial_history = [{"role": "user", "content": item.content} for item in messages if item.author is owner]
            state.conversation_threads[channel.id] = list(initial_history)
            state.get_or_create_ticket_investigation_job(channel.id).mark_escalated_to_human()
            if mode != "first_staff_ack":
                state.mark_ticket_channel_stopped(channel.id, reason="staff_takeover")
            notice = state.TeamHandoffNotice("123", channel.id, "Review", message_text="Check ticket")
            state.remember_team_handoff_notice(channel.id, notice)
            parent = {"message_id": channel.id}
            if mode == "linked_old_image":
                notice.followup_telegram_ids.append(100)
                parent = {"message_id": 100, "entities": [{
                    "type": "text_link", "url": f"https://discord.com/channels/2/{channel.id}/7620",
                }]}
            with patch.object(bot.telegram_handoffs, "_wake_delivery_worker"):
                await bot.telegram_handoffs._handle_telegram_handoff_update({"message": {
                    "chat": {"id": 123}, "message_id": 200, "text": "Tell the user which transaction was checked.",
                    "reply_to_message": parent,
                }})
            if mode in {"deleted_before_draft", "deleted_user_message"}:
                messages.clear()
            if mode == "deleted_user_message":
                messages.append(SimpleNamespace(id=7621, author=staff, content="I'll check this.", attachments=[]))
            if mode == "late_gateway_duplicate":
                messages.append(SimpleNamespace(id=7621, author=owner, content="I found the withdrawal hash.", attachments=[]))
            if mode == "history_collision":
                messages.append(SimpleNamespace(id=7621, author=owner, content="Earlier detail 1", attachments=[]))
                messages.extend(SimpleNamespace(id=7622+i, author=staff, content=f"Later staff note {i}", attachments=[])
                                for i in range(29))
            if mode in {"gateway_masked", "gateway_masked_legacy"}:
                owner.name, staff.name = "owner", "staff"
                correction = SimpleNamespace(
                    id=7621, author=owner, channel=channel, reference=None, content="Correction with a screenshot from Base.",
                    attachments=[SimpleNamespace(id=95, filename="base.png", size=5, content_type="image/png",
                                                 url="https://cdn.discordapp.com/attachments/1/2/base.png")],
                )
                acknowledgement = SimpleNamespace(
                    id=7622, author=staff, channel=channel, reference=None,
                    content="Thanks, I'll take a look.", attachments=[],
                )
                messages.append(acknowledgement)
                with patch.object(config, "CATEGORY_CONTEXT_MAP", {1: "yearn"}), patch(
                    "ysupport.bot.client.discord.TextChannel", _FakeDiscordChannel,
                ):
                    await bot.on_message(correction)
                    await bot.on_message(acknowledgement)
                path = state._TICKET_STATE_DIR / f"{channel.id}.json"
                payload = json.loads(path.read_text())
                if mode == "gateway_masked_legacy":
                    del payload["team_handoff_notice"]["discord_input_ids"]
                    payload["team_handoff_notice"]["latest_discord_input_id"] = acknowledgement.id
                await bot.close()
                state.clear_ticket_channel_state(channel.id, delete_persisted=False)
                path.write_text(json.dumps(payload))
                state.hydrate_ticket_state(channel.id)
                bot = start_bot()
            if mode in {"older_recorded_input", "recorded_image_priority", "older_recorded_edited",
                        "older_recorded_deleted", "older_recorded_image_missing", "image_without_mime", "second_handoff_edited"}:
                correction = SimpleNamespace(id=7621, author=owner, content="Use my corrected withdrawal details.",
                                             attachments=[image(101, "correction")])
                if mode == "image_without_mime":
                    correction.attachments[0].content_type = None
                messages.append(correction)
                _record_waiting_for_team_followup(channel.id, correction)
                if mode == "older_recorded_image_missing":
                    correction.attachments.clear()
                if mode not in {"recorded_image_priority", "second_handoff_edited"}:
                    messages.extend(SimpleNamespace(id=7622+i, author=owner, content=f"Later message {i}", attachments=[])
                                    for i in range(30))
                elif mode == "recorded_image_priority":
                    messages.extend(SimpleNamespace(id=7622+i, author=staff, content=f"Staff screenshot {i}",
                                                    attachments=[image(102+i, f"staff-{i}")]) for i in range(4))
                if mode == "older_recorded_edited":
                    path = state._TICKET_STATE_DIR / f"{channel.id}.json"
                    persisted = json.loads(path.read_text())
                    if "history_discord_offsets" in persisted:
                        persisted["team_handoff_notice"]["discord_history_offsets"] = persisted.pop("history_discord_offsets")
                    await bot.close()
                    state.clear_ticket_channel_state(channel.id, delete_persisted=False)
                    path.write_text(json.dumps(persisted))
                    state.hydrate_ticket_state(channel.id)
                    bot = start_bot()
            task = asyncio.create_task(bot.telegram_handoffs._resume_pending_telegram_handoff_replies())
            if mode == "freshness":
                await asyncio.wait_for(entered.wait(), timeout=5)
                messages[0].content = "Check the corrected hash instead."
                messages.extend([
                    SimpleNamespace(id=7621, author=owner, content="", attachments=[SimpleNamespace(
                        id=91, filename="current.png", size=5, content_type="image/png",
                        url="https://cdn.discordapp.com/attachments/1/2/current.png?ex=updated")]),
                    SimpleNamespace(id=7622, author=staff, content="Keeper is checking the new transaction.", attachments=[]),
                ])
                release.set()
            await asyncio.wait_for(task, timeout=5)
            if mode in {"older_recorded_deleted", "older_recorded_image_missing"}:
                assert not channel.sent_messages and executor.calls == 0
            elif mode == "late_gateway_duplicate":
                assert len(channel.sent_messages) == 1 and executor.calls == 1
                saved = state.conversation_threads[channel.id]
                assert sum(row["content"] == messages[1].content for row in saved) == 1, saved
            elif mode == "second_handoff_edited":
                assert len(channel.sent_messages) == 1 and executor.calls == 1
                assert channel.id not in state.team_handoff_notice_by_channel
                path = state._TICKET_STATE_DIR / f"{channel.id}.json"
                persisted = path.read_bytes()
                await bot.close()
                state.clear_ticket_channel_state(channel.id, delete_persisted=False)
                path.write_bytes(persisted)
                state.hydrate_ticket_state(channel.id)
                bot = start_bot()
                old_content = correction.content
                correction.content = "New wallet after revising the first correction."
                state.get_or_create_ticket_investigation_job(channel.id).mark_escalated_to_human()
                state.remember_team_handoff_notice(channel.id,
                    state.TeamHandoffNotice("123", channel.id + 1, "Review again", message_text="Second handoff"))
                with patch.object(bot.telegram_handoffs, "_wake_delivery_worker"):
                    await bot.telegram_handoffs._handle_telegram_handoff_update({"message": {
                        "chat": {"id": 123}, "message_id": 201, "text": "Update the user on the newer review.",
                        "reply_to_message": {"message_id": channel.id + 1},
                    }})
                await bot.telegram_handoffs._resume_pending_telegram_handoff_replies()
                saved = json.loads(path.read_text())["history"]
                contents = [row["content"] for row in saved]
                assert len(channel.sent_messages) == 2 and executor.calls == 2
                assert old_content not in contents and contents.count(correction.content) == 1, contents
                assert all(row["content"] in contents for row in initial_history)
            elif mode in {"older_recorded_input", "recorded_image_priority", "older_recorded_edited", "image_without_mime"}:
                assert len(channel.sent_messages) == 1 and executor.calls == (2 if mode == "older_recorded_edited" else 1)
                request = SupportTurnRequest.from_ticket_execution_request(
                    TicketExecutionTransportRequest.from_turn_request(executor.last_request))
                assert any(row["content"] == correction.content for row in request.recent_transcript)
                assert "correction.png" in [item["filename"] for item in request.attachments]
                if mode == "older_recorded_edited":
                    path = state._TICKET_STATE_DIR / f"{channel.id}.json"
                    saved = json.loads(path.read_text())["history"]
                    assert not any(row["content"] == "Use my corrected withdrawal details." for row in saved), saved
                    assert sum(row["content"] == correction.content for row in saved) == 1
                    assert sum(row["content"] == "Later message 0" for row in saved) == 2
            elif mode in {"older_summon_reference", "staff_owner_summon", "summon_reference_timeout"}:
                assert len(channel.sent_messages) == 1
                screenshot = SimpleNamespace(id=7622, author=owner, content="Please see my vault screenshot.",
                                             attachments=[image(101, "referenced")])
                messages.append(screenshot)
                if mode in {"older_summon_reference", "summon_reference_timeout"}:
                    messages.extend(SimpleNamespace(id=7623+i, author=staff, content=f"Staff note {i}", attachments=[])
                                    for i in range(30))
                staff.name = "staff"
                command = SimpleNamespace(id=messages[-1].id+1, author=staff, channel=channel, attachments=[],
                                          reference=SimpleNamespace(message_id=screenshot.id), content="y: Explain this.")
                messages.append(command)
                with patch.object(config, "CATEGORY_CONTEXT_MAP", {1: "yearn"}), patch(
                    "ysupport.bot.client.discord.TextChannel", _FakeDiscordChannel,
                ):
                    await bot.on_message(command)
                    await state.pending_tasks[channel.id]
                assert len(channel.sent_messages) == 2
                if mode == "summon_reference_timeout":
                    assert "referenced Discord message" in channel.sent_messages[-1] and executor.calls == 1
                else:
                    assert executor.calls == 2
                    assert {"role": "user", "content": screenshot.content} in executor.last_request.current_history
                    assert [item["source_author_role"] for item in executor.last_request.attachments
                            if item["filename"] == "referenced.png"] == ["ticket_user"]
            elif mode in interrupted:
                assert len(channel.sent_messages) == 1
                assert state.team_handoff_notice_by_channel[channel.id].status == "posting"
                if mode in {"ambiguous", "ambiguous_notice_retry"}:
                    messages.pop()
                await bot.close()
                path = state._TICKET_STATE_DIR / f"{channel.id}.json"
                persisted = path.read_bytes()
                state.clear_ticket_channel_state(channel.id, delete_persisted=False)
                path.write_bytes(persisted)
                state.hydrate_ticket_state(channel.id)
                bot = start_bot()
                if mode == "recovery_gateway_ahead":
                    _record_waiting_for_team_followup(channel.id, SimpleNamespace(
                        id=7623, content="My latest follow-up is missing from this snapshot.", attachments=[]))
                if mode == "ambiguous_notice_retry":
                    http.fail_methods.add("editMessageText")
                if mode == "reconcile_timeout":
                    try:
                        await bot.telegram_handoffs._resume_pending_telegram_handoff_replies()
                    except asyncio.TimeoutError:
                        pass
                    assert state.team_handoff_notice_by_channel[channel.id].status == "posting"
                await bot.telegram_handoffs._resume_pending_telegram_handoff_replies()
                assert len(channel.sent_messages) == 1 and executor.calls == 1, "Interrupted send was retried"
                if mode == "reconcile_timeout":
                    assert reconciliation_reads == 2 and channel.id not in state.team_handoff_notice_by_channel
                    assert any("Replies closed." in payload.get("text", "") for _, payload in http.applied)
                if mode == "recovery_gateway_ahead":
                    saved = json.loads(path.read_text())["history"]
                    assert any("latest follow-up" in item["content"] for item in saved), saved
                if mode == "ambiguous_notice_retry":
                    http.fail_methods.clear()
                    await bot.telegram_handoffs._resume_pending_telegram_handoff_replies()
                    assert state.team_handoff_notice_by_channel[channel.id].status == "review"
                    assert any("Delivery needs review" in payload.get("text", "") for _, payload in http.applied)
            elif mode == "close_notice_retry":
                assert len(channel.sent_messages) == 1
                await bot.telegram_handoffs._resume_pending_telegram_handoff_replies()
                http.fail_methods.clear()
                await bot.telegram_handoffs._resume_pending_telegram_handoff_replies()
                assert len(channel.sent_messages) == 1 and executor.calls == 1
                assert any("Replies closed." in payload.get("text", "") for _, payload in http.applied)
            elif mode in {"notice_deleted", "stale_session", "bounded_history", "history_collision", "staff_owner"} | image_modes:
                assert len(channel.sent_messages) == 1 and executor.calls == 1
            elif mode == "linked_old_image":
                assert len(channel.sent_messages) == 1 and executor.calls == 1
                assert [item["filename"] for item in executor.last_request.attachments] == ["old.png"]
            elif mode == "native_context":
                assert channel.sent_messages == ["I can see the original question."]
            elif mode == "assistant_revision":
                assert channel.sent_messages == ["Approval is paused."] and executor.calls == 2
            elif mode == "freshness":
                assert channel.sent_messages == ["I checked the corrected hash."] and executor.calls == 2
                assert "old hash" not in json.dumps(state.conversation_threads[channel.id])
            elif mode == "gateway_ahead":
                assert not channel.sent_messages, "A stale reply was posted while Discord history was behind"
                assert "new hash" in json.dumps(state.conversation_threads[channel.id])
            elif mode in {"gateway_masked", "gateway_masked_legacy"}:
                assert executor.calls == 0 and not channel.sent_messages
                assert any(row["content"] == correction.content for row in state.conversation_threads[channel.id])
                assert state.team_handoff_notice_by_channel[channel.id].followup_attachments[0]["filename"] == "base.png"
            elif mode in {"deleted_before_draft", "deleted_user_message"}:
                assert executor.calls == 0 and not channel.sent_messages, "Deleted ticket context was synthesized"
            else:
                assert not channel.sent_messages and executor.calls == 2
                assert state.team_handoff_notice_by_channel[channel.id].status == "review"
            if mode == "review_notice_retry":
                assert not any("Delivery needs review" in row.get("text", "") for _, row in http.applied)
                await bot.close()
                path = state._TICKET_STATE_DIR / f"{channel.id}.json"
                persisted = path.read_bytes()
                state.clear_ticket_channel_state(channel.id, delete_persisted=False)
                path.write_bytes(persisted)
                state.hydrate_ticket_state(channel.id)
                bot = start_bot()
                http.fail_methods.clear()
                await bot.telegram_handoffs._resume_pending_telegram_handoff_replies()
                assert any("Delivery needs review" in row.get("text", "") for _, row in http.applied)
                requests = len(http.requests)
                await bot.telegram_handoffs._resume_pending_telegram_handoff_replies()
                assert len(http.requests) == requests, "The confirmed review notice was edited again"
                assert executor.calls == 2 and not channel.sent_messages
            if mode in {"bounded_history", "bounded_recovery", "history_collision"} | image_modes:
                path = state._TICKET_STATE_DIR / f"{channel.id}.json"
                payload = json.loads(path.read_text())
                if mode in image_modes:
                    assert not payload["team_handoff_notice"]
                    state.clear_ticket_channel_state(channel.id, delete_persisted=False)
                    path.write_text(json.dumps(payload))
                    state.hydrate_ticket_state(channel.id)
                    assert channel.id not in state.pending_messages
                    assert [item["filename"] for item in state.pending_attachments_by_channel.get(channel.id, [])] == ["late.png"]
                    assert any("new screenshot" in item["content"] for item in payload["history"])
                    if mode != "late_image":
                        summon = mode in {"late_image_summon", "late_image_reference", "late_image_text_reference", "image_refresh_timeout",
                                          "image_refresh_deleted", "text_only_summon"}
                        next_id = messages[-1].id + 1
                        messages.extend(SimpleNamespace(id=next_id+i, author=staff, content=f"Staff note {i}", attachments=[])
                                        for i in range(13))
                        command = SimpleNamespace(
                            id=next_id+13, author=staff, channel=channel, reference=None, attachments=[],
                            content="y: Explain the user's screenshot." if summon else "Thanks, I will take a look.")
                        if mode == "text_only_summon":
                            command.content = "y: Tell the user the team will post an update tomorrow."
                        if mode == "late_image_reference":
                            command.content = "y: Explain this."
                            command.reference = SimpleNamespace(
                                message_id=next(item.id for item in messages if item.author is owner and item.attachments)
                            )
                        elif mode == "late_image_text_reference":
                            command.reference = SimpleNamespace(message_id=messages[-1].id)
                        staff.name = "staff"
                        messages.append(command)
                        with patch.object(config, "CATEGORY_CONTEXT_MAP", {1: "yearn"}), patch(
                            "ysupport.bot.client.discord.TextChannel", _FakeDiscordChannel,
                        ):
                            await bot.on_message(command)
                            if summon:
                                await state.pending_tasks[channel.id]
                            if mode in {"image_refresh_timeout", "image_refresh_deleted"}:
                                assert executor.calls == 1 and "screenshot" in channel.sent_messages[-1].lower()
                                retry = SimpleNamespace(**{**vars(command), "id": command.id + 2})
                                if mode == "image_refresh_timeout":
                                    assert state.pending_attachments_by_channel[channel.id]
                                else:
                                    assert not state.pending_attachments_by_channel.get(channel.id)
                                    assert json.loads(path.read_text())["pending_ticket_input"] is None
                                    retry.attachments = next(item.attachments for item in messages if item.author is owner and item.attachments)
                                messages.append(retry)
                                await bot.on_message(retry)
                                await state.pending_tasks[channel.id]
                                assert executor.calls == 2
                            if mode == "text_only_summon":
                                assert executor.calls == 2 and not executor.last_request.attachments
                            elif summon:
                                assert [item["filename"] for item in executor.last_request.attachments] == ["late.png"]
                        after = json.loads(path.read_text())
                        assert after["history"][:len(payload["history"])] == payload["history"]
                        if not summon or mode == "text_only_summon":
                            assert after["pending_ticket_input"] == payload["pending_ticket_input"]
                elif mode == "history_collision":
                    assert [item for item in payload["history"] if item["role"] == "user"][:len(initial_history)] == initial_history
                else:
                    assert [item for item in payload["history"] if item["role"] == "user"] == initial_history
            assert state.stop_reasons_by_channel[channel.id] == "staff_takeover"
            review_modes = {"ambiguous", "ambiguous_notice_retry", "keeps_changing", "gateway_ahead", "gateway_masked",
                            "gateway_masked_legacy",
                            "deleted_before_draft", "deleted_user_message", "older_recorded_deleted",
                            "older_recorded_image_missing", "review_notice_retry"}
            assert (channel.id in state.team_handoff_notice_by_channel) == (mode in review_modes)
            if mode in review_modes:
                assert any("Delivery needs review" in payload.get("text", "") for _, payload in http.requests)
            return {"mode": mode, "discord_sends": len(channel.sent_messages), "native_turns": executor.calls}
        finally:
            release.set()
            if task is not None:
                await asyncio.gather(task, return_exceptions=True)
            await bot.close()
            state.clear_ticket_channel_state(channel.id, delete_persisted=True)


async def verify_handoff_presentation(*, public=True, metadata=True, summary_failure=None):
    channel_id, author_id, original_id = 7681, 7682, 7683
    question = "Is this vault retired? The keeper seems inactive."
    support_reply = (
        "The vault is not marked retired. Convex last reported Oct 19 and its "
        "harvest trigger is true. Why the keeper has not acted remains unknown."
    )
    action = "Keeper/strategist review is needed; decide whether to harvest."
    summary = "Convex last reported Oct 19 and its trigger is true; the keeper cause remains unknown."
    proof = "Receipt on Ethereum at block 123. https://etherscan.io/tx/" + "0x" + "a" * 64
    original = _FakeOriginalMessage(author_id, question)
    channel = _FakePublicChannel(channel_id, original) if public else _FakeDiscordChannel(channel_id)
    channel.category = SimpleNamespace(id=1)
    channel.name = 'vaults<&"' if public else 'ticket-1633'
    channel.guild = SimpleNamespace(id=734804446353031319, name="SERVER NAME MUST NOT APPEAR")
    if not metadata:
        channel.name = channel.guild = None
    bot = TicketBot(intents=__import__("discord").Intents.none())
    bot.get_channel = lambda _channel_id: channel
    executor = FakeInvestigationExecutor(result=SimpleNamespace(
        flow_outcome=TicketAgentFlowOutcome(
            raw_final_reply=support_reply,
            conversation_history=[{"role": "user", "content": question},
                                  {"role": "assistant", "content": support_reply}],
            completed_agent_key=None, requires_human_handoff=True, handoff_reason=action,
            verified_evidence=[proof]),
        updated_job=state.TicketInvestigationJob(channel_id=channel_id)))
    bot.investigation_executor = executor
    with TelegramHttpFixture(held_method=None, summary_error=summary_failure == "http",
            summary_output=json.dumps({"summary": summary}) if summary_failure is None else None) as http:
        async with AsyncOpenAI(api_key="fixture",
                base_url=f"http://127.0.0.1:{http.server.server_port}/v1", max_retries=0) as summary_client:
            with (
                patch.object(config, "OPENAI_API_KEY", "fixture"),
                patch.dict(os.environ, {"YSUPPORT_ALLOW_TEST_LLM": "1"}),
                patch.object(handoff, "_handoff_summary_async_client", summary_client),
                patch('ysupport.bot.client._outer_support_boundary_result',
                      return_value={"classification": "yearn_support", "tripwire_triggered": False}),
                patch('ysupport.bot.client.discord.TextChannel', _FakeDiscordChannel),
                patch.object(config, "PUBLIC_TRIGGER_USER_IDS", {"42"}),
                patch.object(config, "TRIGGER_CONTEXT_MAP", {"y": "yearn"}),
            ):
                try:
                    if public:
                        trigger = _FakeTriggerMessage(channel, reference_message_id=original_id)
                        trigger.author = SimpleNamespace(id=42, name="fixture", bot=False)
                        trigger.content = "y"
                        await bot.on_message(trigger)
                        assert trigger.deleted
                        await eventually(lambda: bot.telegram_handoffs.public.records[original_id].status == "open")
                    else:
                        state.pending_messages[channel_id] = question
                        state.remember_ticket_owner_user_id(channel_id, author_id)
                        await bot.process_ticket_message(channel_id,
                            state.BotRunContext(channel_id=channel_id, project_context="yearn"),
                            skip_debounce=True)
                        await eventually(lambda: state.team_handoff_notice_by_channel[channel_id].status == "open")
                    requests = [payload for method, payload in http.requests if method == "responses"]
                    assert len(requests) == 1
                    context = json.loads(requests[0]["input"].split("Context JSON:\n", 1)[1])
                    assert context["support_reply"] == support_reply, "Completed findings missing from summary input"
                    assert context["latest_text"] == question and context["reason"] == action
                    sends = [payload for method, payload in http.requests if method == "sendMessage"]
                    assert len(sends) == 1
                    notice = bot.telegram_handoffs.public.records[original_id].message_text if public else state.team_handoff_notice_by_channel[channel_id].message_text
                    assert "SERVER NAME" not in notice and "Ticket-7681" not in notice
                    assert ("<b>Action</b>: " if public else "<b>Action</b>\n") + action in notice
                    assert ("<b>Issue</b>: " if public else "<b>Context</b>\n") + (
                        support_reply if summary_failure else summary) in notice
                    assert ("<b>Verified evidence</b>" in notice) == (not public)
                    assert (proof in notice) == (not public)
                    assert any(("I've notified" if public else "I’ll ask") in text for text in channel.sent_messages)
                    if metadata:
                        target = f"https://discord.com/channels/{channel.guild.id}/{channel.id}"
                        if public:
                            target += f"/{original_id}"
                            assert f"/{trigger.id}\"" not in notice
                        assert f'href="{target}"' in notice
                        assert ('Public support · #vaults&lt;&amp;&quot;' if public else '#ticket-1633') in notice
                    else:
                        assert 'href=' not in notice and "Public support · Channel 7681" in notice
                    if public:
                        assert "I will post one reply to their original Discord message." in notice
                        assert "Preparing handoff" in sends[0]["text"] and "reply_markup" not in sends[0]
                        assert any(method == 'editMessageText' and payload['text'] == notice
                            and payload['reply_markup']['inline_keyboard'] for method, payload in http.requests)
                        assert author_id not in state.public_conversations
                        assert not (state._PUBLIC_STATE_DIR / f"{author_id}.json").exists()
                        assert channel_id not in state.team_handoff_notice_by_channel
                        saved = bot.telegram_handoffs.public.records[original_id]
                        assert saved.history and saved.status == "open"
                        await bot.telegram_handoffs._handle_telegram_handoff_update({"callback_query": {
                            "id": "public-dismiss", "data": "dismiss_handoff", "message": {
                                "message_id": saved.telegram_message_id, "chat": {"id": 123}}}})
                        await eventually(lambda: original_id not in bot.telegram_handoffs.public.records)
                        assert channel_id not in state.stopped_channels and len(executor.calls) == 1
                    else:
                        assert "Reply here to update the ticket." in notice
                        assert "Preparing handoff" in sends[0]["text"] and "reply_markup" not in sends[0]
                        assert any(method == "editMessageText" and payload["text"] == notice
                                   and payload["reply_markup"]["inline_keyboard"] for method, payload in http.applied)
                        saved = state.team_handoff_notice_by_channel[channel_id]
                        assert saved.message_text == notice and saved.status == "open"
                        await bot.telegram_handoffs._handle_telegram_handoff_update({"callback_query": {
                            "id": "dismiss-fixture", "data": "dismiss_handoff", "message": {
                                "message_id": saved.telegram_message_id, "chat": {"id": 123}}}})
                        await eventually(lambda: channel_id not in state.team_handoff_notice_by_channel)
                        assert channel_id in state.stopped_channels
                    assert not any(method == "deleteMessage" for method, _ in http.requests)
                    edits = [payload for method, payload in http.applied if method == "editMessageText"
                             and payload["message_id"] == saved.telegram_message_id]
                    assert edits[-1]["text"] == handoff.build_dismissed_handoff_notice(notice)
                    buttons = edits[-1]["reply_markup"]["inline_keyboard"]
                    if public:
                        assert not buttons
                    else:
                        assert buttons == [[{"text": "Reopen", "callback_data": f"reopen_ticket:{channel_id}"}]]
                    assert "Telegram replies are closed" in edits[-1]["text"]
                    await bot.telegram_handoffs._handle_telegram_handoff_update({"message": {
                        "message_id": 9876, "chat": {"id": 123}, "reply_to_message": {
                            "message_id": saved.telegram_message_id}, "text": "Send this late reply to Discord."}})
                    assert len(executor.calls) == 1
                    return {"notice": notice, "findings_reached_summary_model": True, "verified_evidence_in_notice": not public,
                        "summary_fallback": summary_failure, "source_metadata_present": metadata,
                        "public_context_saved_and_dismissed" if public else "ticket_dismissal_preserved": True}
                finally:
                    await bot.close()
                    state.clear_public_conversation(author_id)
                    state.clear_ticket_channel_state(channel_id, delete_persisted=True)


async def verify_requested_info_roundtrip():
    import discord
    from ysupport.bot.discord_support_runtime import _record_waiting_for_team_followup

    channel = _FakeDiscordChannel(7720)
    channel.category = SimpleNamespace(id=1)
    channel.guild = SimpleNamespace(id=2)
    channel.name = "ticket-1651"
    owner = SimpleNamespace(id=7721, name="requester", bot=False)
    staff = SimpleNamespace(id=7722, name="staff", bot=False, guild_permissions=SimpleNamespace(administrator=True))
    bot_user = SimpleNamespace(id=7723, name="ySupport", bot=True)

    def image(ident):
        return SimpleNamespace(id=ident, filename=f"{ident}.png", size=5, content_type="image/png",
                               url=f"https://cdn.discordapp.com/attachments/1/{ident}/image.png")

    messages = [SimpleNamespace(id=7800, author=owner, content="Could staff check my email?",
                                attachments=[])]

    async def history(*, limit, after=None, oldest_first=False):
        rows = [m for m in messages if after is None or m.id > after.id]
        for m in (rows if oldest_first else list(reversed(rows)))[:limit]:
            yield m

    async def fetch_message(message_id):
        return next(m for m in messages if m.id == message_id)

    async def send(content, **kwargs):
        nonce = kwargs.get("nonce")
        if nonce and nonce.startswith("ha:"):
            assert not any(method == "sendMessage" and f"/{nonce[3:]}" in payload["text"]
                           for method, payload in http.requests)
        msg = SimpleNamespace(id=messages[-1].id + 1, author=bot_user, content=content, attachments=[],
                              reference=kwargs.get("reference"), nonce=nonce)
        messages.append(msg)
        return msg

    channel.history, channel.fetch_message, channel.send = history, fetch_message, send
    lookup = "What’s their email address?"
    ask_address = "Ask what email address they used."
    ask_screenshot = "Can you ask them for a screenshot of the inbox search?"
    finish = "Tell the user the team confirmed receipt."
    progress = "Let them know we’re checking with security."
    ask_date = "Ask which day the team should check."
    acknowledgment = "Thanks, I’ll take a look."

    class Executor:
        def __init__(self):
            self.calls = []

        async def execute_turn(self, request, hooks=None):
            self.calls.append(request.aggregated_text)
            assert request.turn_source == TELEGRAM_HANDOFF_TURN_SOURCE
            assert hooks.send_progress_update is None
            known_address = any("requester@example.test" in row["content"] for row in request.current_history)
            action, answer, next_action = {
                lookup: ("reply_in_telegram",
                         "They used requester@example.test." if known_address else "The ticket has no sender address.",
                         None),
                ask_address: ("ask_user", "Which email address did you send it from?",
                              "Check the reported sender address against the inbox."),
                ask_screenshot: ("ask_user", "Can you share a screenshot of the inbox search?", None),
                finish: ("close", "The team confirmed receipt.", None),
                progress: ("update_user", "The team is checking your report.", None),
                ask_date: ("ask_user", "Which day should the team check?", None),
                acknowledgment: ("no_update", "", None),
            }[request.aggregated_text]
            return SimpleNamespace(
                flow_outcome=TicketAgentFlowOutcome(
                    raw_final_reply=answer, conversation_history=[], completed_agent_key=None,
                    requires_human_handoff=False, handoff_reply_action=action, next_staff_action=next_action,
                ),
                updated_job=request.investigation_job,
            )

    executor = Executor()

    def make_bot():
        client = TicketBot(intents=discord.Intents.none())
        client._connection.user = bot_user
        client.get_channel = lambda ident: channel if ident == channel.id else None
        client.investigation_executor = executor
        return client

    async def telegram_reply(bot, parent_id, message_id, text, **parent_fields):
        await bot.telegram_handoffs._handle_telegram_handoff_update({"message": {
            "chat": {"id": 123}, "message_id": message_id, "text": text,
            "reply_to_message": {"message_id": parent_id, **parent_fields},
        }})

    async def discord_message(bot, author, content, *, attachments=()):
        msg = SimpleNamespace(id=messages[-1].id + 1, author=author, content=content,
                              channel=channel, reference=None, attachments=list(attachments), reply=send)
        messages.append(msg)
        await bot.on_message(msg)
        return msg

    with (
        TelegramHttpFixture(held_method=None) as http,
        patch.object(config, "CATEGORY_CONTEXT_MAP", {1: "yearn"}),
        patch.object(config, "TELEGRAM_BOT_TOKEN", "900:fixture"),
        patch("ysupport.bot.client.discord.TextChannel", _FakeDiscordChannel),
        patch("ysupport.bot.discord_support_runtime.summarize_handoff_summary", return_value=None),
    ):
        bot = make_bot()
        try:
            state.remember_ticket_owner_user_id(channel.id, owner.id)
            state.mark_ticket_channel_stopped(channel.id, reason="staff_takeover")
            state.remember_team_handoff_notice(channel.id, state.TeamHandoffNotice("123", 7900, "Check email", "Notice"))
            async def reopen(bot, parent_id, *, chat_id=123):
                await bot.telegram_handoffs._handle_telegram_handoff_update({"callback_query": {
                    "id": "reopen", "data": f"reopen_ticket:{channel.id}", "message": {
                        "message_id": parent_id, "chat": {"id": chat_id},
                    },
                }})

            def notice_is(status):
                saved = state.team_handoff_notice_by_channel.get(channel.id)
                return saved is not None and saved.status == status

            await telegram_reply(bot, 7900, 7899, lookup)
            await eventually(lambda: notice_is("open") and executor.calls == [lookup])
            assert len(messages) == 1
            assert not any(row["content"] == "The ticket has no sender address."
                           for row in state.conversation_threads.get(channel.id, []))
            assert any(method == "sendMessage" and payload["reply_to_message_id"] == 7899
                       and payload["text"] == "The ticket has no sender address." for method, payload in http.applied)

            await telegram_reply(bot, 7900, 7901, ask_address)
            await eventually(lambda: notice_is("awaiting_user"))
            assert messages[-1].content == "Which email address did you send it from?"

            path = state._TICKET_STATE_DIR / f"{channel.id}.json"
            await bot.close()
            blank = SimpleNamespace(id=messages[-1].id + 1, author=owner, content="Old answer", attachments=[])
            messages.append(blank)
            _record_waiting_for_team_followup(channel.id, blank)
            state.team_handoff_notice_by_channel[channel.id].answer_id = blank.id
            blank.content = ""
            assert state.persist_ticket_state(channel.id)
            with patch.object(state, "persist_ticket_state", return_value=True):
                state.clear_ticket_channel_state(channel.id)
            first_part = SimpleNamespace(id=messages[-1].id + 1, author=owner, content="One sec.", attachments=[])
            answer = SimpleNamespace(id=first_part.id + 1, author=owner,
                                     content="I sent it from requester@example.test.", attachments=[])
            messages.extend([first_part, answer])
            bot = make_bot()
            assert state.hydrate_persisted_ticket_work() == (1, [])
            assert json.loads(path.read_text())["team_handoff_notice"]["status"] == "awaiting_user"
            with patch.object(channel, "send", wraps=send) as discord_send:
                await bot.telegram_handoffs._resume_pending_telegram_handoff_replies()
                discord_send.assert_awaited_once()
                assert discord_send.await_args.kwargs["reference"].message_id == first_part.id
            await eventually(lambda: notice_is("open"))
            first_update, sent = [payload for method, payload in http.applied if method == "sendMessage"
                                  and payload.get("reply_to_message_id") == 7900]
            assert "One sec." in first_update["text"]
            assert not any(row["content"] == "Old answer" for row in state.conversation_threads[channel.id])
            assert "User replied" in sent["text"] and "Reply here with what you find." in sent["text"]
            assert sent["text"].index("Check the reported sender") < sent["text"].index("requester@example.test")
            assert "requester@example.test" in sent["text"] and f"/2/{channel.id}/{answer.id}" in sent["text"]
            notice = state.team_handoff_notice_by_channel[channel.id]
            assert notice.status == "open" and notice.telegram_message_id == 7900
            answer_notice_id = notice.followup_telegram_ids[-1]
            assert channel.id in state.stopped_channels and executor.calls == [lookup, ask_address]
            await telegram_reply(bot, 7900, 7901, ask_address)
            assert notice.status == "open"

            before_lookup = len(messages)
            await telegram_reply(bot, answer_notice_id, 9400, lookup)
            await eventually(lambda: notice_is("open") and executor.calls[-1] == lookup)
            assert len(messages) == before_lookup
            assert any(method == "sendMessage" and payload["reply_to_message_id"] == 9400
                       and payload["text"] == "They used requester@example.test." for method, payload in http.applied)
            msg = SimpleNamespace(id=messages[-1].id + 1, author=owner, content="Four screenshots.",
                                  attachments=[image(i) for i in range(9401, 9405)])
            messages.append(msg)
            _record_waiting_for_team_followup(channel.id, msg)
            await telegram_reply(bot, 7900, 9450, progress)
            await eventually(lambda: notice_is("open") and executor.calls[-1] == progress)
            assert messages[-1].content == "The team is checking your report."
            msg = SimpleNamespace(id=messages[-1].id + 1, author=owner, content="Newest screenshot.", attachments=[image(9461)])
            messages.append(msg)
            _record_waiting_for_team_followup(channel.id, msg)
            assert [item["attachment_id"] for item in state.team_handoff_notice_by_channel[channel.id].followup_attachments] == [9461]
            before_ack = len(messages), sum(method == "sendMessage" for method, _ in http.applied)
            await telegram_reply(bot, 7900, 9470, acknowledgment)
            await eventually(lambda: notice_is("open") and executor.calls[-1] == acknowledgment)
            assert before_ack == (len(messages), sum(method == "sendMessage" for method, _ in http.applied))

            await telegram_reply(bot, answer_notice_id, 9500, ask_screenshot)
            await eventually(lambda: notice_is("awaiting_user"))
            assert messages[-1].content == "Can you share a screenshot of the inbox search?"
            sends_before = sum(method == "sendMessage" for method, _ in http.requests)
            http.held_method = "sendMessage"
            attached = await discord_message(bot, owner, "", attachments=[image(9570)])
            await eventually(http.entered.is_set)
            assert json.loads(path.read_text())["team_handoff_notice"]["status"] == "forwarding_answer"
            await bot.close()
            attached.attachments.clear()
            correction = SimpleNamespace(id=messages[-1].id + 1, author=owner,
                                         content="I removed the image while checking it.", attachments=[])
            messages.append(correction)
            http.release.set()
            await eventually(http.finished.is_set)
            orphan_id = 9000 + len(http.requests)
            orphan_url = f"https://discord.com/channels/2/{channel.id}/{attached.id}"
            orphan_entities = [{"type": "text_link", "url": orphan_url}]
            http.held_method = None
            with patch.object(state, "persist_ticket_state", return_value=True):
                state.clear_ticket_channel_state(channel.id)
            bot = make_bot()
            assert state.hydrate_persisted_ticket_work() == (1, [])
            with patch.object(bot.telegram_handoffs, "_wake_delivery_worker"):
                await telegram_reply(bot, orphan_id, 9600, finish, **{"from": {"id": 901}, "entities": orphan_entities})
                assert not state.team_handoff_notice_by_channel[channel.id].queued_replies
                await telegram_reply(bot, orphan_id, 9600, finish, **{"from": {"id": 900}, "entities": orphan_entities})
                assert [reply.message_id for reply in state.team_handoff_notice_by_channel[channel.id].queued_replies] == [9600]
            await bot.telegram_handoffs._resume_pending_telegram_handoff_replies()
            await eventually(lambda: channel.id not in state.team_handoff_notice_by_channel)
            assert sum(method == "sendMessage" for method, _ in http.requests) == sends_before + 2
            assert len([payload for method, payload in http.requests
                        if method == "sendMessage" and orphan_url in payload["text"]]) == 1
            assert any(method == "sendMessage" and correction.content in payload["text"]
                       and f"/2/{channel.id}/{correction.id}" in payload["text"] for method, payload in http.applied)
            assert any(method == "editMessageText" and f"/2/{channel.id}/{attached.id}" in payload["text"]
                       for method, payload in http.applied)
            assert len([m for m in messages if m.author is bot_user and m.nonce == f"ha:{attached.id}"]) == 1
            assert executor.calls == [lookup, ask_address, lookup, progress, acknowledgment, ask_screenshot, finish]
            assert any(row["content"] == answer.content for row in state.conversation_threads[channel.id])
            assert channel.id in state.stopped_channels
            assert json.loads(path.read_text())["reopenable_handoff"] == 7900

            await reopen(bot, 7900, chat_id=321)
            await reopen(bot, 7899)
            assert channel.id not in state.team_handoff_notice_by_channel
            await discord_message(bot, owner, "I have a separate follow-up.")
            http.held_method = "sendMessage"
            http.entered.clear()
            http.release.clear()
            await asyncio.wait_for(reopen(bot, 7900), timeout=1)
            try:
                await eventually(http.entered.is_set)
                await discord_message(bot, staff, "I’ll look at this in a moment.")
                await asyncio.wait_for(reopen(bot, 7900), timeout=1)
                assert any(method == "answerCallbackQuery" and payload["text"] == "The handoff is already being prepared."
                           for method, payload in http.applied)
                assert not state.team_handoff_notice_by_channel.get(channel.id)
            finally:
                http.release.set()
            await eventually(lambda: notice_is("open"))
            reopened = state.team_handoff_notice_by_channel[channel.id]
            assert reopened.telegram_message_id != 7900 and "I have a separate follow-up." in reopened.message_text
            await reopen(bot, 7900)
            assert state.team_handoff_notice_by_channel[channel.id] is reopened
            assert any(method == "sendMessage" and payload.get("reply_to_message_id") == reopened.telegram_message_id
                       and payload["text"] == "This is the active handoff." for method, payload in http.applied)

            await telegram_reply(bot, reopened.telegram_message_id, 9800, ask_date)
            await eventually(lambda: notice_is("awaiting_user"))
            http.entered.clear()
            http.release.clear()
            serialized = "0x01f8" + "0" * 160
            raw_discord_reply = f"Please check Dec 13. {serialized}"
            await discord_message(bot, owner, raw_discord_reply)
            try:
                await eventually(http.entered.is_set)
                assert serialized not in http.requests[-1][1]["text"]
                await bot.telegram_handoffs._handle_telegram_handoff_update({"callback_query": {
                    "id": "dismiss-during-forwarding", "data": "dismiss_handoff",
                    "message": {"chat": {"id": 123}, "message_id": reopened.telegram_message_id},
                }})
                assert any(method == "answerCallbackQuery" and payload["text"].startswith("Handoff dismissed")
                           for method, payload in http.applied)
            finally:
                http.release.set()
            await eventually(lambda: channel.id not in state.team_handoff_notice_by_channel)
            saved = json.loads(path.read_text())
            assert any(row["content"] == raw_discord_reply for row in saved["history"])
            assert saved["stopped"] and executor.calls[-1] == ask_date
            return {"restored_wait": True, "same_notice": True, "attachment_link": True,
                    "uncertain_send_edited_in_place": True, "later_handoff": True,
                    "dismiss_during_forwarding": True, "staff_lookup_private": True,
                    "progress_kept_open": True, "plain_language_close": True, "split_user_answer_forwarded": True,
                    "recovered_unconfirmed_reply_target": True,
                    "sensitive_excerpt_omitted": True}
        finally:
            await bot.close()
            state.clear_ticket_channel_state(channel.id, delete_persisted=True)


async def verify_handoff_conversation(execute_staff=None):
    """Run one private ticket across restarts, two Telegram anchors and multiple staff turns."""
    import discord

    channel = _FakeDiscordChannel(7740)
    channel.category = SimpleNamespace(id=1)
    channel.guild = SimpleNamespace(id=2)
    channel.name = "ticket-1720"
    owner = SimpleNamespace(id=7741, name="requester", bot=False)
    bot_user = SimpleNamespace(id=7742, name="ySupport", bot=True)
    opener = "I sent a report and would like the team to check whether they received it."
    messages = [SimpleNamespace(id=7800, content=opener, author=owner, attachments=[])]
    events = []
    calls = []
    first_turn = asyncio.Event()
    replayed = False
    close_entered, release_close = asyncio.Event(), asyncio.Event()
    sender = "reporter@example.test"
    lookup = "What email address did the requester send the report from?"
    ask = "Ask the requester which day they sent the report."
    progress = "Tell them we’re checking the inbox for their report."
    finish = "The team confirmed receipt. Tell the requester the report arrived and finish the handoff."
    after_close = "Ask them to send another copy."

    async def history(*, limit, after=None, oldest_first=False):
        rows = [msg for msg in messages if after is None or msg.id > after.id]
        for msg in (rows if oldest_first else rows[::-1])[:limit]:
            yield msg

    async def send(content, **kwargs):
        reference = kwargs.get("reference")
        if reference is not None and (kwargs.get("nonce") or "").startswith("ha:"):
            events.append(("ack", reference.message_id))
            assert not any(
                method == "sendMessage" and f"/{reference.message_id}\"" in payload["text"]
                for method, payload in http.applied
            )
        await _FakeDiscordChannel.send(channel, content, **kwargs)
        msg = SimpleNamespace(id=messages[-1].id + 1, content=content, author=bot_user, attachments=[],
                              nonce=kwargs.get("nonce"), reference=reference)

        async def edit(*, content):
            msg.content = content

        msg.edit = edit
        messages.append(msg)
        return msg

    async def fetch_message(message_id):
        return next(msg for msg in messages if msg.id == message_id)

    channel.history, channel.send, channel.fetch_message = history, send, fetch_message

    class Executor:
        async def execute_turn(self, request, hooks=None):
            if request.turn_source != TELEGRAM_HANDOFF_TURN_SOURCE:
                answer = "I can’t confirm receipt from the ticket."
                return SimpleNamespace(
                    flow_outcome=TicketAgentFlowOutcome(
                        raw_final_reply=answer, conversation_history=[
                            {"role": "user", "content": opener}, {"role": "assistant", "content": answer},
                        ], completed_agent_key=None, requires_human_handoff=True,
                        handoff_reason="Check the report inbox for the requester’s message.",
                    ),
                    updated_job=request.investigation_job,
                )
            text = request.aggregated_text
            if text == lookup and not replayed:
                first_turn.set()
                await asyncio.Future()
            if text == finish:
                close_entered.set()
                await release_close.wait()
            assert text != after_close, "A contributor reply ran after close"
            expected_action, fixture_answer = {
                lookup: ("reply_in_telegram", f"The requester used {sender}."),
                ask: ("ask_user", "Which day did you send the report?"),
                progress: ("update_user", "The team is checking the inbox."),
                finish: ("close", "The team confirmed receipt of your report."),
            }[text]
            if execute_staff:
                result = await execute_staff(request, hooks=hooks)
            else:
                result = SimpleNamespace(
                    flow_outcome=TicketAgentFlowOutcome(
                        raw_final_reply=fixture_answer, conversation_history=[], completed_agent_key=None,
                        requires_human_handoff=False, handoff_reply_action=expected_action,
                        next_staff_action="Check the inbox for the report on that date." if text == ask else None,
                    ),
                    updated_job=request.investigation_job,
                )
            outcome = result.flow_outcome
            calls.append({"staff": text, "action": outcome.handoff_reply_action, "reply": outcome.raw_final_reply})
            assert outcome.handoff_reply_action == expected_action, calls[-1]
            return result

    def make_bot():
        bot = TicketBot(intents=discord.Intents.none())
        bot._connection.user = bot_user
        bot.get_channel = lambda ident: channel if ident == channel.id else None
        bot.investigation_executor = Executor()
        return bot

    async def requester(bot, text):
        msg = SimpleNamespace(id=messages[-1].id + 1, content=text, author=owner, attachments=[],
                              channel=channel, reference=None)
        messages.append(msg)
        await bot.on_message(msg)
        return msg

    async def staff(bot, parent_id, ident, text):
        await bot.telegram_handoffs._handle_telegram_handoff_update({"message": {
            "message_id": ident, "chat": {"id": 123}, "text": text,
            "reply_to_message": {"message_id": parent_id},
        }})

    def notice():
        return state.team_handoff_notice_by_channel.get(channel.id)

    def settled():
        current = notice()
        return current is not None and current.status == "open" and not current.queued_replies and not current.requester_update_ids

    def staff_updates(root):
        return [payload for method, payload in http.applied if method == "sendMessage"
                and payload.get("reply_to_message_id") == root]

    with (
        TelegramHttpFixture(held_method="sendMessage") as http,
        patch.object(config, "CATEGORY_CONTEXT_MAP", {1: "yearn"}),
        patch("ysupport.bot.client.discord.TextChannel", _FakeDiscordChannel),
        patch("ysupport.bot.discord_support_runtime.summarize_handoff_summary", return_value=None),
        patch("ysupport.bot.client._outer_support_boundary_result",
              return_value={"classification": "yearn_support", "tripwire_triggered": False}),
    ):
        bot = make_bot()
        try:
            state.remember_ticket_owner_user_id(channel.id, owner.id)
            state.pending_messages[channel.id] = opener
            with patch.object(bot.telegram_handoffs, "_wake_delivery_worker"):
                await asyncio.wait_for(bot.process_ticket_message(
                    channel.id, state.BotRunContext(channel.id, project_context="yearn"), skip_debounce=True,
                ), timeout=3)
            assert "I’ll ask" in channel.sent_messages[0] and not http.requests
            assert notice().status == "opening"
            # Persist the shape left by an interrupted Discord task before its final queue transfer.
            email = SimpleNamespace(id=messages[-1].id + 1, content=f"I sent the report from {sender}.",
                                    author=owner, attachments=[])
            messages.append(email)
            state.pending_messages[channel.id] = email.content
            state.pending_ticket_sources[channel.id] = [state.TicketInputSource(email.id, email.content, [])]
            assert state.persist_ticket_state(channel.id)
            await bot.close()
            with patch.object(state, "persist_ticket_state", return_value=True):
                state.clear_ticket_channel_state(channel.id)
            bot = make_bot()
            assert state.hydrate_persisted_ticket_work() == (1, [])
            bot.telegram_handoffs._wake_delivery_worker()
            await eventually(http.entered.is_set)
            assert not http.applied and notice().status == "opening_uncertain"
            await requester(bot, "Thanks!")
            detail = await requester(bot, "The subject was Beacon test report.")
            assert notice().requester_update_ids == [email.id, detail.id]
            assert channel.id not in state.pending_ticket_sources
            http.held_method = None
            http.release.set()
            await eventually(settled)
            root = notice().telegram_message_id
            older, newer = notice().followup_telegram_ids
            updates = staff_updates(root)
            assert len(updates) == 2 and sender in updates[0]["text"] and "Beacon test report" in updates[1]["text"]
            assert ("ack", email.id) in events and ("ack", detail.id) in events

            await staff(bot, root, 10100, lookup)
            await asyncio.wait_for(first_turn.wait(), timeout=3)
            await staff(bot, older, 10101, ask)
            await staff(bot, newer, 10101, ask)
            path = state._TICKET_STATE_DIR / f"{channel.id}.json"
            saved = json.loads(path.read_text())["team_handoff_notice"]
            assert saved["status"] == "pending_delivery" and saved["telegram_reply_id"] == 10100
            assert [row["message_id"] for row in saved["queued_replies"]] == [10101]

            await bot.close()
            with patch.object(state, "persist_ticket_state", return_value=True):
                state.clear_ticket_channel_state(channel.id)
            bot = make_bot()
            assert state.hydrate_persisted_ticket_work() == (1, [])
            replayed = True
            bot.telegram_handoffs._wake_delivery_worker()
            await eventually(lambda: len(calls) == 2 and notice().status == "awaiting_user", timeout=95 if execute_staff else 5)
            assert [call["staff"] for call in calls] == [lookup, ask]
            assert sender in calls[0]["reply"]
            assert any(method == "sendMessage" and payload.get("reply_to_message_id") == 10100
                       and sender in payload["text"] for method, payload in http.applied)
            assert all(sender not in text for text in channel.sent_messages)
            assert "?" in channel.sent_messages[-1] and any(word in channel.sent_messages[-1].lower()
                                                               for word in ("day", "date", "when"))

            answered = await requester(bot, "I sent it on December 13.")
            await eventually(settled)
            assert f"/2/{channel.id}/{answered.id}" in staff_updates(root)[-1]["text"]
            assert "December 13" in staff_updates(root)[-1]["text"] and ("ack", answered.id) in events
            most_recent = notice().followup_telegram_ids[-1]

            await staff(bot, older, 10102, progress)
            await eventually(lambda: len(calls) == 3 and settled(), timeout=65 if execute_staff else 5)
            await staff(bot, most_recent, 10103, finish)
            await asyncio.wait_for(close_entered.wait(), timeout=4)
            await staff(bot, root, 10104, after_close)
            http.held_method = "editMessageText"
            http.held_text = handoff.build_closed_handoff_notice(notice().message_text)
            http.entered.clear()
            http.release.clear()
            release_close.set()
            await eventually(http.entered.is_set, timeout=65 if execute_staff else 5)
            await staff(bot, older, 10105, after_close)
            http.held_method = None
            http.release.set()
            await eventually(lambda: notice() is None, timeout=65 if execute_staff else 5)
            assert len(calls) == 4 and channel.id in state.stopped_channels
            assert {payload.get("reply_to_message_id") for method, payload in http.applied
                    if method == "sendMessage" and "handoff is closed" in payload["text"]} == {10104, 10105}

            await bot.telegram_handoffs._handle_telegram_handoff_update({"callback_query": {
                "data": f"reopen_ticket:{channel.id}", "id": "round-two",
                "message": {"chat": {"id": 123}, "message_id": root},
            }})
            await eventually(settled)
            assert notice().telegram_message_id != root
            await staff(bot, most_recent, 10106, after_close)
            assert not notice().queued_replies and len(calls) == 4
            return {"discord_first": True, "opening_restored": True, "unsolicited_updates": len(updates), "queue_restored": True,
                    "private_lookup": True, "close_drain": True, "reopen": True, "staff_turns": calls}
        finally:
            http.release.set()
            release_close.set()
            await bot.close()
            state.clear_ticket_channel_state(channel.id, delete_persisted=True)


async def verify_handoff_restart_catchup():
    import discord

    channel = _FakeDiscordChannel(7780)
    channel.category = SimpleNamespace(id=1)
    channel.guild = SimpleNamespace(id=2)
    channel.name = "ticket-1721"
    owner = SimpleNamespace(id=7781, name="requester", bot=False)
    staff = SimpleNamespace(id=7782, name="staff", bot=False)
    bot_user = SimpleNamespace(id=7783, name="ySupport", bot=True)
    messages = [
        SimpleNamespace(id=8010, author=owner, content="Already sent to Telegram.", attachments=[]),
        SimpleNamespace(id=8011, author=owner, content="The sender was reporter@example.test.", attachments=[]),
        SimpleNamespace(id=8012, author=staff, content="I’ll read the ticket.", attachments=[]),
        SimpleNamespace(id=8013, author=owner, content="Thanks!", attachments=[]),
    ]
    for ident in range(8014, 8019):
        screenshot = SimpleNamespace(
            id=ident, filename=f"{ident}.png", url=f"https://cdn.discordapp.com/attachments/1/2/{ident}.png",
            content_type="image/png", size=5,
        )
        messages.append(SimpleNamespace(id=ident, author=owner, content="", attachments=[screenshot]))
    history_entered, release_history = asyncio.Event(), asyncio.Event()

    async def history(*, limit, after=None, oldest_first=False):
        rows = [msg for msg in messages if after is None or msg.id > after.id]
        if after is not None and after.id == 8010:
            history_entered.set()
            await release_history.wait()
        for msg in (rows if oldest_first else rows[::-1])[:limit]:
            yield msg

    async def send(content, **kwargs):
        reference = kwargs.get("reference")
        assert reference is not None
        assert not any(
            method == "sendMessage" and f"/{reference.message_id}\"" in payload["text"]
            for method, payload in http.applied
        )
        msg = SimpleNamespace(id=messages[-1].id + 1, content=content, author=bot_user, attachments=[],
                              nonce=kwargs.get("nonce"), reference=reference)
        messages.append(msg)
        return msg

    async def fetch_message(message_id):
        return next(msg for msg in messages if msg.id == message_id)

    async def poll():
        await asyncio.Future()

    channel.history, channel.send, channel.fetch_message = history, send, fetch_message

    executor = FakeInvestigationExecutor(result=SimpleNamespace(
        flow_outcome=TicketAgentFlowOutcome(
            raw_final_reply="", conversation_history=[], completed_agent_key=None,
            requires_human_handoff=False, handoff_reply_action="no_update",
        ),
        updated_job=state.TicketInvestigationJob(channel_id=channel.id),
    ))

    def make_bot():
        bot = TicketBot(intents=discord.Intents.none())
        bot._connection.user = bot_user
        bot.investigation_executor = executor
        bot.get_channel = lambda ident: channel if ident == channel.id else None
        bot.telegram_handoffs._telegram_handoff_reply_loop = poll
        return bot

    def forget_memory():
        with patch.object(state, "persist_ticket_state", return_value=True):
            state.clear_ticket_channel_state(channel.id)

    def followups():
        return [payload for method, payload in http.applied if method == "sendMessage"
                and payload.get("reply_to_message_id") == 7910]

    with (
        TelegramHttpFixture(held_method=None) as http,
        patch.object(config, "CATEGORY_CONTEXT_MAP", {1: "yearn"}),
        patch("ysupport.bot.client.discord.TextChannel", _FakeDiscordChannel),
    ):
        bot = make_bot()
        try:
            state.remember_ticket_owner_user_id(channel.id, owner.id)
            state.mark_ticket_channel_stopped(channel.id, reason="staff_takeover")
            state.remember_team_handoff_notice(channel.id, state.TeamHandoffNotice(
                "123", 7910, "Review the report", message_text="Check ticket", relayed_requester_id=8010,
                status="pending_delivery", telegram_reply_id=7930, pending_reply_text="Thanks, I’ll take a look.",
            ))
            forget_memory()

            live = SimpleNamespace(id=8019, author=owner, content="The subject was Beacon test.",
                                   attachments=[], channel=channel, reference=None)
            messages.append(live)
            await bot.on_message(live)
            await asyncio.wait_for(history_entered.wait(), timeout=2)
            assert not followups(), "A newer live message overtook the restart recovery"
            messages.append(SimpleNamespace(id=8020, author=owner, content="The first email bounced.", attachments=[]))
            await bot.on_connect()
            assert bot.telegram_handoffs.start()
            release_history.set()
            await eventually(lambda: len(followups()) == 8 and len(executor.calls) == 1
                             and state.team_handoff_notice_by_channel[channel.id].status == "open")
            assert "reporter@example.test" in followups()[0]["text"] and "Beacon test" in followups()[-2]["text"]
            assert "The first email bounced." in followups()[-1]["text"]
            assert state.team_handoff_notice_by_channel[channel.id].requester_history_after_id >= 8020
            assert [msg.reference.message_id for msg in messages if msg.author is bot_user] == [8011, *range(8014, 8021)]
            await bot.close()

            forget_memory()
            bot = make_bot()
            assert state.hydrate_persisted_ticket_work() == (1, [])
            with patch.object(bot.telegram_handoffs, "_wake_delivery_worker"):
                assert bot.telegram_handoffs.start()
            await bot.telegram_handoffs._resume_pending_telegram_handoff_replies()
            assert len(followups()) == 8 and len(executor.calls) == 1

            missed = SimpleNamespace(id=messages[-1].id + 1, author=owner,
                                     content="The report included the first attachment.", attachments=[])
            live = SimpleNamespace(id=missed.id + 1, author=owner, content="I have the receipt now.",
                                   attachments=[], channel=channel, reference=None)
            messages.extend([missed, live])
            await bot.on_connect()
            await bot.on_message(live)
            await eventually(lambda: len(followups()) == 10)
            assert missed.content in followups()[-2]["text"] and live.content in followups()[-1]["text"]
            return {"offline_update_recovered": True, "live_update_ordered": True,
                    "recovered_screenshots_relayed_before_staff_draft": 5, "overlapping_connect_rechecked_history": True,
                    "no_duplicate_after_second_restart": True, "reconnected_before_ready": True}
        finally:
            release_history.set()
            await bot.close()
            state.clear_ticket_channel_state(channel.id, delete_persisted=True)


async def verify_legacy_dismissed_handoff():
    import discord

    channel = _FakeDiscordChannel(7790)
    channel.category = SimpleNamespace(id=1)
    channel.guild = SimpleNamespace(id=2)
    channel.name = "ticket-1722"
    channel.history_messages.append(SimpleNamespace(
        id=8050, author=SimpleNamespace(id=7791, bot=False), content="Please review this report.", attachments=[],
    ))
    bot = TicketBot(intents=discord.Intents.none())
    bot.get_channel = lambda ident: channel if ident == channel.id else None

    async def reply(*, sender=900, notice_id=7940, guild_id=2, chat_id=123):
        await bot.telegram_handoffs._handle_telegram_handoff_update({"message": {
            "message_id": 7950, "chat": {"id": chat_id}, "text": "Can we reopen this?",
            "reply_to_message": {
                "message_id": notice_id, "from": {"id": sender, "is_bot": True},
                "text": "#ticket-1722\n\nDismissed. Telegram replies are closed. Continue in Discord.",
                "entities": [{"type": "text_link", "url": f"https://discord.com/channels/{guild_id}/{channel.id}"}],
            },
        }})

    with (
        TelegramHttpFixture(held_method=None) as http,
        patch.object(config, "TELEGRAM_BOT_TOKEN", "900:fixture"),
        patch.object(config, "CATEGORY_CONTEXT_MAP", {1: "yearn"}),
        patch("ysupport.bot.discord_support_runtime.summarize_handoff_summary", return_value=None),
    ):
        try:
            state.remember_ticket_owner_user_id(channel.id, channel.history_messages[0].author.id)
            state.mark_ticket_channel_stopped(channel.id, reason="manual_stop")
            await reply()
            state.mark_ticket_channel_stopped(channel.id, reason="staff_takeover")
            await reply(sender=901)
            await reply(guild_id=3)
            await reply(chat_id=456)
            assert not http.requests and channel.id not in state.reopenable_handoff_by_channel

            await reply()
            markup, = [payload for method, payload in http.applied if method == "editMessageReplyMarkup"]
            assert markup == {
                "chat_id": "123", "message_id": 7940,
                "reply_markup": {"inline_keyboard": [[{"text": "Reopen", "callback_data": f"reopen_ticket:{channel.id}"}]]},
            }
            path = state._TICKET_STATE_DIR / f"{channel.id}.json"
            assert json.loads(path.read_text())["reopenable_handoff"] == 7940
            assert channel.id not in state.team_handoff_notice_by_channel and not channel.sent_messages
            await reply(notice_id=7930)
            assert len(http.requests) == 1

            await bot.telegram_handoffs._handle_telegram_handoff_update({"callback_query": {
                "id": "legacy-reopen", "data": f"reopen_ticket:{channel.id}",
                "message": {"chat": {"id": 123}, "message_id": 7940},
            }})
            await eventually(lambda: channel.id in state.team_handoff_notice_by_channel
                             and state.team_handoff_notice_by_channel[channel.id].status == "open")
            active = state.team_handoff_notice_by_channel[channel.id]
            assert active.telegram_message_id != 7940 and "Please review this report." in active.message_text
            assert active.requester_history_after_id == 8050 and channel.id in state.stopped_channels
            assert not channel.sent_messages
            return {"legacy_button_restored": True, "verified_origin": True, "fresh_handoff": True, "staff_ownership_preserved": True}
        finally:
            await bot.close()
            state.clear_ticket_channel_state(channel.id, delete_persisted=True)


async def verify_ordinary_staff_path(*, summon):
    import discord

    channel = _FakeDiscordChannel(7690)
    channel.category = SimpleNamespace(id=1)
    owner = SimpleNamespace(id=7691, bot=False)
    staff = SimpleNamespace(id=7692, bot=False, name="staff", guild_permissions=SimpleNamespace(administrator=True))
    current = {"role": "user", "content": "Corrected details in Discord."}
    channel.history_messages.append(SimpleNamespace(id=7693, author=owner, content=current["content"], attachments=[]))
    state.remember_ticket_owner_user_id(channel.id, owner.id)
    state.conversation_threads[channel.id] = [{"role": "user", "content": "Earlier details."}]
    if not summon:
        state.pending_messages[channel.id] = "Queued follow-up."
        state.pending_attachments_by_channel[channel.id] = [{"filename": "pending.png"}]
        state.get_or_create_ticket_investigation_job(channel.id).remember_wallet("0x" + "11" * 20)
    bot = TicketBot(intents=discord.Intents.none())
    executor = FakeInvestigationExecutor(result=SimpleNamespace(flow_outcome=TicketAgentFlowOutcome(
        raw_final_reply="Updated reply.", conversation_history=[current, {"role": "assistant", "content": "Updated reply."}],
        completed_agent_key=None, requires_human_handoff=False), updated_job=state.TicketInvestigationJob(channel.id)))
    bot.investigation_executor = executor
    command = SimpleNamespace(id=7694, channel=channel, author=staff, attachments=[], reference=None,
                              content="y: Check the details." if summon else "I will take over.")
    try:
        with patch.object(config, "CATEGORY_CONTEXT_MAP", {1: "yearn"}), patch(
                "ysupport.bot.client.discord.TextChannel", _FakeDiscordChannel):
            await bot.on_message(command)
            if summon:
                await state.pending_tasks[channel.id]
        saved = json.loads((state._TICKET_STATE_DIR / f"{channel.id}.json").read_text())
        if summon:
            assert saved["history"] == executor.result.flow_outcome.conversation_history, saved["history"]
            assert executor.calls[0]["request"].current_history == [current]
        else:
            assert saved["stop_reason"] == "manual_stop" and not saved["history"], saved
            assert saved["pending_ticket_input"] is None and saved["investigation_job"] is None
        return {"ordinary_behavior_preserved": True}
    finally:
        await bot.close()
        state.clear_ticket_channel_state(channel.id, delete_persisted=True)


async def main(artifact):
    report = {"ok": False, "recorded_at_utc": datetime.now(timezone.utc).isoformat(), "scenarios": {}}
    for status, fail, stop in (("pending_delivery", False, False), ("pending_delivery", True, False),
                              ("delivered_pending_close", False, False), ("pending_delivery", False, True),
                              ("dismissed_pending_edit", False, False)):
        name = status + ("_http_error" if fail else "_stop" if stop else "")
        try:
            report["scenarios"][name] = {"ok": True, **await verify_terminal_notice(status=status, fail=fail, stop=stop)}
        except Exception as exc:
            report["scenarios"][name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    try:
        report["scenarios"]["polling"] = {"ok": True, **await verify_polling_cancellation()}
    except Exception as exc:
        report["scenarios"]["polling"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    try:
        report["scenarios"]["requested_info_roundtrip"] = {"ok": True, **await verify_requested_info_roundtrip()}
    except Exception as exc:
        report["scenarios"]["requested_info_roundtrip"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    try:
        report["scenarios"]["private_handoff_conversation"] = {"ok": True, **await verify_handoff_conversation()}
    except Exception as exc:
        report["scenarios"]["private_handoff_conversation"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    for name, scenario in (
        ("handoff_restart_catchup", verify_handoff_restart_catchup),
        ("legacy_dismissed_handoff", verify_legacy_dismissed_handoff),
    ):
        try:
            report["scenarios"][name] = {"ok": True, **await scenario()}
        except Exception as exc:
            report["scenarios"][name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    for name, summon in (("ordinary_staff_takeover", False), ("ordinary_staff_summon", True)):
        try:
            report["scenarios"][name] = {"ok": True, **await verify_ordinary_staff_path(summon=summon)}
        except Exception as exc:
            report["scenarios"][name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    for mode in ("freshness", "restart", "ambiguous", "keeps_changing", "gateway_ahead", "gateway_masked",
                 "gateway_masked_legacy",
                 "deleted_before_draft", "review_notice_retry", "close_notice_retry",
                 "ambiguous_notice_retry", "recovery_gateway_ahead", "notice_deleted",
                 "deleted_user_message", "stale_session", "assistant_revision",
                 "bounded_history", "bounded_recovery", "late_image", "native_context", "staff_owner",
                 "history_collision", "late_image_summon", "late_image_reference", "late_image_text_reference",
                 "staff_ack", "first_staff_ack",
                 "image_refresh_timeout", "image_refresh_deleted", "text_only_summon",
                 "older_recorded_input", "older_recorded_edited", "older_recorded_deleted", "recorded_image_priority",
                 "older_recorded_image_missing", "older_summon_reference", "staff_owner_summon", "summon_reference_timeout",
                 "second_handoff_edited", "image_without_mime", "reconcile_timeout", "late_gateway_duplicate", "linked_old_image"):
        name = f"private_{mode}"
        try:
            report["scenarios"][name] = {"ok": True, **await verify_private_ticket_update(mode)}
        except Exception as exc:
            report["scenarios"][name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    for name, options in (
        ("public_notice", {}),
        ("public_summary_http_error", {"summary_failure": "http"}),
        ("public_missing_metadata_and_invalid_summary", {"metadata": False, "summary_failure": "invalid"}),
        ("ticket_notice", {"public": False}),
    ):
        try:
            report["scenarios"][name] = {"ok": True, **await verify_handoff_presentation(**options)}
        except Exception as exc:
            report["scenarios"][name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    report["ok"] = all(item["ok"] for item in report["scenarios"].values())
    report["source_sha256"] = {name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in (
        'ysupport/integrations/handoff.py', 'ysupport/bot/telegram_handoff_controller.py',
        'ysupport/bot/discord_support_runtime.py', 'ysupport/bot/client.py',
        'ysupport/execution/ysupport_codex_instructions.md', 'ysupport/bot/ticket_channel_lifecycle.py',
        'ysupport/bot/state.py', 'ysupport/bot/utils.py', "tests/telegram_http_e2e.py")}
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_text(json.dumps(report, indent=2) + "\n")
    artifact.chmod(0o600)
    print(json.dumps(report["scenarios"], indent=2))
    return int(not report["ok"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, default=Path(".cache/verification/telegram-http-e2e.json"))
    raise SystemExit(asyncio.run(main(parser.parse_args().artifact)))
