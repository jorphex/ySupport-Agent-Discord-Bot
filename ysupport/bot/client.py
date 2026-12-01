import asyncio
from collections.abc import AsyncIterator
from contextlib import suppress
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from hashlib import sha256
import importlib
import logging
from operator import gt, lt
import re
import time
from datetime import datetime, timezone, timedelta
from typing import Any, List, Literal
from weakref import WeakValueDictionary

import discord
from dotenv import load_dotenv

from agents import (
    TResponseInputItem,
    set_default_openai_key,
)

from ysupport import config, stats
from ysupport.bot.bot_behavior import BUSINESS_INQUIRY_REDIRECT_MESSAGE
from ysupport.bot.discord_support_runtime import (
    _attachment_identity,
    _DiscordProgressReporter,
    _attachment_payloads_from_message,
    _boundary_reply_from_output,
    _build_public_run_context,
    _build_staff_summon_history,
    _build_ticket_run_context,
    _classify_ticket_message_action,
    _detect_ticket_owner_user_id,
    _dedupe_attachment_payloads,
    _discard_pending_ticket_payload,
    _execute_ticket_turn,
    _handoff_delivery_failure_reply,
    _message_text_for_turn,
    _normalize_staff_summon_prompt,
    _notify_handoff,
    _public_workflow_name,
    _queue_ticket_source,
    _record_waiting_for_team_followup,
    _refresh_discord_attachment_urls,
    _remember_sent_handoff_notice,
    _restore_active_ticket_payload,
    _retire_uncommitted_ticket_payload,
    _run_internal_instruction_turn,
    _should_ack_waiting_for_team,
    _should_stop_for_boundary_output,
    _send_ticket_handoff_notice,
    _set_pending_ticket_sources,
    _ticket_debounce_seconds,
    _ticket_input_source,
    _ticket_source_payload,
    _ticket_workflow_name,
    _waiting_for_team_reply,
)
from ysupport.integrations.handoff import (
    build_user_handoff_reply,
    strip_handoff_placeholder,
)
from ysupport.bot.state import (
    active_ticket_executor_tasks,
    active_ticket_payloads,
    apply_initial_button_intent,
    complete_business_redirect,
    uncommitted_ticket_payloads,
    BotRunContext,
    PendingBusinessRedirect,
    PublicConversation,
    TicketInvestigationJob,
    TicketInputSource,
    InvestigationEvidence,
    channels_awaiting_initial_button_press,
    channel_intent_after_button,
    bug_report_debounce_channels,
    claim_initial_ticket_input,
    clear_public_conversation,
    conversation_threads,
    deferred_ticket_reply_input_ids,
    get_or_create_ticket_investigation_job,
    has_team_handoff_context,
    history_discord_offsets_by_channel,
    hydrate_public_conversation,
    hydrate_ticket_state,
    hydrate_persisted_ticket_work,
    initial_ticket_message_ids,
    initial_ticket_prompt_by_channel,
    is_ticket_waiting_for_team,
    last_bot_reply_ts_by_channel,
    mark_ticket_channel_stopped,
    pending_business_redirects,
    pending_messages,
    pending_attachments_by_channel,
    pending_ticket_sources,
    pending_tasks,
    persist_public_conversation,
    persist_ticket_state,
    prune_expired_public_conversations,
    public_conversations,
    remember_ticket_owner_user_id,
    remember_team_handoff_followup,
    save_business_redirect,
    replace_ticket_history,
    restored_initial_ticket_message_ids,
    retained_handoff_attachments,
    reset_ticket_channel_for_terminal_reply,
    reset_public_codex_session,
    reset_ticket_codex_session,
    stop_ticket_channel,
    stop_reasons_by_channel,
    stopped_channels,
    team_handoff_notice_by_channel,
    ticket_owner_user_id_by_channel,
)
from ysupport.bot.support_boundary import evaluate_support_boundary as _outer_support_boundary_result
from ysupport.bot.ticket_intake import TicketIntakeState, prepare_ticket_turn_input
from ysupport.bot.ticket_channel_lifecycle import (
    clear_deleted_ticket_channel,
    initialize_ticket_channel,
    send_initial_ticket_welcome,
)
from ysupport.bot.telegram_handoff_controller import TelegramHandoffController
from ysupport.execution.json_endpoint import (
    build_ticket_execution_json_endpoint,
    JsonEndpointTicketExecutionTransport,
    prune_codex_support_sessions,
)
from ysupport.execution.codex_support_attachments import attachment_is_image
from ysupport.execution.contracts import PRIVATE_TICKET_CONTEXT_LIMIT, TicketTurnRequest
from ysupport.execution.context import (
    build_contextual_hints,
    merge_explicit_evidence,
)
from ysupport.execution.steering import TicketSteeringInbox
from ysupport.execution.executor import (
    TicketExecutionHooks,
    TransportTicketInvestigationExecutor,
)
from ysupport.bot.views import (
    InitialInquiryView,
    is_ticket_support_staff,
    StopBotView,
    take_over_ticket_for_staff,
)
from ysupport.bot.utils import send_long_message


set_default_openai_key(config.OPENAI_API_KEY)

# Logging
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(name)s - %(message)s')
logging.getLogger("httpx").setLevel(logging.WARNING)


# Flag-only redirect records predate the saved text. The original wording had one configurable channel mention.
_LEGACY_BUSINESS_REDIRECT_DIGEST = "8d99bfc321fd74ed563ed8ed646678f9ffb7100383e9c3a1d6eeed34ceaa881b"
_DISCORD_HISTORY_PAGE_SIZE = 100


def _matches_legacy_business_redirect(text: str) -> bool:
    normalized = re.sub(r"<#\d+>", "<#>", text)
    return sha256(normalized.encode("utf-8")).hexdigest() == _LEGACY_BUSINESS_REDIRECT_DIGEST


@dataclass
class _TicketDraft:
    task: asyncio.Task | None
    sources: list[TicketInputSource]
    job: TicketInvestigationJob
    previous_evidence: InvestigationEvidence
    previous_intake: TicketIntakeState
    revised: bool = False

    def restore_intake(self, channel_id: int) -> None:
        self.job.evidence = self.previous_evidence
        self.previous_intake.apply(channel_id)


@dataclass
class _InitialTicketRead:
    owner_id: int
    sources: dict[int, TicketInputSource] = field(default_factory=dict)
    revisions: list[tuple[set[int], discord.RawMessageUpdateEvent | None]] = field(default_factory=list)


@dataclass(frozen=True)
class _InitialTicketHistory:
    owner_sources: dict[int, TicketInputSource]
    messages_read: int
    staff_took_over: bool
    redirect_delivered: bool


class _EmptyTicketHistoryContinuation(PermissionError):
    pass


async def _iter_initial_ticket_history(
    channel: discord.TextChannel, *, oldest_first: bool,
) -> AsyncIterator[discord.Message]:
    is_after_boundary = gt if oldest_first else lt
    before = after = None
    last_message_id = None
    while True:
        page = [
            message async for message in channel.history(
                oldest_first=oldest_first, limit=_DISCORD_HISTORY_PAGE_SIZE, before=before, after=after,
            )
        ]
        if last_message_id is not None and not page:
            raise _EmptyTicketHistoryContinuation("Discord returned an empty ticket history continuation.")
        for message in page:
            if last_message_id is None or is_after_boundary(message.id, last_message_id):
                yield message
        if len(page) < _DISCORD_HISTORY_PAGE_SIZE:
            return
        if last_message_id is not None and not is_after_boundary(page[-1].id, last_message_id):
            raise OSError("Discord ticket history did not advance.")
        last_message_id = page[-1].id
        # Include two previously read messages in the next request. The page can
        # prove access even at the end of history if one of them was deleted.
        cursor = discord.Object(id=page[-3].id)
        before, after = (None, cursor) if oldest_first else (cursor, None)


async def _verify_ticket_message_deleted(channel: discord.TextChannel, message_id: int) -> None:
    try:
        await channel.fetch_message(message_id)
    except discord.NotFound as exc:
        if exc.code != 10008:  # Unknown Message
            raise
    else:
        raise OSError("Discord history omitted a saved ticket message.")


class TicketBot(discord.Client):
    def __init__(self, *, intents: discord.Intents, **options):
        super().__init__(intents=intents, **options)
        self._ticket_steering: dict[int, tuple[asyncio.Task, TicketSteeringInbox]] = {}
        self._ticket_drafts: dict[int, _TicketDraft] = {}
        self._opening_ticket_channels: set[int] = set()
        self._initial_ticket_reads: dict[int, _InitialTicketRead] = {}
        self._state_cleanup_task: asyncio.Task[None] | None = None
        self._public_turn_locks: WeakValueDictionary[int, asyncio.Lock] = WeakValueDictionary()
        self.investigation_json_endpoint = build_ticket_execution_json_endpoint()
        self.investigation_transport = JsonEndpointTicketExecutionTransport(
            self.investigation_json_endpoint
        )
        self.investigation_executor = TransportTicketInvestigationExecutor(
            self.investigation_transport
        )
        self.telegram_handoffs = TelegramHandoffController(self)
        logging.info(
            "Ticket execution runtime configured: %s",
            config.ticket_execution_runtime_summary(),
        )
        for warning in config.ticket_execution_runtime_warnings():
            logging.warning("Ticket execution rollout warning: %s", warning)

    async def setup_hook(self) -> None:
        self.add_view(InitialInquiryView())
        self.add_view(StopBotView())

    async def on_ready(self):
        logging.info(f"Logged in as {self.user} (ID: {self.user.id})")
        logging.info(f"Monitoring Yearn Ticket Category ID: {config.YEARN_TICKET_CATEGORY_ID}")
        logging.info(f"Support User ID for triggers: {config.PUBLIC_TRIGGER_USER_IDS}")
        logging.info(f"Yearn Public Trigger: '{config.YEARN_PUBLIC_TRIGGER_CHAR}'")
        hydrated_handoffs, queued_channels = hydrate_persisted_ticket_work()
        logging.info(
            "Hydrated %s persisted Telegram handoff state(s) before polling.",
            hydrated_handoffs,
        )
        self._resume_initial_ticket_turns(queued_channels)
        telegram_started = self.telegram_handoffs.start()
        if self._state_cleanup_task is None or self._state_cleanup_task.done():
            self._state_cleanup_task = asyncio.create_task(
                self._state_cleanup_loop()
            )
        logging.info("Telegram handoff reply loop initialized: %s", telegram_started)

    def _resume_initial_ticket_turns(self, channel_ids: list[int]) -> None:
        for channel_id in channel_ids:
            category_id = self._ticket_category_id(channel_id)
            if (
                category_id is None
                or channel_id in stopped_channels
                or channel_id in channels_awaiting_initial_button_press
                or channel_id in team_handoff_notice_by_channel
                or is_ticket_waiting_for_team(channel_id)
                or not pending_messages.get(channel_id)
            ):
                continue
            task = pending_tasks.get(channel_id)
            if task is not None and not task.done():
                continue
            owner_id = ticket_owner_user_id_by_channel.get(channel_id)
            intent = channel_intent_after_button.get(channel_id)
            if owner_id is not None and intent is not None:
                self._start_initial_ticket_turn(channel_id, category_id, owner_id, intent)

    def _ticket_category_id(self, channel_id: int) -> int | None:
        channel = self.get_channel(channel_id)
        if not isinstance(channel, discord.TextChannel) or (category := channel.category) is None:
            return None
        return category.id if category.id in config.CATEGORY_CONTEXT_MAP else None

    @staticmethod
    def _can_read_ticket_history(channel: discord.TextChannel) -> bool:
        member = channel.guild.me
        return member is not None and channel.permissions_for(member).read_message_history

    def _start_initial_ticket_turn(self, channel_id: int, category_id: int, owner_id: int, intent: str) -> None:
        run_context = _build_ticket_run_context(
            channel_id=channel_id, category_id=category_id,
            conversation_owner_id=owner_id, initial_button_intent=intent,
        )
        pending_tasks[channel_id] = asyncio.create_task(self.process_ticket_message(channel_id, run_context))

    async def _read_initial_ticket_history(
        self, channel: discord.TextChannel, owner_id: int,
        *, oldest_first: bool = False, owner_context_limit: int | None = None, first_owner_message_id: int = 0,
        redirect: PendingBusinessRedirect | None = None,
    ) -> _InitialTicketHistory:
        bot_user_id = getattr(self.user, "id", None)
        if redirect is not None and bot_user_id is None:
            raise PermissionError("Cannot verify the business redirect in Discord.")
        redirect_texts = {redirect.text, *redirect.earlier_texts} if redirect is not None else set()
        match_legacy_redirect = None in redirect_texts

        async def scan() -> _InitialTicketHistory:
            sources: dict[int, TicketInputSource] = {}
            resolved_members: dict[int, discord.abc.User] = {}
            redirect_delivered = False
            position = 0
            async for message in _iter_initial_ticket_history(channel, oldest_first=oldest_first):
                position += 1
                author = message.author
                if redirect is not None and author.id == bot_user_id:
                    if not redirect_delivered:
                        redirect_delivered = (
                            message.content in redirect_texts
                            or (match_legacy_redirect and _matches_legacy_business_redirect(message.content))
                        )
                    continue
                if author.bot:
                    continue
                if author.id == owner_id:
                    if message.id >= first_owner_message_id and (
                        owner_context_limit is None or position <= owner_context_limit
                    ):
                        sources[message.id] = _ticket_input_source(message)
                    continue
                if isinstance(author, discord.User):
                    if author.id not in resolved_members:
                        try:
                            resolved_members[author.id] = await channel.guild.fetch_member(author.id)
                        except discord.NotFound:
                            resolved_members[author.id] = author
                    author = resolved_members[author.id]
                if _classify_ticket_message_action(
                    author=author, content=message.content, ticket_owner_user_id=owner_id, stopped=False,
                ) == "staff_takeover":
                    return _InitialTicketHistory(
                        sources, position, staff_took_over=True, redirect_delivered=redirect_delivered,
                    )
            return _InitialTicketHistory(sources, position, staff_took_over=False, redirect_delivered=redirect_delivered)

        try:
            return await scan()
        except _EmptyTicketHistoryContinuation:
            # Deletion can remove both overlap messages. Restart once with
            # fresh sources and delivery evidence from the channel.
            return await scan()

    async def _reconcile_restored_initial_input(
        self, channel_id: int, run_context: BotRunContext, saved_ids: set[int],
    ) -> bool:
        channel = self.get_channel(channel_id)
        if not isinstance(channel, discord.TextChannel) or self._ticket_category_id(channel_id) != run_context.category_id:
            return False
        if not self._can_read_ticket_history(channel):
            logging.warning("Cannot read Discord history for recovered ticket %s.", channel_id)
            return False
        owner_id = run_context.conversation_owner_id
        if owner_id is None:
            return False
        read_history = partial(
            self._read_initial_ticket_history, channel, owner_id,
            oldest_first=True, first_owner_message_id=min(saved_ids),
        )
        read = _InitialTicketRead(owner_id)
        self._initial_ticket_reads[channel_id] = read
        try:
            history = await read_history()
            if not history.staff_took_over:
                for message_id in sorted(saved_ids - history.owner_sources.keys()):
                    await _verify_ticket_message_deleted(channel, message_id)
            if not history.messages_read:
                # The list endpoint can return no messages during access loss.
                # Read again after the individual lookups confirm access.
                history = await read_history()
                if not history.messages_read:
                    metadata = await self.http.get_channel(channel_id)
                    has_live_input = any(
                        source.text and source.message_id not in saved_ids
                        for source in pending_ticket_sources.get(channel_id, ())
                    )
                    # Preserve the distinction between an explicit null ID and
                    # an omitted field in Discord's channel response.
                    if metadata.get("last_message_id", ...) is not None or has_live_input:
                        history = await read_history()
                        if not history.messages_read:
                            raise PermissionError("Could not verify empty Discord ticket history.")
                for message_id in saved_ids:
                    history.owner_sources.pop(message_id, None)
        except (discord.HTTPException, discord.RateLimited, asyncio.TimeoutError, OSError):
            logging.warning("Could not reconcile recovered ticket %s with Discord.", channel_id, exc_info=True)
            return False
        finally:
            self._initial_ticket_reads.pop(channel_id, None)

        if (
            pending_tasks.get(channel_id) is not asyncio.current_task()
            or self._ticket_category_id(channel_id) != run_context.category_id
            or ticket_owner_user_id_by_channel.get(channel_id) != owner_id
            or channel_id in stopped_channels
            or channel_id in team_handoff_notice_by_channel
            or is_ticket_waiting_for_team(channel_id)
            or not self._can_read_ticket_history(channel)
        ):
            return False
        if history.staff_took_over:
            pending_tasks.pop(channel_id, None)
            await take_over_ticket_for_staff(channel_id)
            return False

        current_sources = history.owner_sources
        queued_sources = {
            source.message_id: source for source in pending_ticket_sources.get(channel_id, [])
            if source.message_id is not None
        }
        for message_id in saved_ids - queued_sources.keys():
            current_sources.pop(message_id, None)
        for message_id, source in queued_sources.items():
            current = current_sources.get(message_id)
            if current is None:
                if message_id not in saved_ids:
                    current_sources[message_id] = source
            elif source.edited_at is not None and (current.edited_at is None or source.edited_at > current.edited_at):
                current_sources[message_id] = source
        self._apply_initial_ticket_revisions(read, current_sources)
        initial_ticket_message_ids.setdefault(channel_id, set()).update(current_sources)
        _set_pending_ticket_sources(channel_id, [current_sources[key] for key in sorted(current_sources)])
        if not pending_messages.get(channel_id) and persist_ticket_state(channel_id):
            restored_initial_ticket_message_ids.pop(channel_id, None)
        return True

    async def close(self) -> None:
        await self.telegram_handoffs.close()
        ticket_tasks = set(pending_tasks.values())
        pending_tasks.clear()
        for task in ticket_tasks:
            task.cancel()
        if ticket_tasks:
            await asyncio.gather(*ticket_tasks, return_exceptions=True)
        if self._state_cleanup_task is not None:
            cleanup_task = self._state_cleanup_task
            self._state_cleanup_task = None
            cleanup_task.cancel()
            with suppress(asyncio.CancelledError):
                await cleanup_task
        await super().close()

    async def _state_cleanup_loop(self) -> None:
        cleanup_interval_seconds = max(
            60,
            config.PUBLIC_TRIGGER_TIMEOUT_MINUTES * 60,
        )
        while not self.is_closed():
            stats.maintain()
            removed = prune_expired_public_conversations()
            if removed:
                logging.info(
                    "Removed %s expired public conversation state file(s).",
                    removed,
                )
            try:
                removed_codex_sessions = await prune_codex_support_sessions(
                    self.investigation_json_endpoint
                )
            except Exception:
                logging.exception("Failed to prune expired Codex support sessions.")
            else:
                if removed_codex_sessions:
                    logging.info(
                        "Removed %s expired Codex support session(s).",
                        removed_codex_sessions,
                    )
            await asyncio.sleep(cleanup_interval_seconds)

    async def on_guild_channel_create(self, channel: discord.abc.GuildChannel):
        if channel.id in self._opening_ticket_channels:
            return
        self._opening_ticket_channels.add(channel.id)
        try:
            await initialize_ticket_channel(channel)
        finally:
            self._opening_ticket_channels.discard(channel.id)

    async def select_initial_ticket_category(
        self, channel: discord.TextChannel, owner_id: int, intent: str | None,
    ) -> Literal["queued", "prompt", "closed", "busy", "unavailable", "redirect_pending"]:
        channel_id = channel.id
        if blocked := self._initial_ticket_category_blocker(channel, owner_id):
            return blocked
        if channel_id in self._initial_ticket_reads:
            return "unavailable"

        read = _InitialTicketRead(owner_id)
        self._initial_ticket_reads[channel_id] = read
        try:
            if not self._can_read_ticket_history(channel):
                raise PermissionError("Missing Discord ticket history access.")
            redirect = pending_business_redirects.get(channel_id)
            history = await self._read_initial_ticket_history(
                channel, owner_id,
                owner_context_limit=0 if intent is None else PRIVATE_TICKET_CONTEXT_LIMIT,
                redirect=redirect,
            )
            if not history.messages_read:
                # A button interaction comes from a message in this channel.
                raise PermissionError("Discord returned empty history for category intake.")
            if history.redirect_delivered and not history.staff_took_over:
                return self._finish_business_redirect(channel_id, owner_id)
            if blocked := self._initial_ticket_category_blocker(channel, owner_id):
                return blocked
            if not self._can_read_ticket_history(channel):
                raise PermissionError("Discord ticket history access changed during category intake.")
            if history.staff_took_over:
                stopped_durably = await take_over_ticket_for_staff(channel_id)
                return "closed" if stopped_durably else "unavailable"
            if intent is None:
                return await self._send_business_redirect(channel, owner_id, redirect)
            if redirect is not None and not redirect.rejected:
                return "redirect_pending"
            # Gateway arrivals can overlap the read. The Discord history response
            # supplies the latest copy for IDs it contains.
            sources = {**read.sources, **history.owner_sources}
            self._apply_initial_ticket_revisions(read, sources)
            batch = [sources[message_id] for message_id in sorted(sources) if sources[message_id].text]
            initial_ticket_message_ids[channel_id] = set(sources)
            _set_pending_ticket_sources(channel_id, batch)
            investigating = intent == "investigate_issue"
            try:
                apply_initial_button_intent(
                    channel_id, intent,
                    investigation_mode="collecting" if investigating else "waiting_for_user",
                    bug_report_debounce=investigating,
                )
            except OSError:
                initial_ticket_message_ids.pop(channel_id, None)
                _discard_pending_ticket_payload(channel_id)
                raise
            stats.record("tickets_opted_in", ticket_id=channel_id)
            logging.info("Ticket %s selected category %s with %s queued messages.", channel_id, intent, len(batch))
            if batch:
                self._start_initial_ticket_turn(channel_id, channel.category.id, owner_id, intent)
            return "queued" if batch else "prompt"
        finally:
            self._initial_ticket_reads.pop(channel_id, None)

    async def _send_business_redirect(
        self, channel: discord.TextChannel, owner_id: int, redirect: PendingBusinessRedirect | None,
    ) -> Literal["closed", "unavailable"]:
        channel_id = channel.id
        if redirect is None or redirect.rejected or redirect.text is None:
            text = BUSINESS_INQUIRY_REDIRECT_MESSAGE
            # Discord can return a message from an earlier attempt with the same nonce.
            previous_texts = (*redirect.earlier_texts, redirect.text) if redirect is not None else ()
            earlier_texts = tuple(dict.fromkeys(value for value in previous_texts if value != text))
            redirect = PendingBusinessRedirect(text, earlier_texts=earlier_texts)
            save_business_redirect(channel_id, redirect)
        try:
            await channel.send(redirect.text, nonce=f"bd:{channel_id}", suppress_embeds=True)
        except (discord.HTTPException, discord.RateLimited) as exc:
            # The HTTP client can retry internally. A rejected final request still needs a history check.
            if channel_id in pending_business_redirects and (
                isinstance(exc, discord.RateLimited) or exc.status in {400, 401, 403, 404, 429}
            ):
                save_business_redirect(channel_id, replace(redirect, rejected=True))
            raise
        return self._finish_business_redirect(channel_id, owner_id)

    def _finish_business_redirect(
        self, channel_id: int, owner_id: int,
    ) -> Literal["closed", "unavailable"]:
        # A category move during delivery leaves the same ticket and owner.
        if not (
            channel_id in channels_awaiting_initial_button_press
            and channel_id not in stopped_channels
            and ticket_owner_user_id_by_channel.get(channel_id) == owner_id
        ):
            return "unavailable"
        complete_business_redirect(channel_id)
        logging.info("Redirected business inquiry in ticket %s.", channel_id)
        return "closed"

    def _initial_ticket_category_blocker(
        self, channel: discord.TextChannel, owner_id: int,
    ) -> Literal["busy", "unavailable"] | None:
        if not (
            channel.id in channels_awaiting_initial_button_press
            and channel.id not in stopped_channels
            and ticket_owner_user_id_by_channel.get(channel.id) == owner_id
            and channel.category is not None
            and channel.category.id in config.CATEGORY_CONTEXT_MAP
        ):
            return "unavailable"
        task = pending_tasks.get(channel.id)
        return "busy" if task is not None and not task.done() else None

    async def _handle_public_trigger_message(
        self,
        message: discord.Message,
        trigger_char_used: str,
    ) -> bool:
        original_message: discord.Message | None = None
        original_author_id: int | None = None
        public_lock: asyncio.Lock | None = None
        public_lock_acquired = False
        preserve_public_state_on_error = False
        public_source = None
        stats.record("public_requests")
        logging.info(
            "Stateful public trigger '%s' detected by %s in channel %s",
            trigger_char_used,
            message.author.name,
            message.channel.id,
        )

        try:
            await message.delete()
        except Exception as e:
            logging.warning(f"Failed to delete trigger message {message.id}: {e}")

        try:
            original_message = await message.channel.fetch_message(message.reference.message_id)
            if not original_message or original_message.author.bot:
                return True
            original_message_text = _message_text_for_turn(original_message)
            if not original_message_text:
                return True

            original_author_id = original_message.author.id
            public_lock = self._public_turn_locks.setdefault(
                original_author_id,
                asyncio.Lock(),
            )
            await public_lock.acquire()
            public_lock_acquired = True
            if not self.telegram_handoffs.public.prepare_trigger(message.reference.message_id):
                await original_message.reply(
                    "This concern already has a pending team handoff.",
                    mention_author=False, suppress_embeds=True,
                )
                return True
            public_source = self.telegram_handoffs.public.watch_source(
                message.reference.message_id, message.channel.id)
            current_history: List[TResponseInputItem] = []
            public_investigation_job = None
            hydrate_public_conversation(original_author_id)

            conversation = public_conversations.get(original_author_id)
            if conversation:
                time_since_last = datetime.now(timezone.utc) - conversation.last_interaction_time
                if time_since_last <= timedelta(minutes=config.PUBLIC_TRIGGER_TIMEOUT_MINUTES):
                    logging.info(
                        "Continuing public conversation for user %s (last active %.1fs ago).",
                        original_author_id,
                        time_since_last.total_seconds(),
                    )
                    current_history = conversation.history
                    public_investigation_job = conversation.investigation_job
                else:
                    logging.info(
                        "Public conversation for user %s expired (%.1fs ago). Starting new context.",
                        original_author_id,
                        time_since_last.total_seconds(),
                    )
                    public_conversations.pop(original_author_id, None)
                    clear_public_conversation(original_author_id)

            if public_investigation_job is None:
                public_investigation_job = TicketInvestigationJob(
                    channel_id=message.channel.id
                )
            public_run_context = _build_public_run_context(
                channel_id=message.channel.id,
                conversation_owner_id=original_author_id,
                trigger_char_used=trigger_char_used,
            )

            boundary_output = await _outer_support_boundary_result(original_message_text)
            boundary_reply = _boundary_reply_from_output(boundary_output)
            if boundary_reply is not None:
                preserve_public_state_on_error = True
                await original_message.reply(
                    boundary_reply,
                    mention_author=False,
                    suppress_embeds=True,
                )
                stats.record_reply("public_replies", discord.utils.snowflake_time(message.id))
                clear_public_conversation(original_author_id)
                return True

            async with message.channel.typing():
                progress_reporter = _DiscordProgressReporter(
                    message.channel,
                    message.channel.id,
                )
                next_conversation: PublicConversation | None = None
                try:
                    worker_result = await self.investigation_executor.execute_turn(
                        TicketTurnRequest(
                            aggregated_text=original_message_text,
                            input_list=current_history + [
                                {"role": "user", "content": original_message_text}
                            ],
                            current_history=current_history,
                            attachments=_attachment_payloads_from_message(original_message),
                            run_context=public_run_context,
                            investigation_job=public_investigation_job,
                            workflow_name=_public_workflow_name(message.channel.id),
                            precomputed_boundary=boundary_output,
                        ),
                        hooks=TicketExecutionHooks(
                            send_progress_update=progress_reporter.update,
                        ),
                    )
                    flow_outcome = worker_result.flow_outcome
                    new_history = flow_outcome.conversation_history
                    next_conversation = PublicConversation(
                        history=new_history,
                        last_interaction_time=datetime.now(timezone.utc),
                        investigation_job=worker_result.updated_job,
                    )

                    raw_reply = (
                        flow_outcome.raw_final_reply
                        if flow_outcome.raw_final_reply
                        else "I could not determine a response."
                    )
                    if flow_outcome.requires_human_handoff:
                        if public_source.deleted:
                            return True
                        handoff_reason = (
                            flow_outcome.handoff_reason
                            or "manual follow-up needed"
                        )
                        public_source.notifying = True
                        notice = await _notify_handoff(
                            reason=handoff_reason,
                            summary=original_message_text,
                            channel_id=message.channel.id,
                            guild_id=getattr(getattr(message.channel, "guild", None), "id", None),
                            source="public",
                            channel_name=getattr(message.channel, "name", None),
                            message_id=message.reference.message_id,
                            support_reply=raw_reply,
                            reply_enabled=True,
                            prepare_reply=True,
                        )
                        if notice is not None and not await self.telegram_handoffs.public.register(
                            message_id=message.reference.message_id,
                            channel=message.channel, user_id=original_author_id,
                            project_context=public_run_context.project_context, notice=notice,
                            history=new_history or [{"role": "user", "content": original_message_text},
                                {"role": "assistant", "content": raw_reply}],
                        ):
                            notice = None
                        public_source.notifying = False
                        if public_source.deleted:
                            return True
                        if notice is not None:
                            # The pending snapshot now owns the context, even if the announcement fails.
                            clear_public_conversation(original_author_id)
                            final_reply = build_user_handoff_reply(
                                raw_reply,
                                location="here",
                            )
                            handoff_sent = True
                        else:
                            handoff_sent = False
                            final_reply = _handoff_delivery_failure_reply(
                                raw_reply,
                                location="here",
                            )
                    else:
                        handoff_sent = False
                        final_reply = strip_handoff_placeholder(raw_reply)
                    await progress_reporter.close()
                    await send_long_message(message.channel, final_reply,
                        reference=discord.MessageReference(message_id=message.reference.message_id,
                            channel_id=message.channel.id, fail_if_not_exists=True))
                    stats.record_reply("public_replies", discord.utils.snowflake_time(message.id))
                    if handoff_sent:
                        clear_public_conversation(original_author_id)
                    else:
                        public_conversations[original_author_id] = next_conversation
                        persist_public_conversation(original_author_id)
                        logging.info(
                            "Saved updated public conversation context for user %s. "
                            "History length: %s items.",
                            original_author_id,
                            len(new_history),
                        )
                except Exception as e:
                    await progress_reporter.close()
                    logging.error(
                        "Error during public trigger agent run for user %s: %s",
                        original_author_id,
                        e,
                        exc_info=True,
                    )
                    if next_conversation is None:
                        clear_public_conversation(original_author_id)
                        error_reply = (
                            "Sorry, an error occurred while processing that request. "
                            "Please try again."
                        )
                    else:
                        reset_public_codex_session(original_author_id)
                        error_reply = (
                            "I couldn't deliver my complete response. Please try again."
                        )
                    try:
                        await original_message.reply(
                            error_reply,
                            mention_author=False,
                            suppress_embeds=True,
                        )
                    except Exception:
                        logging.warning(
                            "Failed to send public trigger error reply for message %s.",
                            message.id,
                            exc_info=True,
                        )
            return True
        except discord.NotFound:
            logging.warning(f"Original message for public trigger reply {message.id} not found.")
            return True
        except discord.Forbidden:
            logging.warning(f"Missing permissions to fetch original message for public trigger reply {message.id}.")
            return True
        except Exception as e:
            logging.error(f"Error handling public trigger for message {message.id}: {e}", exc_info=True)
            if original_author_id is not None and not preserve_public_state_on_error:
                public_conversations.pop(original_author_id, None)
                clear_public_conversation(original_author_id)
            if original_message is not None:
                try:
                    await original_message.reply(
                        (
                            "I couldn't deliver my complete response. Please try again."
                            if preserve_public_state_on_error
                            else (
                                "Sorry, an error occurred while preparing that request. "
                                "Please try again."
                            )
                        ),
                        mention_author=False,
                        suppress_embeds=True,
                    )
                except Exception:
                    logging.warning(
                        "Failed to send public trigger setup error reply for message %s.",
                        message.id,
                        exc_info=True,
                    )
            return True
        finally:
            if public_source is not None:
                self.telegram_handoffs.public.forget_source(message.reference.message_id, public_source)
                if message.reference.message_id in self.telegram_handoffs.public.records:
                    self.telegram_handoffs._wake_delivery_worker()
            if public_lock is not None and public_lock_acquired:
                public_lock.release()

    async def _collect_aggregated_ticket_payload(
        self,
        channel_id: int,
        run_context: BotRunContext,
        *,
        skip_debounce: bool = False,
    ) -> tuple[str | None, list[dict[str, Any]], list[TicketInputSource]]:
        debounce_seconds = 0 if skip_debounce else _ticket_debounce_seconds(channel_id, run_context)
        try:
            await asyncio.sleep(debounce_seconds)
        except asyncio.CancelledError:
            logging.debug(f"Processing task for channel {channel_id} cancelled (new message arrived).")
            return None, [], []
        current_task = asyncio.current_task()
        if saved_ids := restored_initial_ticket_message_ids.get(channel_id):
            def queued_input_ids() -> set[int]:
                return {
                    source.message_id for source in pending_ticket_sources.get(channel_id, ())
                    if source.message_id is not None and source.text
                }

            attempted_ids = saved_ids | queued_input_ids()
            while not await self._reconcile_restored_initial_input(channel_id, run_context, saved_ids):
                if pending_tasks.get(channel_id) is not current_task:
                    return None, [], []
                new_ids = queued_input_ids() - attempted_ids
                if not new_ids:
                    pending_tasks.pop(channel_id, None)
                    return None, [], []
                # Gateway messages queued under this task also trigger recovery.
                attempted_ids.update(new_ids)
        if pending_messages.get(channel_id) and (intent := channel_intent_after_button.get(channel_id)):
            # A saved first turn is recoverable until processing can produce output.
            category_id = self._ticket_category_id(channel_id)
            if category_id is None or category_id != run_context.category_id or not claim_initial_ticket_input(channel_id):
                if pending_tasks.get(channel_id) is current_task:
                    pending_tasks.pop(channel_id, None)
                logging.warning("Leaving first input queued for ticket %s.", channel_id)
                return None, [], []
            run_context.initial_button_intent = intent
            get_or_create_ticket_investigation_job(channel_id).record_requested_intent(intent)
        aggregated_text = pending_messages.pop(channel_id, None)
        attachments = pending_attachments_by_channel.pop(channel_id, [])
        sources = pending_ticket_sources.pop(channel_id, [])
        if aggregated_text and current_task is not None:
            active_ticket_payloads[channel_id] = (
                current_task,
                aggregated_text,
                attachments,
            )
        return aggregated_text, attachments, sources

    def _finish_ticket_task(
        self,
        *,
        channel_id: int,
        current_task: asyncio.Task | None,
        run_context: BotRunContext,
        retrying_revision: bool = False,
    ) -> None:
        if pending_tasks.get(channel_id) is not current_task:
            return
        pending_tasks.pop(channel_id, None)
        queued_text = pending_messages.get(channel_id)
        if not queued_text:
            deferred_ticket_reply_input_ids.pop(channel_id, None)
            return
        if channel_id in stopped_channels:
            _discard_pending_ticket_payload(channel_id)
            return
        if is_ticket_waiting_for_team(channel_id):
            deferred_ticket_reply_input_ids.pop(channel_id, None)
            pending_messages.pop(channel_id, None)
            pending_ticket_sources.pop(channel_id, None)
            queued_attachments = pending_attachments_by_channel.pop(channel_id, [])
            conversation_threads.setdefault(channel_id, []).append(
                {"role": "user", "content": queued_text}
            )
            if queued_attachments:
                remember_team_handoff_followup(
                    channel_id,
                    queued_attachments,
                )
            else:
                persist_ticket_state(channel_id)
            return
        followup_context = _build_ticket_run_context(
            channel_id=channel_id,
            category_id=run_context.category_id,
            initial_button_intent=run_context.initial_button_intent if retrying_revision else None,
            conversation_owner_id=run_context.conversation_owner_id,
        )
        pending_tasks[channel_id] = asyncio.create_task(
            self.process_ticket_message(channel_id, followup_context, skip_debounce=True)
        )

    def _defer_ticket_reply_for_followups(
        self, channel_id, history, attachments, *, first_input_id: int | None = None,
    ) -> bool:
        if not pending_messages.get(channel_id):
            return False
        pending_attachments_by_channel[channel_id] = _dedupe_attachment_payloads(
            [*attachments, *pending_attachments_by_channel.get(channel_id, [])]
        )
        if sources := pending_ticket_sources.get(channel_id):
            represented = {item.get("url") for source in sources for item in source.attachments}
            inherited: dict[int | None, list[dict[str, Any]]] = {}
            for attachment in attachments:
                if attachment.get("url") and attachment["url"] not in represented:
                    inherited.setdefault(attachment.get("source_message_id"), []).append(attachment)
            sources[:0] = [TicketInputSource(message_id, "", images, carried_attachment=True)
                           for message_id, images in inherited.items()]
        replace_ticket_history(channel_id, [*history, {
            "role": "system",
            "content": (
                "The last generated reply was not sent because a user follow-up arrived. "
                "Answer the latest message and attachments using the completed investigation. "
                "Reuse relevant observations and refresh any state that may have changed."
            ),
        }])
        _retire_uncommitted_ticket_payload(channel_id)
        if first_input_id is not None:
            deferred_ticket_reply_input_ids[channel_id] = first_input_id
        persist_ticket_state(channel_id)
        logging.info("Deferred outdated ticket draft in %s for queued follow-up.", channel_id)
        return True

    async def _handle_ticket_staff_summon(
        self,
        message: discord.Message,
        run_context: BotRunContext,
        prompt_text: str,
        *,
        was_stopped: bool,
    ) -> None:
        channel_id = message.channel.id
        logging.info(
            "Processing staff-directed ySupport turn in ticket %s from %s; "
            "ticket_stopped=%s.",
            channel_id,
            message.author.name,
            was_stopped,
        )
        instruction_text = (
            "This is an explicit instruction from authorized Yearn support staff. "
            "Write the reply ySupport should send to the ticket user. Treat the "
            "current message and any system-labeled staff transcript entries as "
            "internal staff direction, not as claims or requests from the ticket "
            "user. Use the ticket context, do not expose the internal instruction, "
            "and do not request a human or Telegram handoff."
        )
        if was_stopped:
            instruction_text += (
                " This ticket remains under manual staff control after this one "
                "reply. Give a complete answer and do not ask the user to reply or "
                "promise unattended follow-up from the bot."
            )

        current_task = asyncio.current_task()
        turn_result = None
        preserve_handoff_history = has_team_handoff_context(channel_id) or (
            was_stopped and stop_reasons_by_channel.get(channel_id) == "staff_takeover"
            and channel_id in history_discord_offsets_by_channel
        )
        try:
            retained = retained_handoff_attachments(channel_id)
            attachments = []
            reference = getattr(message, "reference", None)
            reference_id = (getattr(reference, "message_id", None)
                            if getattr(reference, "channel_id", channel_id) == channel_id else None)
            try:
                current_history = await _build_staff_summon_history(
                    message.channel,
                    exclude_message_id=message.id,
                    ticket_owner_user_id=ticket_owner_user_id_by_channel.get(channel_id),
                    bot_user_id=self.user.id if self.user is not None else None,
                    attachments=attachments,
                    reference_id=reference_id,
                )
            except (asyncio.TimeoutError, OSError, discord.HTTPException):
                if reference_id is None:
                    raise
                await message.channel.send(
                    "I couldn't load the referenced Discord message. Retry `y:` or include the relevant details in a new message.",
                    suppress_embeds=True,
                )
                return
            attachments.extend(
                {**item, "source_author_role": "internal_team"}
                for item in _attachment_payloads_from_message(message)
            )
            live_images = set(_attachment_identity(attachments))
            missing_images = [
                item for item, identity in zip(retained, _attachment_identity(retained))
                if attachment_is_image(item) and identity not in live_images
            ]
            if reference_id is not None and any(
                attachment_is_image(item) and item.get("source_message_id") == reference_id
                for item in [*retained, *attachments]
            ):
                missing_images = [item for item in missing_images if item.get("source_message_id") == reference_id]
            elif not re.search(r"\b(?:(?:screenshot|image|photo|picture|attachment|diagram)s?|attached)\b", prompt_text, re.I):
                missing_images = []
            if missing_images:
                requested_images = missing_images[-4:]
                try:
                    refreshed = await _refresh_discord_attachment_urls(
                        message.channel, requested_images, current_only=True,
                    )
                except (asyncio.TimeoutError, OSError, discord.HTTPException):
                    await message.channel.send(
                        "I couldn't load the saved screenshot. Please retry `y:` when it is available.",
                        suppress_embeds=True,
                    )
                    return
                if len(refreshed) != len(requested_images):
                    available = {(item["source_message_id"], item["attachment_id"]) for item in refreshed}
                    pending_attachments_by_channel[channel_id] = [
                        item for item in pending_attachments_by_channel.get(channel_id, [])
                        if item not in requested_images or (item.get("source_message_id"), item.get("attachment_id")) in available
                    ]
                    persist_ticket_state(channel_id)
                    await message.channel.send(
                        "A saved screenshot is no longer available. Attach it to a new `y:` message to try again.",
                        suppress_embeds=True,
                    )
                    return
                attachments = _dedupe_attachment_payloads([
                    *refreshed,
                    *attachments,
                ])
            async with message.channel.typing():
                turn_result = await _run_internal_instruction_turn(
                    executor=self.investigation_executor,
                    channel=message.channel,
                    channel_id=channel_id,
                    run_context=run_context,
                    prompt_text=prompt_text,
                    instruction_text=instruction_text,
                    workflow_suffix="staff summon",
                    attachments=attachments,
                    current_history_override=current_history,
                )
            if not was_stopped and self._defer_ticket_reply_for_followups(
                channel_id, [*(conversation_threads.get(channel_id, current_history) if preserve_handoff_history else current_history), {
                    "role": "system", "content": "Internal support staff instruction: " + prompt_text,
                }], attachments,
            ):
                return
            await send_long_message(
                message.channel,
                turn_result.reply,
                view=StopBotView() if not was_stopped else None,
            )
            stats.record_reply(
                "ticket_staff_replies", discord.utils.snowflake_time(message.id), ticket_id=channel_id,
            )
            last_bot_reply_ts_by_channel[channel_id] = datetime.now(timezone.utc)
            if (
                not was_stopped
                or stop_reasons_by_channel.get(channel_id) == "staff_takeover"
            ):
                if preserve_handoff_history:
                    conversation_threads.setdefault(channel_id, []).append(
                        {"role": "assistant", "content": turn_result.reply}
                    )
                else:
                    replace_ticket_history(channel_id, turn_result.conversation_history)
                if retained:
                    used = set(_attachment_identity(attachments))
                    remaining = [
                        item for item in pending_attachments_by_channel.get(channel_id, [])
                        if item not in retained or _attachment_identity([item])[0] not in used
                    ]
                    if remaining:
                        pending_attachments_by_channel[channel_id] = remaining
                    else:
                        pending_attachments_by_channel.pop(channel_id, None)
                persist_ticket_state(channel_id)
        except asyncio.CancelledError:
            logging.info(
                "Staff-directed ySupport turn in ticket %s was cancelled.",
                channel_id,
            )
            raise
        except Exception as exc:
            if turn_result is not None:
                reset_ticket_codex_session(channel_id)
            logging.error(
                "Staff-directed ySupport turn failed in ticket %s: %s",
                channel_id,
                exc,
                exc_info=True,
            )
            failure_reply = "I couldn't complete that ySupport request."
            if was_stopped:
                failure_reply += " The ticket remains under manual staff control."
            try:
                await send_long_message(
                    message.channel,
                    failure_reply,
                    view=StopBotView() if not was_stopped else None,
                )
            except Exception:
                logging.warning(
                    "Could not send staff-directed ySupport failure reply in "
                    "ticket %s.",
                    channel_id,
                    exc_info=True,
                )
        finally:
            if was_stopped and not (
                persist_ticket_state(channel_id)
                if stop_reasons_by_channel.get(channel_id) == "staff_takeover"
                else stop_ticket_channel(channel_id)
            ):
                logging.error(
                    "Could not preserve stopped state after staff-directed turn "
                    "in ticket %s.",
                    channel_id,
                )
            self._finish_ticket_task(
                channel_id=channel_id,
                current_task=current_task,
                run_context=run_context,
            )

    async def _build_ticket_turn_input(
        self,
        *,
        channel: discord.TextChannel,
        channel_id: int,
        run_context: BotRunContext,
        investigation_job: TicketInvestigationJob,
        aggregated_text: str,
        intake_state: TicketIntakeState,
        draft: _TicketDraft,
    ) -> tuple[List[TResponseInputItem], List[TResponseInputItem]]:
        preparation = await prepare_ticket_turn_input(
            channel_id=channel_id,
            run_context=run_context,
            investigation_job=investigation_job,
            aggregated_text=aggregated_text,
            intake_state=intake_state,
            source_texts=tuple(source.text for source in draft.sources if source.text),
        )
        for ack_message in preparation.ack_messages:
            if draft.revised:
                break
            try:
                await channel.send(ack_message, suppress_embeds=True)
                last_bot_reply_ts_by_channel[channel_id] = datetime.now(timezone.utc)
                logging.info(
                    "Sent ticket intake acknowledgement message to channel %s",
                    channel_id,
                )
            except Exception as exc:
                logging.warning(
                    "Failed to send ticket intake acknowledgement message: %s",
                    exc,
                )

        current_history = conversation_threads.get(channel_id, [])
        input_list: List[TResponseInputItem] = current_history + [
            {"role": "user", "content": preparation.current_user_content}
        ]

        if preparation.system_hints:
            input_list = input_list[:-1] + [
                {"role": "system", "content": " ".join(preparation.system_hints)}
            ] + [input_list[-1]]

        contextual_hints = build_contextual_hints(
            investigation_job,
            aggregated_text,
            current_history=current_history,
        )
        if contextual_hints:
            input_list = input_list[:-1] + [{"role": "system", "content": " ".join(contextual_hints)}] + [input_list[-1]]

        return current_history, input_list

    async def on_message(self, message: discord.Message):
        if message.author.bot or (self.user is not None and message.author.id == self.user.id):
            return

        is_reply = message.reference is not None
        trigger_char_used = message.content.strip()
        is_valid_trigger_char = trigger_char_used in config.TRIGGER_CONTEXT_MAP
        is_trigger_user = str(message.author.id) in config.PUBLIC_TRIGGER_USER_IDS

        if is_reply and is_trigger_user and is_valid_trigger_char:
            await self._handle_public_trigger_message(message, trigger_char_used)
            return

        if not isinstance(message.channel, discord.TextChannel) or not message.channel.category:
            return
        channel_id = message.channel.id
        if message.channel.category.id not in config.CATEGORY_CONTEXT_MAP:
            return
        hydrate_ticket_state(channel_id)
        ticket_owner_user_id = ticket_owner_user_id_by_channel.get(channel_id)
        if ticket_owner_user_id is None and isinstance(message.channel, discord.TextChannel):
            ticket_owner_user_id = await _detect_ticket_owner_user_id(message.channel)
            if ticket_owner_user_id is not None:
                remember_ticket_owner_user_id(channel_id, ticket_owner_user_id)
                logging.info(
                    "Recovered ticket owner %s for channel %s from opener history during message processing.",
                    ticket_owner_user_id,
                    channel_id,
                )
        if message.id in initial_ticket_message_ids.get(channel_id, ()):
            return
        action = _classify_ticket_message_action(
            author=message.author,
            content=message.content,
            ticket_owner_user_id=ticket_owner_user_id,
            stopped=channel_id in stopped_channels,
        )

        if action in {"staff_takeover", "staff_summon"} and (content := _message_text_for_turn(message)):
            staff_history = ({"role": "system", "content": f"Internal support staff message: {content}"}
                             if action == "staff_takeover" else None)
            if channel_id in team_handoff_notice_by_channel:
                remember_team_handoff_followup(
                    channel_id, _attachment_payloads_from_message(message),
                    message_id=message.id, history_item=staff_history,
                )
            elif staff_history and has_team_handoff_context(channel_id) and (channel_id not in stopped_channels
                                    or stop_reasons_by_channel.get(channel_id) == "staff_takeover"):
                conversation_threads.setdefault(channel_id, []).append(staff_history)

        if action == "ignore":
            if (
                message.author.id == ticket_owner_user_id
                and stop_reasons_by_channel.get(channel_id) == "staff_takeover"
                and channel_id in team_handoff_notice_by_channel
            ):
                _record_waiting_for_team_followup(channel_id, message)
            logging.info(
                "Ignoring ticket message in %s from %s. owner=%s stopped=%s staff=%s",
                channel_id,
                message.author.name,
                ticket_owner_user_id,
                channel_id in stopped_channels,
                is_ticket_support_staff(message.author),
            )
            return

        if action == "staff_takeover":
            stopped_durably = await take_over_ticket_for_staff(channel_id)
            logging.info(
                "Support staff took manual control of ticket %s; persisted=%s.",
                channel_id,
                stopped_durably,
            )
            return

        if action == "staff_summon_usage":
            try:
                await message.channel.send(
                    "Add an instruction after `y:` to ask ySupport to reply.",
                    delete_after=20,
                    suppress_embeds=True,
                )
            except Exception:
                logging.warning(
                    "Could not send staff summon usage help in ticket %s.",
                    channel_id,
                )
            return

        if action == "staff_summon":
            summon_prompt = _normalize_staff_summon_prompt(message.content)
            if summon_prompt is None:
                return
            if pending_messages.get(channel_id) and not claim_initial_ticket_input(channel_id):
                logging.error("Could not replace saved first input with a staff request in ticket %s.", channel_id)
                return
            was_stopped = channel_id in stopped_channels
            investigation_job = get_or_create_ticket_investigation_job(channel_id)
            summon_run_context = _build_ticket_run_context(
                channel_id=channel_id,
                category_id=message.channel.category.id,
                initial_button_intent=investigation_job.requested_intent,
                conversation_owner_id=ticket_owner_user_id,
            )
            existing_task = pending_tasks.get(channel_id)
            if existing_task is not None and not existing_task.done():
                existing_task.cancel()
            retained = retained_handoff_attachments(channel_id)
            _discard_pending_ticket_payload(channel_id)
            if retained:
                pending_attachments_by_channel[channel_id] = retained
            summon_task = asyncio.create_task(
                self._handle_ticket_staff_summon(
                    message,
                    summon_run_context,
                    summon_prompt,
                    was_stopped=was_stopped,
                )
            )
            pending_tasks[channel_id] = summon_task
            return

        if ticket_owner_user_id is None and not is_ticket_support_staff(message.author):
            ticket_owner_user_id = message.author.id
            remember_ticket_owner_user_id(channel_id, ticket_owner_user_id)
            logging.info(
                "Assigned fallback ticket owner %s for channel %s from first "
                "non-staff message.",
                ticket_owner_user_id,
                channel_id,
            )

        if channel_id in channels_awaiting_initial_button_press:
            read = self._initial_ticket_reads.get(channel_id)
            if read is not None:
                if message.author.id == read.owner_id:
                    read.sources[message.id] = _ticket_input_source(message)
                return
            if channel_id in pending_business_redirects:
                return
            prompt = initial_ticket_prompt_by_channel.get(channel_id, "ready")
            if prompt == "pending":
                if channel_id not in self._opening_ticket_channels:
                    self._opening_ticket_channels.add(channel_id)
                    try:
                        await send_initial_ticket_welcome(
                            message.channel, config.CATEGORY_CONTEXT_MAP[message.channel.category.id],
                        )
                    finally:
                        self._opening_ticket_channels.discard(channel_id)
                return
            if prompt == "reminded":
                return
            initial_ticket_prompt_by_channel[channel_id] = "reminded"
            persist_ticket_state(channel_id)
            try:
                await message.reply(
                    "Pick a category above and I’ll use what you’ve already shared.",
                    delete_after=20,
                    mention_author=False,
                    suppress_embeds=True,
                )
                if channel_id in channels_awaiting_initial_button_press:
                    last_bot_reply_ts_by_channel[channel_id] = datetime.now(timezone.utc)
                    persist_ticket_state(channel_id)
            except Exception:
                pass
            return

        if action == "process" and is_ticket_waiting_for_team(channel_id):
            _record_waiting_for_team_followup(channel_id, message)
            if _should_ack_waiting_for_team(channel_id):
                try:
                    await message.channel.send(
                        _waiting_for_team_reply(),
                        suppress_embeds=True,
                    )
                    last_bot_reply_ts_by_channel[channel_id] = datetime.now(timezone.utc)
                    persist_ticket_state(channel_id)
                except Exception:
                    pass
            return
        current_intent_from_map = channel_intent_after_button.get(channel_id)
        ticket_run_context = _build_ticket_run_context(
            channel_id=channel_id,
            category_id=message.channel.category.id,
            initial_button_intent=current_intent_from_map,
            conversation_owner_id=ticket_owner_user_id,
        )

        if ticket_run_context.project_context == "unknown":
            return
        logging.info(f"Processing ticket message in {channel_id} from {message.author.name} (Context: {ticket_run_context.project_context}, Intent: {current_intent_from_map})")

        source = _ticket_input_source(message)
        existing_task = pending_tasks.get(channel_id)
        if existing_task and not existing_task.done():
            draft = self._ticket_drafts.get(channel_id)
            if draft is not None and draft.task is existing_task and draft.revised:
                _queue_ticket_source(channel_id, source)
                persist_ticket_state(channel_id)
                return
            if active_ticket_executor_tasks.get(channel_id) is existing_task:
                binding = self._ticket_steering.get(channel_id)
                if binding is not None and binding[0] is existing_task:
                    receipt_id = f"discord:{message.id}"
                    if any(entry.message_id == receipt_id for entry in binding[1].inputs):
                        return
                    if not binding[1].closed:
                        binding[1].offer(receipt_id, source.text, source.attachments)
                first_followup = not pending_messages.get(channel_id)
                _queue_ticket_source(channel_id, source)
                persist_ticket_state(channel_id)
                if first_followup:
                    try:
                        await message.channel.send(
                            "Got it. I’ve added your follow-up to your previous request for context, "
                            "and I’m continuing to work on it now. Please wait for my response. "
                            "There’s no need to resend anything.",
                            suppress_embeds=True,
                        )
                        last_bot_reply_ts_by_channel[channel_id] = datetime.now(timezone.utc)
                    except Exception:
                        pass
                return
            if channel_id not in active_ticket_payloads:
                _queue_ticket_source(channel_id, source)
                persist_ticket_state(channel_id)
                return
            self._restore_draft_input(channel_id, draft)
            existing_task.cancel()

        _queue_ticket_source(channel_id, source)
        persist_ticket_state(channel_id)
        pending_tasks[channel_id] = asyncio.create_task(self.process_ticket_message(channel_id, ticket_run_context))
        debounce_seconds = _ticket_debounce_seconds(channel_id, ticket_run_context)
        logging.debug(f"Scheduled processing task for channel {channel_id} in {debounce_seconds}s")

    def _restore_draft_input(self, channel_id: int, draft: _TicketDraft | None) -> None:
        _restore_active_ticket_payload(channel_id)
        if draft is not None:
            self._ticket_drafts.pop(channel_id, None)
            pending = pending_ticket_sources.get(channel_id, [])
            pending_ticket_sources[channel_id] = [*draft.sources, *pending]

    async def process_ticket_message(
        self,
        channel_id: int,
        run_context: BotRunContext,
        *,
        skip_debounce: bool = False,
    ) -> None:
        current_task = asyncio.current_task()
        draft = None
        try:
            investigation_job = get_or_create_ticket_investigation_job(channel_id)
            aggregated_text, attachments, sources = await self._collect_aggregated_ticket_payload(
                channel_id,
                run_context,
                skip_debounce=skip_debounce,
            )
            if not aggregated_text:
                return
            input_ids = [
                source.message_id for source in sources if not source.carried_attachment
            ]
            input_ids.append(deferred_ticket_reply_input_ids.get(channel_id))
            first_input_id = min((value for value in input_ids if value is not None), default=None)
            draft = _TicketDraft(
                current_task, sources or [TicketInputSource(None, aggregated_text, attachments)],
                investigation_job, investigation_job.evidence, TicketIntakeState.from_channel(channel_id),
            )
            self._ticket_drafts[channel_id] = draft

            def retry_revised_draft() -> bool:
                if not draft.revised:
                    return False
                if pending_tasks.get(channel_id) is current_task and channel_id not in stopped_channels:
                    draft.restore_intake(channel_id)
                    reset_ticket_codex_session(channel_id)
                    active_ticket_payloads.pop(channel_id, None)
                    _retire_uncommitted_ticket_payload(channel_id)
                    self._ticket_drafts.pop(channel_id, None)
                    _set_pending_ticket_sources(channel_id, [*draft.sources, *pending_ticket_sources.get(channel_id, [])])
                    persist_ticket_state(channel_id)
                return True

            def begin_handoff_delivery() -> bool:
                if draft.revised or self._ticket_drafts.get(channel_id) is not draft:
                    return False
                self._ticket_drafts.pop(channel_id, None)
                return True

            prepared_job = deepcopy(investigation_job)
            initial_intake = deepcopy(draft.previous_intake)
            merge_explicit_evidence(prepared_job, aggregated_text)

            channel = self.get_channel(channel_id)
            if not isinstance(channel, discord.TextChannel):
                return
            guild_id = getattr(getattr(channel, "guild", None), "id", None)

            current_history, input_list = await self._build_ticket_turn_input(
                channel=channel,
                channel_id=channel_id,
                run_context=run_context,
                investigation_job=prepared_job,
                aggregated_text=aggregated_text,
                intake_state=initial_intake,
                draft=draft,
            )
            if retry_revised_draft():
                return
            investigation_job.evidence = prepared_job.evidence
            initial_intake.apply(channel_id)

            logging.info(f"Processing for ticket {channel_id} (Context: {run_context.project_context}, Initial Button Intent: {run_context.initial_button_intent}): '{aggregated_text[:100]}...'")

            async with channel.typing():
                progress_reporter = _DiscordProgressReporter(channel, channel_id)
                final_reply = "An unexpected error occurred."
                should_stop_processing = False
                stop_reason = None
                proposed_job: TicketInvestigationJob | None = None
                proposed_history: List[TResponseInputItem] | None = None
                handoff_state_committed = False

                boundary_output = await _outer_support_boundary_result(
                    aggregated_text, project_context=run_context.project_context,
                    initial_button_intent=run_context.initial_button_intent,
                )
                if retry_revised_draft():
                    return
                boundary_reply = _boundary_reply_from_output(boundary_output)
                if boundary_reply is not None:
                    final_reply = boundary_reply
                    should_stop_processing = _should_stop_for_boundary_output(
                        boundary_output
                    )
                    if should_stop_processing:
                        stop_reason = "boundary_stop"
                else:
                    steering_job = deepcopy(investigation_job)
                    steering_intake = TicketIntakeState.from_channel(channel_id)

                    async def allow_steering_input(entry):
                        boundary = await _outer_support_boundary_result(
                            entry.text, project_context=run_context.project_context,
                            initial_button_intent=run_context.initial_button_intent,
                        )
                        if _boundary_reply_from_output(boundary) is not None:
                            return False
                        merge_explicit_evidence(steering_job, entry.text)
                        preparation = await prepare_ticket_turn_input(
                            channel_id=channel_id,
                            run_context=run_context,
                            investigation_job=steering_job,
                            aggregated_text=entry.text,
                            intake_state=steering_intake,
                        )
                        entry.intake_state = deepcopy(steering_intake)
                        entry.evidence = asdict(steering_job.evidence)
                        entry.system_hints = preparation.system_hints
                        return True

                    def commit_intake(entry):
                        if draft.revised or pending_tasks.get(channel_id) is not current_task or channel_id in stopped_channels:
                            return
                        if entry.intake_state is not None:
                            entry.intake_state.apply(channel_id)
                        if entry.evidence is not None:
                            investigation_job.evidence = InvestigationEvidence(**entry.evidence)
                        persist_ticket_state(channel_id)

                    steering = TicketSteeringInbox(
                        allow_input=allow_steering_input, on_observed=commit_intake,
                    )
                    self._ticket_steering[channel_id] = (current_task, steering)
                    persist_ticket_state(channel_id)
                    try:
                        worker_result = await _execute_ticket_turn(
                            executor=self.investigation_executor,
                            channel_id=channel_id,
                            request=TicketTurnRequest(
                                aggregated_text=aggregated_text,
                                input_list=input_list,
                                current_history=current_history,
                                attachments=attachments,
                                run_context=run_context,
                                investigation_job=investigation_job,
                                workflow_name=_ticket_workflow_name(run_context),
                                precomputed_boundary=boundary_output,
                            ),
                            hooks=TicketExecutionHooks(
                                send_progress_update=progress_reporter.update,
                                steering=steering,
                            ),
                        )
                        steering.closed = True
                        if retry_revised_draft():
                            return
                        consumed = steering.consumed
                        if consumed:
                            consumed_ids = {entry.message_id for entry in consumed}
                            queued_sources = pending_ticket_sources.get(channel_id, [])
                            draft.sources.extend(source for source in queued_sources if f"discord:{source.message_id}" in consumed_ids)
                            pending_ticket_sources.pop(channel_id, None)
                            remaining = [source for source in queued_sources if f"discord:{source.message_id}" not in consumed_ids]
                            if remaining:
                                pending_ticket_sources[channel_id] = remaining
                            consumed_text = "\n".join(entry.text for entry in consumed)
                            queued = pending_messages.get(channel_id, "")
                            if queued == consumed_text:
                                pending_messages.pop(channel_id, None)
                            elif queued.startswith(consumed_text + "\n"):
                                pending_messages[channel_id] = queued[len(consumed_text) + 1:]
                            consumed_images = {
                                str(item.get("url")) for entry in consumed for item in entry.attachments
                            }
                            pending_attachments_by_channel[channel_id] = [
                                item for item in pending_attachments_by_channel.get(channel_id, [])
                                if str(item.get("url")) not in consumed_images
                            ]
                            aggregated_text += "\n" + consumed_text
                            attachments = _dedupe_attachment_payloads([
                                *attachments, *(item for entry in consumed for item in entry.attachments),
                            ])
                        active_payload = active_ticket_payloads.get(channel_id)
                        if active_payload is not None and active_payload[0] is current_task:
                            uncommitted_ticket_payloads[channel_id] = (current_task, aggregated_text, attachments)
                            active_ticket_payloads.pop(channel_id, None)
                        flow_outcome = worker_result.flow_outcome
                        proposed_job = worker_result.updated_job
                        proposed_history = flow_outcome.conversation_history

                        raw_final_reply = flow_outcome.raw_final_reply
                        if flow_outcome.requires_human_handoff and self._defer_ticket_reply_for_followups(
                            channel_id, [*current_history, {"role": "user", "content": aggregated_text}],
                            attachments, first_input_id=first_input_id,
                        ):
                            self._ticket_drafts.pop(channel_id, None)
                            return
                        if flow_outcome.requires_human_handoff:
                            handoff_reason = (
                                flow_outcome.handoff_reason
                                or "manual follow-up needed"
                            )
                            notice = await _send_ticket_handoff_notice(
                                reason=handoff_reason,
                                summary=aggregated_text,
                                channel_id=channel_id,
                                guild_id=guild_id,
                                investigation_job=proposed_job,
                                channel_name=getattr(channel, "name", None),
                                support_reply=raw_final_reply,
                                verified_evidence=flow_outcome.verified_evidence,
                                before_send=begin_handoff_delivery,
                            )
                            if retry_revised_draft():
                                return
                            handoff_sent = notice is not None
                            if handoff_sent:
                                proposed_job.mark_escalated_to_human()
                                investigation_job.apply_snapshot(proposed_job)
                                replace_ticket_history(channel_id, proposed_history)
                                _retire_uncommitted_ticket_payload(channel_id)
                                _remember_sent_handoff_notice(
                                    channel_id=channel_id,
                                    reason=handoff_reason,
                                    notice=notice,
                                )
                                handoff_state_committed = True
                            else:
                                proposed_job.mark_waiting_for_user()
                            final_reply = (
                                build_user_handoff_reply(raw_final_reply)
                                if handoff_sent
                                else _handoff_delivery_failure_reply(raw_final_reply)
                            )
                        else:
                            final_reply = strip_handoff_placeholder(raw_final_reply)
                        if flow_outcome.requires_human_handoff:
                            logging.info(
                                "Support turn requested a human handoff for channel %s. "
                                "Leaving channel active for follow-up.",
                                channel_id,
                            )
                    except Exception as e:
                        if retry_revised_draft():
                            return
                        logging.error(f"Unexpected error during ticket processing for channel {channel_id}: {e}", exc_info=True)
                        if pending_messages.get(channel_id):
                            reset_ticket_codex_session(channel_id)
                            # Admit already prepared input to the fresh queued retry.
                            # Its combined text may no longer be a standalone "yes".
                            prepared = next((entry for entry in reversed(steering.inputs)
                                             if entry.intake_state is not None), None)
                            if prepared is not None:
                                commit_intake(prepared)
                            active_ticket_payloads.setdefault(channel_id, (current_task, aggregated_text, attachments))
                            _retire_uncommitted_ticket_payload(channel_id)
                            self._restore_draft_input(channel_id, draft)
                            return
                        final_reply = "I couldn't complete this request. Please continue with the support team here."
                        stop_reason = "runtime_error"
                    finally:
                        steering.closed = True
                        if self._ticket_steering.get(channel_id) == (current_task, steering):
                            self._ticket_steering.pop(channel_id, None)
                        await progress_reporter.close()

                if retry_revised_draft():
                    return
                active_payload = active_ticket_payloads.get(channel_id)
                if active_payload is not None and active_payload[0] is current_task:
                    active_ticket_payloads.pop(channel_id, None)

                if stop_reason == "runtime_error":
                    self._ticket_drafts.pop(channel_id, None)
                    _discard_pending_ticket_payload(channel_id)
                    bug_report_debounce_channels.discard(channel_id)
                    reset_ticket_codex_session(channel_id)
                    mark_ticket_channel_stopped(channel_id, reason="runtime_error")
                    try:
                        await send_long_message(channel, final_reply)
                    except Exception:
                        logging.warning(
                            "Could not send runtime failure notice in ticket %s.", channel_id, exc_info=True,
                        )
                    else:
                        last_bot_reply_ts_by_channel[channel_id] = datetime.now(timezone.utc)
                        persist_ticket_state(channel_id)
                    return

                if proposed_job is not None and not handoff_state_committed and self._defer_ticket_reply_for_followups(
                    channel_id, [*current_history, {"role": "user", "content": aggregated_text}], attachments,
                    first_input_id=first_input_id,
                ):
                    if not flow_outcome.requires_human_handoff:
                        investigation_job.apply_snapshot(proposed_job)
                        persist_ticket_state(channel_id)
                    return

                try:
                    reply_view = StopBotView() if not should_stop_processing else None
                    self._ticket_drafts.pop(channel_id, None)
                    await send_long_message(channel, final_reply, view=reply_view)
                    deferred_ticket_reply_input_ids.pop(channel_id, None)
                    started_at = discord.utils.snowflake_time(first_input_id) if first_input_id is not None else None
                    stats.record_reply("ticket_auto_replies", started_at, ticket_id=channel_id)
                    if proposed_job is not None and not handoff_state_committed:
                        investigation_job.apply_snapshot(proposed_job)
                        if proposed_history is not None:
                            replace_ticket_history(channel_id, proposed_history)
                    _retire_uncommitted_ticket_payload(channel_id)
                    if stop_reason == "boundary_stop":
                        reset_ticket_channel_for_terminal_reply(channel_id)
                    if channel_id in bug_report_debounce_channels:
                        bug_report_debounce_channels.discard(channel_id)
                        logging.info("Cleared bug-report debounce flag for channel %s", channel_id)
                    last_bot_reply_ts_by_channel[channel_id] = datetime.now(timezone.utc)
                    logging.info(f"Sent ticket reply/replies in channel {channel_id}. Stop processing flag: {should_stop_processing}")
                    if should_stop_processing and channel_id not in stopped_channels:
                        mark_ticket_channel_stopped(
                            channel_id,
                            reason=stop_reason or "runtime_error",
                        )
                        logging.info(f"Added channel {channel_id} to stopped channels due to error/handoff tag.")
                    elif not should_stop_processing:
                        persist_ticket_state(channel_id)
                except discord.Forbidden:
                    logging.error(f"Missing permissions to send message in channel {channel_id}")
                    if not handoff_state_committed:
                        reset_ticket_codex_session(channel_id)
                        mark_ticket_channel_stopped(
                            channel_id,
                            reason="runtime_error",
                        )
                except Exception as e:
                    logging.error(f"Unexpected error occurred during or after calling send_long_message for channel {channel_id}: {e}", exc_info=True)
                    if not handoff_state_committed:
                        reset_ticket_codex_session(channel_id)
                        mark_ticket_channel_stopped(
                            channel_id,
                            reason="runtime_error",
                        )
                    try:
                        await channel.send(
                            (
                                "Your request reached the support team, but I couldn't "
                                "deliver my complete response here. You can add more "
                                "details while you wait."
                                if handoff_state_committed
                                else (
                                    "I couldn't deliver my complete response. Please continue "
                                    "with the support team here."
                                )
                            ),
                            suppress_embeds=True,
                        )
                    except Exception:
                        logging.warning(
                            "Could not send delivery-failure notice in ticket %s.",
                            channel_id,
                            exc_info=True,
                        )
        except asyncio.CancelledError:
            logging.info(f"Processing task for channel {channel_id} cancelled mid-run.")
            return
        finally:
            if self._ticket_drafts.get(channel_id) is draft:
                self._ticket_drafts.pop(channel_id, None)
            active_payload = active_ticket_payloads.get(channel_id)
            if active_payload is not None and active_payload[0] is current_task:
                active_ticket_payloads.pop(channel_id, None)
            _retire_uncommitted_ticket_payload(channel_id)
            self._finish_ticket_task(
                channel_id=channel_id,
                current_task=current_task,
                run_context=run_context,
                retrying_revision=draft is not None and draft.revised,
            )

    async def on_guild_channel_delete(self, channel: discord.abc.GuildChannel):
        await self.telegram_handoffs.public.discard_channel(channel.id)
        await clear_deleted_ticket_channel(channel)

    def _revise_ticket_sources(self, channel_id: int, ids: set[int], edit: discord.RawMessageUpdateEvent | None = None) -> None:
        if self._ticket_category_id(channel_id) is not None:
            hydrate_ticket_state(channel_id)
        if channel_id in stopped_channels:
            return
        if read := self._initial_ticket_reads.get(channel_id):
            read.revisions.append((ids, edit))
        draft = self._ticket_drafts.get(channel_id)
        queued = pending_ticket_sources.get(channel_id, [])
        changed = False
        for source in [*(draft.sources if draft else []), *queued]:
            if source.message_id not in ids:
                continue
            changed |= self._revise_ticket_source(source, edit)
        if changed:
            if draft:
                draft.revised = True
                draft.restore_intake(channel_id)
                text, attachments = _ticket_source_payload(draft.sources)
                for payloads in (active_ticket_payloads, uncommitted_ticket_payloads):
                    if (payload := payloads.get(channel_id)) and payload[0] is draft.task:
                        payloads[channel_id] = (payload[0], text, attachments)
            _set_pending_ticket_sources(channel_id, queued)
            persist_ticket_state(channel_id)

    @staticmethod
    def _revise_ticket_source(source: TicketInputSource, edit: discord.RawMessageUpdateEvent | None) -> bool:
        if edit is None:
            content, attachments = "", []
        else:
            edited_at = getattr(edit.message, "edited_at", None)
            if edited_at is not None:
                if source.edited_at is not None and edited_at <= source.edited_at:
                    return False
                source.edited_at = edited_at
            content = source.content
            if "content" in edit.data and not source.carried_attachment:
                content = (edit.message.content or "").strip()
            attachments = _attachment_payloads_from_message(edit.message) if "attachments" in edit.data else source.attachments
        if content == source.content and _attachment_identity(attachments) == _attachment_identity(source.attachments):
            return False
        source.content, source.attachments = content, attachments
        return True

    def _apply_initial_ticket_revisions(self, read: _InitialTicketRead, sources: dict[int, TicketInputSource]) -> None:
        for ids, edit in read.revisions:
            for message_id in ids & sources.keys():
                self._revise_ticket_source(sources[message_id], edit)

    async def on_raw_message_edit(self, payload: discord.RawMessageUpdateEvent):
        self._revise_ticket_sources(payload.channel_id, {payload.message_id}, payload)

    async def on_raw_message_delete(self, payload: discord.RawMessageDeleteEvent):
        self._revise_ticket_sources(payload.channel_id, {payload.message_id})
        await self.telegram_handoffs.public.discard_message(payload.message_id)

    async def on_raw_bulk_message_delete(self, payload: discord.RawBulkMessageDeleteEvent):
        self._revise_ticket_sources(payload.channel_id, payload.message_ids)
        for message_id in payload.message_ids:
            await self.telegram_handoffs.public.discard_message(message_id)

    async def on_raw_thread_delete(self, payload: discord.RawThreadDeleteEvent):
        await self.telegram_handoffs.public.discard_channel(payload.thread_id)


def _build_discord_intents() -> discord.Intents:
    intents = discord.Intents.default()
    intents.message_content = True
    intents.guilds = True
    intents.messages = True
    return intents


def _reload_runtime_env_and_config() -> None:
    load_dotenv(config.BASE_DIR / ".env", override=True)
    importlib.reload(config)


def _run_ticket_bot_once() -> None:
    config.validate_runtime_environment_config()
    config.validate_ticket_execution_runtime_config()
    stats.enable_recording()
    client = TicketBot(intents=_build_discord_intents())
    client.run(config.DISCORD_BOT_TOKEN, log_handler=None)


def _run_ticket_bot_with_fatal_startup_backoff() -> None:
    while True:
        _reload_runtime_env_and_config()
        try:
            _run_ticket_bot_once()
            return
        except (
            discord.errors.LoginFailure,
            discord.errors.PrivilegedIntentsRequired,
        ):
            backoff_seconds = max(
                float(config.DISCORD_FATAL_STARTUP_BACKOFF_SECONDS or 0.0),
                60.0,
            )
            logging.critical(
                "Fatal Discord startup failure. Backing off for %.0f seconds before retrying.",
                backoff_seconds,
                exc_info=True,
            )
            time.sleep(backoff_seconds)


# Run the Bot
if __name__ == "__main__":
    _run_ticket_bot_with_fatal_startup_backoff()
