from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Literal

from ysupport import config
from ysupport.execution.codex_support_sessions import CodexSupportSessionManager

try:
    from agents import TResponseInputItem
except ModuleNotFoundError:
    TResponseInputItem = dict[str, Any]


SpecialtyKey = Literal["data", "docs", "bug"]
TeamHandoffNoticeStatus = Literal[
    "opening",
    "opening_uncertain",
    "activating",
    "open",
    "pending_delivery",
    "posting",
    "posting_team_reply",
    "review",
    "delivered_pending_close",
    "dismissed_pending_edit",
    "awaiting_user",
    "forwarding_answer",
]
InvestigationMode = Literal[
    "idle",
    "collecting",
    "investigating",
    "waiting_for_user",
    "escalated_to_human",
]
TicketStopReason = Literal["manual_stop", "staff_takeover", "boundary_stop", "runtime_error"]


# State & Context Definitions
@dataclass
class BotRunContext:
    channel_id: int
    category_id: Optional[int] = None
    is_public_trigger: bool = False
    conversation_owner_id: Optional[int] = None
    public_handoff_message_id: Optional[int] = None
    project_context: Literal["yearn", "unknown"] = "unknown"
    initial_button_intent: Optional[str] = None
    repo_search_calls: int = 0
    repo_fetch_calls: int = 0
    repo_searches_without_fetch: int = 0
    repo_last_search_query: Optional[str] = None
    repo_last_search_artifact_refs: List[str] = field(default_factory=list)


# State Management for Public Conversations
@dataclass
class PublicConversation:
    """Stores the state for a temporary public conversation."""
    history: List[TResponseInputItem]
    last_interaction_time: datetime
    investigation_job: "TicketInvestigationJob | None" = None


@dataclass
class InvestigationEvidence:
    wallet: Optional[str] = None
    chain: Optional[str] = None
    tx_hashes: List[str] = field(default_factory=list)
    tx_chains: dict[str, str | None] = field(default_factory=dict)
    withdrawal_tx_hash: str | None = None
    withdrawal_target_chain: Optional[str] = None
    withdrawal_target_vault: Optional[str] = None


@dataclass(frozen=True)
class QueuedTelegramReply:
    message_id: int
    text: str
    reference: str | None = None
    source_id: int | None = None


@dataclass(frozen=True)
class OpeningTeamHandoff:
    summary: str
    support_reply: str
    verified_evidence: list[str]
    discord_reply_id: int | None
    source_ids: list[int] = field(default_factory=list)
    revised: bool = False


@dataclass
class TeamHandoffNotice:
    telegram_chat_id: str
    telegram_message_id: int
    reason: str
    message_text: str | None = None
    status: TeamHandoffNoticeStatus = "open"
    pending_reply_text: Optional[str] = None
    followup_attachments: List[Dict[str, Any]] = field(default_factory=list)
    discord_input_ids: list[int] = field(default_factory=list)
    delivery_digest: str | None = None
    delivery_after_id: int | None = None
    delivery_source_id: int | None = None
    telegram_reply_id: int | None = None
    question_id: int | None = None
    answer_id: int | None = None
    followup_telegram_ids: list[int] = field(default_factory=list)
    unconfirmed_answer_ids: list[int] = field(default_factory=list)
    delivery_action: str | None = None
    next_staff_action: str | None = None
    pending_reply_reference: str | None = None
    pending_reply_source_id: int | None = None
    queued_replies: list[QueuedTelegramReply] = field(default_factory=list)
    requester_update_ids: list[int] = field(default_factory=list)
    relayed_requester_id: int = 0
    requester_history_after_id: int | None = None
    catch_up_requester_history: bool = False
    opening: OpeningTeamHandoff | None = None


@dataclass
class TicketInvestigationJob:
    channel_id: int
    requested_intent: Optional[str] = None
    mode: InvestigationMode = "idle"
    current_specialty: Optional[SpecialtyKey] = None
    last_specialty: Optional[SpecialtyKey] = None
    evidence: InvestigationEvidence = field(default_factory=InvestigationEvidence)

    def record_requested_intent(self, intent: Optional[str]) -> None:
        self.requested_intent = intent

    def begin_collecting(self, intent: Optional[str] = None) -> None:
        if intent is not None:
            self.record_requested_intent(intent)
        self.mode = "collecting"

    def begin_investigating(self) -> None:
        self.mode = "investigating"

    def mark_waiting_for_user(self) -> None:
        self.mode = "waiting_for_user"

    def mark_escalated_to_human(self) -> None:
        self.mode = "escalated_to_human"

    def clear_current_specialty(self) -> None:
        self.current_specialty = None

    def complete_specialist_turn(self, specialty: Optional[SpecialtyKey]) -> None:
        if specialty in {"data", "docs", "bug"}:
            self.last_specialty = specialty
            self.current_specialty = specialty
            if specialty != "data":
                self.clear_withdrawal_target()
            return
        self.clear_withdrawal_target()
        self.clear_current_specialty()

    def remember_wallet(self, wallet: str) -> None:
        self.evidence.wallet = wallet

    def remember_chain(self, chain: str) -> None:
        self.evidence.chain = chain

    def remember_tx_hash(self, tx_hash: str) -> None:
        if tx_hash not in self.evidence.tx_hashes:
            self.evidence.tx_hashes.append(tx_hash)

    def remember_withdrawal_target(self, chain: str, vault: str) -> None:
        self.evidence.withdrawal_target_chain = chain
        self.evidence.withdrawal_target_vault = vault

    def clear_withdrawal_target(self) -> None:
        self.evidence.withdrawal_target_chain = None
        self.evidence.withdrawal_target_vault = None

    def apply_snapshot(self, other: "TicketInvestigationJob") -> None:
        self.requested_intent = other.requested_intent
        self.mode = other.mode
        self.current_specialty = other.current_specialty
        self.last_specialty = other.last_specialty
        self.evidence.wallet = other.evidence.wallet
        self.evidence.chain = other.evidence.chain
        self.evidence.tx_hashes = list(other.evidence.tx_hashes)
        self.evidence.tx_chains = dict(other.evidence.tx_chains)
        self.evidence.withdrawal_tx_hash = other.evidence.withdrawal_tx_hash
        self.evidence.withdrawal_target_chain = other.evidence.withdrawal_target_chain
        self.evidence.withdrawal_target_vault = other.evidence.withdrawal_target_vault


@dataclass
class TicketInputSource:
    message_id: int | None
    content: str
    attachments: list[dict[str, Any]]
    carried_attachment: bool = False
    edited_at: datetime | None = None

    @property
    def text(self) -> str:
        if self.carried_attachment:
            return ""
        return self.content or ("(attachment only)" if self.message_id is not None and self.attachments else "")


@dataclass(frozen=True)
class PendingBusinessRedirect:
    text: str | None
    rejected: bool = False
    earlier_texts: tuple[str | None, ...] = ()


# Globals
stopped_channels: set[int] = set()
stop_reasons_by_channel: Dict[int, TicketStopReason] = {}
conversation_threads: Dict[int, List[TResponseInputItem]] = {}
history_discord_offsets_by_channel: dict[int, dict[int, int]] = {}
pending_messages: Dict[int, str] = {}
pending_attachments_by_channel: Dict[int, List[Dict[str, Any]]] = {}
pending_ticket_sources: dict[int, list[TicketInputSource]] = {}
deferred_ticket_reply_input_ids: dict[int, int] = {}
pending_tasks: Dict[int, asyncio.Task] = {}
handoff_delivery_tasks: Dict[int, asyncio.Task[bool]] = {}
active_ticket_executor_tasks: Dict[int, asyncio.Task] = {}
active_ticket_payloads: Dict[
    int,
    tuple[asyncio.Task, str, List[Dict[str, Any]]],
] = {}
# Completed input awaiting reply, deferred-history or handoff commit.
uncommitted_ticket_payloads: Dict[
    int,
    tuple[asyncio.Task, str, List[Dict[str, Any]]],
] = {}
channels_awaiting_initial_button_press: set[int] = set()
pending_business_redirects: dict[int, PendingBusinessRedirect] = {}
initial_ticket_prompt_by_channel: dict[int, Literal["pending", "ready", "reminded"]] = {}
initial_ticket_message_ids: dict[int, set[int]] = {}
restored_initial_ticket_message_ids: dict[int, set[int]] = {}
channel_intent_after_button: Dict[int, str] = {}
bug_report_debounce_channels: set[int] = set()

public_conversations: Dict[int, PublicConversation] = {}

ticket_investigation_jobs: Dict[int, TicketInvestigationJob] = {}


async def cancel_pending_ticket_task(channel_id: int) -> bool:
    task = pending_tasks.pop(channel_id, None)
    if task is None:
        return False
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    return True


async def cancel_handoff_delivery(channel_id: int) -> bool:
    task = handoff_delivery_tasks.pop(channel_id, None)
    if task is None:
        return False
    task.cancel()
    if task is not asyncio.current_task():
        await asyncio.gather(task, return_exceptions=True)
    return True

# Last known wallet address per channel (checksummed)
last_wallet_by_channel: Dict[int, str] = {}

# Pending confirmation for a new wallet address per channel
pending_wallet_confirmation_by_channel: Dict[int, str] = {}

# Timestamp of the last bot reply per channel
last_bot_reply_ts_by_channel: Dict[int, datetime] = {}

# Ticket opener / customer associated with the ticket channel
ticket_owner_user_id_by_channel: Dict[int, int] = {}
team_handoff_notice_by_channel: Dict[int, TeamHandoffNotice] = {}
reopenable_handoff_by_channel: dict[int, int] = {}

_DISCORD_STATE_ROOT = Path(config.TICKET_EXECUTION_STATE_ROOT) / "discord_state"
_TICKET_STATE_DIR = _DISCORD_STATE_ROOT / "tickets"
_PUBLIC_STATE_DIR = _DISCORD_STATE_ROOT / "public"
_TELEGRAM_STATE_PATH = _DISCORD_STATE_ROOT / "telegram_state.json"


def get_or_create_ticket_investigation_job(channel_id: int) -> TicketInvestigationJob:
    job = ticket_investigation_jobs.get(channel_id)
    if job is None:
        job = TicketInvestigationJob(channel_id=channel_id)
        ticket_investigation_jobs[channel_id] = job
    return job


def mark_ticket_awaiting_initial_button(channel_id: int) -> None:
    channels_awaiting_initial_button_press.add(channel_id)
    initial_ticket_prompt_by_channel[channel_id] = "pending"
    persist_ticket_state(channel_id)


def save_business_redirect(channel_id: int, redirect: PendingBusinessRedirect) -> None:
    previous = pending_business_redirects.get(channel_id)
    pending_business_redirects[channel_id] = redirect
    if persist_ticket_state(channel_id):
        return
    if previous is not None:
        pending_business_redirects[channel_id] = previous
    else:
        pending_business_redirects.pop(channel_id)
    raise OSError("Could not save the pending business redirect.")


def complete_business_redirect(channel_id: int) -> None:
    prompt = initial_ticket_prompt_by_channel.pop(channel_id, None)
    first_input_id = deferred_ticket_reply_input_ids.get(channel_id)
    channels_awaiting_initial_button_press.discard(channel_id)
    redirect = pending_business_redirects.pop(channel_id)
    if mark_ticket_channel_stopped(channel_id, reason="boundary_stop"):
        return
    stopped_channels.discard(channel_id)
    stop_reasons_by_channel.pop(channel_id, None)
    channels_awaiting_initial_button_press.add(channel_id)
    pending_business_redirects[channel_id] = redirect
    if prompt is not None:
        initial_ticket_prompt_by_channel[channel_id] = prompt
    if first_input_id is not None:
        deferred_ticket_reply_input_ids[channel_id] = first_input_id
    raise OSError("Could not save the completed business redirect.")


def apply_initial_button_intent(
    channel_id: int,
    intent_category: str,
    *,
    investigation_mode: InvestigationMode,
    bug_report_debounce: bool = False,
) -> TicketInvestigationJob:
    channels_awaiting_initial_button_press.discard(channel_id)
    prompt = initial_ticket_prompt_by_channel.pop(channel_id, None)
    channel_intent_after_button[channel_id] = intent_category
    previous_job = ticket_investigation_jobs.get(channel_id)
    job = deepcopy(previous_job) if previous_job is not None else TicketInvestigationJob(channel_id=channel_id)
    ticket_investigation_jobs[channel_id] = job
    job.record_requested_intent(intent_category)
    if investigation_mode == "collecting":
        job.begin_collecting()
    elif investigation_mode == "waiting_for_user":
        job.mark_waiting_for_user()
    elif investigation_mode == "escalated_to_human":
        job.mark_escalated_to_human()
    if bug_report_debounce:
        bug_report_debounce_channels.add(channel_id)
    else:
        bug_report_debounce_channels.discard(channel_id)
    redirect = pending_business_redirects.pop(channel_id, None)
    if persist_ticket_state(channel_id):
        return job
    channels_awaiting_initial_button_press.add(channel_id)
    if redirect is not None:
        pending_business_redirects[channel_id] = redirect
    if prompt is not None:
        initial_ticket_prompt_by_channel[channel_id] = prompt
    channel_intent_after_button.pop(channel_id, None)
    bug_report_debounce_channels.discard(channel_id)
    if previous_job is None:
        ticket_investigation_jobs.pop(channel_id, None)
    else:
        ticket_investigation_jobs[channel_id] = previous_job
    raise OSError("Could not save the initial ticket selection.")


def claim_initial_ticket_input(channel_id: int) -> bool:
    intent = channel_intent_after_button.pop(channel_id, None)
    if intent is None or persist_ticket_state(channel_id):
        restored_initial_ticket_message_ids.pop(channel_id, None)
        return True
    channel_intent_after_button[channel_id] = intent
    return False


def clear_ticket_investigation_job(channel_id: int) -> None:
    ticket_investigation_jobs.pop(channel_id, None)


def hydrate_ticket_state(channel_id: int, *, payload: dict[str, Any] | None = None) -> None:
    if _ticket_state_is_loaded(channel_id):
        return
    if payload is None:
        payload = _read_json(_TICKET_STATE_DIR / f"{channel_id}.json")
    if payload is None:
        return
    conversation_threads[channel_id] = list(payload.get("history", []))
    job_payload = payload.get("investigation_job")
    if isinstance(job_payload, dict):
        ticket_investigation_jobs[channel_id] = _deserialize_investigation_job(job_payload)
    wallet = payload.get("last_wallet")
    if wallet:
        last_wallet_by_channel[channel_id] = wallet
        investigation_job = ticket_investigation_jobs.get(channel_id)
        if investigation_job is not None:
            investigation_job.remember_wallet(wallet)
    pending_wallet = payload.get("pending_wallet_confirmation")
    if pending_wallet:
        pending_wallet_confirmation_by_channel[channel_id] = pending_wallet
    last_reply_at = _parse_datetime(payload.get("last_bot_reply_at"))
    if last_reply_at is not None:
        last_bot_reply_ts_by_channel[channel_id] = last_reply_at
    ticket_owner_user_id = payload.get("ticket_owner_user_id")
    if ticket_owner_user_id is not None:
        ticket_owner_user_id_by_channel[channel_id] = int(ticket_owner_user_id)
    if payload.get("stopped"):
        stopped_channels.add(channel_id)
        stop_reason = payload.get("stop_reason")
        if isinstance(stop_reason, str) and stop_reason in {
            "manual_stop",
            "staff_takeover",
            "boundary_stop",
            "runtime_error",
        }:
            stop_reasons_by_channel[channel_id] = stop_reason
    if payload.get("awaiting_initial_button_press"):
        channels_awaiting_initial_button_press.add(channel_id)
        if channel_id not in stopped_channels and payload.get("business_redirect_pending") is True:
            text = payload.get("business_redirect_text")
            earlier_texts = payload.get("business_redirect_earlier_texts")
            pending_business_redirects[channel_id] = PendingBusinessRedirect(
                text=text if isinstance(text, str) and text else None,
                rejected=payload.get("business_redirect_rejected") is True,
                earlier_texts=tuple(
                    value for value in earlier_texts if value is None or (isinstance(value, str) and value)
                ) if isinstance(earlier_texts, list) else (),
            )
        prompt = payload.get("initial_ticket_prompt")
        initial_ticket_prompt_by_channel[channel_id] = prompt if prompt in ("pending", "ready", "reminded") else "ready"
    message_ids = payload.get("initial_ticket_message_ids")
    if isinstance(message_ids, list):
        initial_ticket_message_ids[channel_id] = {value for value in message_ids if type(value) is int}
    intent = payload.get("channel_intent_after_button")
    if intent:
        channel_intent_after_button[channel_id] = intent
    if payload.get("bug_report_debounce"):
        bug_report_debounce_channels.add(channel_id)
    handoff_payload = payload.get("team_handoff_notice")
    unfinished = payload.get("pending_ticket_input")
    if isinstance(unfinished, dict):
        text = unfinished.get("text")
        staff_owned = stop_reasons_by_channel.get(channel_id) == "staff_takeover"
        if not payload.get("stopped") or staff_owned and (not text or isinstance(handoff_payload, dict)):
            pending_attachments_by_channel[channel_id] = list(unfinished.get("attachments", []))
            if text:
                pending_messages[channel_id] = str(text)
                if (intent or isinstance(handoff_payload, dict)) and (
                    sources := _deserialize_queued_ticket_sources(unfinished.get("sources"))
                ):
                    pending_ticket_sources[channel_id] = sources
                    if intent and not isinstance(handoff_payload, dict):
                        source_ids = {source.message_id for source in sources if source.message_id is not None}
                        restored_initial_ticket_message_ids[channel_id] = source_ids
                        initial_ticket_message_ids.setdefault(channel_id, set()).update(source_ids)
                first_input_id = unfinished.get("first_input_id")
                if type(first_input_id) is int and first_input_id > 0:
                    deferred_ticket_reply_input_ids[channel_id] = first_input_id
                reset_ticket_codex_session(channel_id)
    history_offsets = payload.get("history_discord_offsets")
    reopenable_handoff = payload.get("reopenable_handoff")
    if type(reopenable_handoff) is int and reopenable_handoff > 0:
        reopenable_handoff_by_channel[channel_id] = reopenable_handoff
    if isinstance(handoff_payload, dict):
        handoff_message_id = handoff_payload.get("telegram_message_id")
        handoff_chat_id = handoff_payload.get("telegram_chat_id")
        if history_offsets is None and handoff_payload.get("status") != "delivered_pending_close":
            history_offsets = handoff_payload.get("discord_history_offsets")
        opening = handoff_payload.get("opening")
        if handoff_message_id is not None and (handoff_chat_id or isinstance(opening, dict)):
            team_handoff_notice_by_channel[channel_id] = TeamHandoffNotice(
                telegram_chat_id=str(handoff_chat_id),
                telegram_message_id=int(handoff_message_id),
                reason=str(handoff_payload.get("reason") or ""),
                message_text=_normalize_optional_text(handoff_payload.get("message_text")),
                status=str(handoff_payload.get("status") or "open"),
                pending_reply_text=handoff_payload.get("pending_reply_text"),
                followup_attachments=[
                    dict(attachment)
                    for attachment in handoff_payload.get("followup_attachments", [])
                    if isinstance(attachment, dict)
                ],
                discord_input_ids=[
                    message_id for message_id in handoff_payload.get(
                        "discord_input_ids", [handoff_payload.get("latest_discord_input_id")]
                    )
                    if type(message_id) is int
                ],
                delivery_digest=handoff_payload.get("delivery_digest"),
                delivery_after_id=handoff_payload.get("delivery_after_id"),
                delivery_source_id=handoff_payload.get("delivery_source_id"),
                telegram_reply_id=handoff_payload.get("telegram_reply_id"),
                question_id=handoff_payload.get("question_id"),
                answer_id=handoff_payload.get("answer_id"),
                followup_telegram_ids=[ident for ident in handoff_payload.get("followup_telegram_ids", [])
                                       if type(ident) is int],
                unconfirmed_answer_ids=[ident for ident in handoff_payload.get("unconfirmed_answer_ids", [])
                                        if type(ident) is int],
                delivery_action=handoff_payload.get("delivery_action"),
                next_staff_action=_normalize_optional_text(handoff_payload.get("next_staff_action")),
                pending_reply_reference=_normalize_optional_text(handoff_payload.get("pending_reply_reference")),
                pending_reply_source_id=handoff_payload.get("pending_reply_source_id"),
                opening=OpeningTeamHandoff(
                    summary=opening.get("summary", ""),
                    support_reply=opening.get("support_reply", ""),
                    verified_evidence=list(opening.get("verified_evidence", [])),
                    discord_reply_id=opening.get("discord_reply_id"),
                    source_ids=[ident for ident in opening.get("source_ids", []) if type(ident) is int],
                    revised=opening.get("revised") is True,
                ) if isinstance(opening, dict) else None,
                requester_update_ids=[ident for ident in handoff_payload.get("requester_update_ids", [])
                                      if type(ident) is int],
                relayed_requester_id=handoff_payload.get("relayed_requester_id") or 0,
                requester_history_after_id=(
                    cursor if type(cursor := handoff_payload.get("requester_history_after_id")) is int else None
                ),
                catch_up_requester_history=True,
                queued_replies=[
                    QueuedTelegramReply(
                        row["message_id"], row["text"], _normalize_optional_text(row.get("reference")),
                        row["source_id"] if type(row.get("source_id")) is int else None,
                    )
                    for row in handoff_payload.get("queued_replies", [])
                    if isinstance(row, dict) and type(row.get("message_id")) is int and isinstance(row.get("text"), str)
                ],
            )
    if isinstance(history_offsets, dict):
        count = len(conversation_threads[channel_id])
        offsets = {int(message_id): offset for message_id, offset in history_offsets.items()
                   if message_id.isdecimal() and type(offset) is int and 0 <= offset < count}
        if offsets:
            history_discord_offsets_by_channel[channel_id] = offsets


def hydrate_persisted_ticket_work() -> tuple[int, list[int]]:
    handoffs = 0
    queued_channels = []
    for path in sorted(_TICKET_STATE_DIR.glob("*.json")):
        payload = _read_json(path)
        if payload is None or not path.stem.isdecimal():
            continue
        handoff = isinstance(payload.get("team_handoff_notice"), dict)
        unfinished = payload.get("pending_ticket_input")
        queued = (
            not handoff and not payload.get("stopped") and not payload.get("awaiting_initial_button_press")
            and payload.get("channel_intent_after_button")
            and isinstance(unfinished, dict) and unfinished.get("text") and unfinished.get("sources")
        )
        if not (handoff or queued):
            continue
        channel_id = int(path.stem)
        hydrate_ticket_state(channel_id, payload=payload)
        if channel_id in team_handoff_notice_by_channel:
            handoffs += 1
        elif queued and pending_ticket_sources.get(channel_id):
            queued_channels.append(channel_id)
    return handoffs, queued_channels


def _deserialize_queued_ticket_sources(rows: Any) -> list[TicketInputSource]:
    if not isinstance(rows, list):
        return []
    sources = []
    for row in rows:
        if not (
            isinstance(row, dict) and type(row.get("message_id")) is int and row["message_id"] > 0
            and isinstance(row.get("content"), str) and isinstance(row.get("attachments"), list)
            and all(isinstance(attachment, dict) for attachment in row["attachments"])
        ):
            return []
        timestamp = row.get("edited_at")
        edited_at = _parse_datetime(timestamp) if isinstance(timestamp, str) else None
        sources.append(TicketInputSource(
            row["message_id"], row["content"], row["attachments"],
            edited_at=edited_at if edited_at is not None and edited_at.tzinfo is not None else None,
        ))
    return sources


def _unfinished_ticket_input(channel_id: int) -> dict[str, Any] | None:
    active = active_ticket_payloads.get(channel_id) or uncommitted_ticket_payloads.get(channel_id)
    text = active[1] if active is not None else ""
    attachments = list(active[2]) if active is not None else []
    queued = pending_messages.get(channel_id)
    if queued:
        text = f"{text}\n{queued}" if text else queued
    attachments.extend(pending_attachments_by_channel.get(channel_id, []))
    if not text and not attachments:
        return None
    payload = {"text": text, "attachments": attachments}
    if text and (first_input_id := deferred_ticket_reply_input_ids.get(channel_id)) is not None:
        payload["first_input_id"] = first_input_id
    if active is None and (channel_id in channel_intent_after_button or channel_id in team_handoff_notice_by_channel):
        sources = pending_ticket_sources.get(channel_id, [])
        if sources and all(source.message_id is not None and not source.carried_attachment for source in sources):
            payload["sources"] = [
                {"message_id": source.message_id, "content": source.content, "attachments": source.attachments,
                 "edited_at": _format_datetime(source.edited_at)}
                for source in sources
            ]
    return payload


def persist_ticket_state(channel_id: int) -> bool:
    if not _ensure_state_dirs():
        return False
    payload = {
        "channel_id": channel_id,
        "history": list(conversation_threads.get(channel_id, [])),
        "history_discord_offsets": history_discord_offsets_by_channel.get(channel_id, {}),
        "pending_ticket_input": _unfinished_ticket_input(channel_id),
        "investigation_job": _serialize_investigation_job(
            ticket_investigation_jobs.get(channel_id)
        ),
        "last_wallet": last_wallet_by_channel.get(channel_id),
        "pending_wallet_confirmation": pending_wallet_confirmation_by_channel.get(channel_id),
        "last_bot_reply_at": _format_datetime(last_bot_reply_ts_by_channel.get(channel_id)),
        "ticket_owner_user_id": ticket_owner_user_id_by_channel.get(channel_id),
        "stopped": channel_id in stopped_channels,
        "stop_reason": stop_reasons_by_channel.get(channel_id),
        "awaiting_initial_button_press": channel_id in channels_awaiting_initial_button_press,
        "channel_intent_after_button": channel_intent_after_button.get(channel_id),
        "bug_report_debounce": channel_id in bug_report_debounce_channels,
        "team_handoff_notice": _serialize_team_handoff_notice(
            team_handoff_notice_by_channel.get(channel_id)
        ),
    }
    if prompt := initial_ticket_prompt_by_channel.get(channel_id):
        payload["initial_ticket_prompt"] = prompt
    redirect = pending_business_redirects.get(channel_id)
    if redirect is not None and channel_id not in stopped_channels:
        payload["business_redirect_pending"] = True
        if redirect.text is not None:
            payload["business_redirect_text"] = redirect.text
        if redirect.rejected:
            payload["business_redirect_rejected"] = True
        if redirect.earlier_texts:
            payload["business_redirect_earlier_texts"] = list(redirect.earlier_texts)
    if message_ids := initial_ticket_message_ids.get(channel_id):
        payload["initial_ticket_message_ids"] = sorted(message_ids)
    if reopenable_handoff := reopenable_handoff_by_channel.get(channel_id):
        payload["reopenable_handoff"] = reopenable_handoff
    return _write_json(_TICKET_STATE_DIR / f"{channel_id}.json", payload)


def replace_ticket_history(
    channel_id: int,
    history: list[TResponseInputItem],
    *,
    discord_offsets: dict[int, int] | None = None,
) -> None:
    if discord_offsets is None and (previous := history_discord_offsets_by_channel.get(channel_id)):
        saved = conversation_threads.get(channel_id, [])
        prefix = next((index for index, (old, new) in enumerate(zip(saved, history)) if old != new),
                      min(len(saved), len(history)))
        discord_offsets = {message_id: index for message_id, index in previous.items() if index < prefix}
    if discord_offsets:
        history_discord_offsets_by_channel[channel_id] = discord_offsets
    else:
        history_discord_offsets_by_channel.pop(channel_id, None)
    conversation_threads[channel_id] = history


def clear_ticket_channel_state(
    channel_id: int,
    *,
    keep_stopped: bool = False,
    stop_reason: TicketStopReason | None = None,
    preserve_ticket_owner: bool = False,
    preserve_history: bool = False,
    delete_persisted: bool = False,
) -> bool:
    preserved_ticket_owner_user_id = (
        ticket_owner_user_id_by_channel.get(channel_id)
        if keep_stopped or preserve_ticket_owner
        else None
    )
    preserved_stop_reason = (
        stop_reason or stop_reasons_by_channel.get(channel_id) or "manual_stop"
        if keep_stopped
        else None
    )
    if not preserve_history:
        conversation_threads.pop(channel_id, None)
        history_discord_offsets_by_channel.pop(channel_id, None)
    ticket_investigation_jobs.pop(channel_id, None)
    pending_messages.pop(channel_id, None)
    pending_attachments_by_channel.pop(channel_id, None)
    pending_ticket_sources.pop(channel_id, None)
    deferred_ticket_reply_input_ids.pop(channel_id, None)
    active_ticket_executor_tasks.pop(channel_id, None)
    active_ticket_payloads.pop(channel_id, None)
    uncommitted_ticket_payloads.pop(channel_id, None)
    last_wallet_by_channel.pop(channel_id, None)
    pending_wallet_confirmation_by_channel.pop(channel_id, None)
    last_bot_reply_ts_by_channel.pop(channel_id, None)
    ticket_owner_user_id_by_channel.pop(channel_id, None)
    notice = team_handoff_notice_by_channel.get(channel_id)
    if not (keep_stopped and notice is not None and notice.status == "dismissed_pending_edit"):
        team_handoff_notice_by_channel.pop(channel_id, None)
    reopenable_handoff_by_channel.pop(channel_id, None)
    channels_awaiting_initial_button_press.discard(channel_id)
    pending_business_redirects.pop(channel_id, None)
    initial_ticket_prompt_by_channel.pop(channel_id, None)
    initial_ticket_message_ids.pop(channel_id, None)
    restored_initial_ticket_message_ids.pop(channel_id, None)
    channel_intent_after_button.pop(channel_id, None)
    bug_report_debounce_channels.discard(channel_id)
    if keep_stopped:
        stopped_channels.add(channel_id)
        if preserved_stop_reason is not None:
            stop_reasons_by_channel[channel_id] = preserved_stop_reason
    else:
        stopped_channels.discard(channel_id)
        stop_reasons_by_channel.pop(channel_id, None)
    if preserved_ticket_owner_user_id is not None:
        ticket_owner_user_id_by_channel[channel_id] = preserved_ticket_owner_user_id
    if delete_persisted:
        deleted = _safe_unlink(_TICKET_STATE_DIR / f"{channel_id}.json")
        reset_ticket_codex_session(channel_id)
        return deleted
    persisted = persist_ticket_state(channel_id)
    reset_ticket_codex_session(channel_id)
    return persisted


def reset_ticket_channel_for_terminal_reply(channel_id: int) -> None:
    clear_ticket_channel_state(
        channel_id,
        keep_stopped=False,
        preserve_ticket_owner=True,
        delete_persisted=True,
    )


def stop_ticket_channel(
    channel_id: int,
    *,
    reason: TicketStopReason = "manual_stop",
    preserve_history: bool = False,
) -> bool:
    return clear_ticket_channel_state(
        channel_id,
        keep_stopped=True,
        stop_reason=reason,
        preserve_history=preserve_history,
        delete_persisted=False,
    )


def mark_ticket_channel_stopped(
    channel_id: int,
    *,
    reason: TicketStopReason = "runtime_error",
) -> bool:
    stopped_channels.add(channel_id)
    stop_reasons_by_channel[channel_id] = reason
    deferred_ticket_reply_input_ids.pop(channel_id, None)
    return persist_ticket_state(channel_id)


def remember_ticket_owner_user_id(channel_id: int, user_id: int) -> None:
    ticket_owner_user_id_by_channel[channel_id] = user_id
    persist_ticket_state(channel_id)


def remember_team_handoff_notice(channel_id: int, notice: TeamHandoffNotice) -> None:
    team_handoff_notice_by_channel[channel_id] = notice
    persist_ticket_state(channel_id)


def retained_handoff_attachments(channel_id: int) -> list[dict[str, Any]]:
    offsets = history_discord_offsets_by_channel.get(channel_id, {})
    return [item for item in pending_attachments_by_channel.get(channel_id, [])
            if item.get("handoff_followup") or item.get("source_message_id") in offsets]


def has_team_handoff_context(channel_id: int) -> bool:
    return channel_id in team_handoff_notice_by_channel or bool(retained_handoff_attachments(channel_id))


def remember_team_handoff_followup(
    channel_id: int,
    attachments: List[Dict[str, Any]],
    *,
    message_id: int | None = None,
    history_item: TResponseInputItem | None = None,
    relay_requester_update: bool = False,
) -> None:
    notice = team_handoff_notice_by_channel.get(channel_id)
    if notice is None or notice.status == "dismissed_pending_edit":
        return
    if history_item is not None:
        history = conversation_threads.setdefault(channel_id, [])
        offsets = history_discord_offsets_by_channel.setdefault(channel_id, {})
        offset = offsets.get(message_id, len(history))
        if offset < len(history):
            history[offset] = history_item
        else:
            if type(message_id) is int:
                offsets[message_id] = len(history)
            history.append(history_item)
    for source_id in [message_id, *(item.get("source_message_id") for item in attachments)]:
        if type(source_id) is int and source_id not in notice.discord_input_ids:
            notice.discord_input_ids.append(source_id)
    if (relay_requester_update and type(message_id) is int and message_id > notice.relayed_requester_id
        and message_id not in notice.requester_update_ids):
        notice.requester_update_ids.append(message_id)
        notice.requester_update_ids.sort()
    seen_urls = {
        str(attachment.get("url") or "").strip()
        for attachment in notice.followup_attachments
    }
    for attachment in attachments:
        url = str(attachment.get("url") or "").strip()
        if not url or url in seen_urls:
            continue
        notice.followup_attachments.append(dict(attachment))
        seen_urls.add(url)
    persist_ticket_state(channel_id)


def clear_team_handoff_notice(channel_id: int, *, reopenable: bool = False) -> bool:
    notice = team_handoff_notice_by_channel.pop(channel_id, None)
    if notice is None:
        return True
    previous = reopenable_handoff_by_channel.get(channel_id)
    if reopenable:
        reopenable_handoff_by_channel[channel_id] = notice.telegram_message_id
    if persist_ticket_state(channel_id):
        return True
    if reopenable:
        if previous is None:
            reopenable_handoff_by_channel.pop(channel_id, None)
        else:
            reopenable_handoff_by_channel[channel_id] = previous
    team_handoff_notice_by_channel[channel_id] = notice
    return False


def mark_team_handoff_notice_delivered(channel_id: int) -> bool:
    notice = team_handoff_notice_by_channel.get(channel_id)
    if notice is None:
        return False
    notice.status = "delivered_pending_close"
    return mark_ticket_channel_stopped(channel_id, reason="staff_takeover")


def is_ticket_waiting_for_team(channel_id: int) -> bool:
    job = ticket_investigation_jobs.get(channel_id)
    if job is None:
        return False
    return job.mode == "escalated_to_human"


def hydrate_public_conversation(author_id: int) -> None:
    if author_id in public_conversations:
        return
    payload = _read_json(_PUBLIC_STATE_DIR / f"{author_id}.json")
    if payload is None:
        return
    public_conversations[author_id] = PublicConversation(
        history=list(payload.get("history", [])),
        last_interaction_time=_parse_datetime(payload.get("last_interaction_time"))
        or datetime.now(timezone.utc),
        investigation_job=_deserialize_investigation_job(payload["investigation_job"])
        if isinstance(payload.get("investigation_job"), dict)
        else None,
    )


def persist_public_conversation(author_id: int) -> None:
    conversation = public_conversations.get(author_id)
    if conversation is None:
        return
    if not _ensure_state_dirs():
        return
    payload = {
        "author_id": author_id,
        "history": list(conversation.history),
        "last_interaction_time": _format_datetime(conversation.last_interaction_time),
        "investigation_job": _serialize_investigation_job(conversation.investigation_job),
    }
    _write_json(_PUBLIC_STATE_DIR / f"{author_id}.json", payload)


def clear_public_conversation(author_id: int) -> None:
    public_conversations.pop(author_id, None)
    _safe_unlink(_PUBLIC_STATE_DIR / f"{author_id}.json")
    reset_public_codex_session(author_id)


def prune_expired_public_conversations(*, now: datetime | None = None) -> int:
    current_time = now or datetime.now(timezone.utc)
    max_age = timedelta(minutes=config.PUBLIC_TRIGGER_TIMEOUT_MINUTES)
    author_ids = set(public_conversations)
    if _PUBLIC_STATE_DIR.exists():
        for path in _PUBLIC_STATE_DIR.glob("*.json"):
            try:
                author_ids.add(int(path.stem))
            except ValueError:
                continue

    expired_author_ids: list[int] = []
    for author_id in author_ids:
        conversation = public_conversations.get(author_id)
        last_interaction_time = (
            conversation.last_interaction_time if conversation is not None else None
        )
        if last_interaction_time is None:
            payload = _read_json(_PUBLIC_STATE_DIR / f"{author_id}.json")
            last_interaction_time = (
                _parse_datetime(payload.get("last_interaction_time"))
                if isinstance(payload, dict)
                else None
            )
        if (
            last_interaction_time is None
            or current_time - last_interaction_time > max_age
        ):
            expired_author_ids.append(author_id)

    for author_id in expired_author_ids:
        clear_public_conversation(author_id)
    return len(expired_author_ids)


def reset_ticket_codex_session(channel_id: int) -> None:
    _reset_codex_session(f"ticket:{channel_id}")


def reset_public_codex_session(author_id: int) -> None:
    _reset_codex_session(f"public_user:{author_id}")


def load_telegram_update_offset() -> int | None:
    payload = _read_json(_TELEGRAM_STATE_PATH)
    if not isinstance(payload, dict):
        return None
    raw_offset = payload.get("update_offset")
    if isinstance(raw_offset, int):
        return raw_offset
    return None


def persist_telegram_update_offset(update_offset: int) -> None:
    if not _ensure_state_dirs():
        return
    _write_json(_TELEGRAM_STATE_PATH, {"update_offset": update_offset})


def _reset_codex_session(conversation_key: str) -> None:
    if not config.TICKET_EXECUTION_CODEX_SESSION_DIR:
        return
    try:
        manager = CodexSupportSessionManager(
            config.TICKET_EXECUTION_CODEX_SESSION_DIR,
            max_age_hours=config.TICKET_EXECUTION_CODEX_SESSION_MAX_AGE_HOURS,
        )
        manager.reset(conversation_key)
    except OSError as exc:
        logging.error(
            "Failed to reset Codex session for %s: %s",
            conversation_key,
            exc,
        )


def _ticket_state_is_loaded(channel_id: int) -> bool:
    return any(
        (
            channel_id in conversation_threads,
            channel_id in ticket_investigation_jobs,
            channel_id in last_wallet_by_channel,
            channel_id in pending_wallet_confirmation_by_channel,
            channel_id in last_bot_reply_ts_by_channel,
            channel_id in ticket_owner_user_id_by_channel,
            channel_id in team_handoff_notice_by_channel,
            channel_id in stopped_channels,
            channel_id in channels_awaiting_initial_button_press,
            channel_id in channel_intent_after_button,
            channel_id in bug_report_debounce_channels,
        )
    )


def _ensure_state_dirs() -> bool:
    try:
        _TICKET_STATE_DIR.mkdir(parents=True, exist_ok=True)
        _PUBLIC_STATE_DIR.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logging.error("Failed to create Discord state directories: %s", exc)
        return False
    return True


def serialize_investigation_job(investigation_job: TicketInvestigationJob) -> dict[str, Any]:
    return {
        "channel_id": investigation_job.channel_id,
        "requested_intent": investigation_job.requested_intent,
        "mode": investigation_job.mode,
        "current_specialty": investigation_job.current_specialty,
        "last_specialty": investigation_job.last_specialty,
        "evidence": serialize_investigation_evidence(investigation_job.evidence),
    }


def serialize_investigation_evidence(evidence: InvestigationEvidence) -> dict[str, Any]:
    return {
        "wallet": evidence.wallet,
        "chain": evidence.chain,
        "tx_hashes": list(evidence.tx_hashes),
        "tx_chains": dict(evidence.tx_chains),
        "withdrawal_tx_hash": evidence.withdrawal_tx_hash,
        "withdrawal_target_chain": evidence.withdrawal_target_chain,
        "withdrawal_target_vault": evidence.withdrawal_target_vault,
    }


def _serialize_investigation_job(job: TicketInvestigationJob | None) -> dict[str, Any] | None:
    return serialize_investigation_job(job) if job is not None else None


def _serialize_team_handoff_notice(
    notice: TeamHandoffNotice | None,
) -> dict[str, Any] | None:
    if notice is None:
        return None
    return {
        "telegram_chat_id": notice.telegram_chat_id,
        "telegram_message_id": notice.telegram_message_id,
        "reason": notice.reason,
        "message_text": notice.message_text,
        "status": notice.status,
        "pending_reply_text": notice.pending_reply_text,
        "discord_input_ids": list(notice.discord_input_ids),
        "delivery_digest": notice.delivery_digest,
        "delivery_after_id": notice.delivery_after_id,
        "delivery_source_id": notice.delivery_source_id,
        "telegram_reply_id": notice.telegram_reply_id,
        "question_id": notice.question_id,
        "answer_id": notice.answer_id,
        "followup_telegram_ids": notice.followup_telegram_ids,
        "unconfirmed_answer_ids": notice.unconfirmed_answer_ids,
        "delivery_action": notice.delivery_action,
        "next_staff_action": notice.next_staff_action,
        "pending_reply_reference": notice.pending_reply_reference,
        "pending_reply_source_id": notice.pending_reply_source_id,
        "queued_replies": [asdict(reply) for reply in notice.queued_replies],
        "requester_update_ids": notice.requester_update_ids,
        "relayed_requester_id": notice.relayed_requester_id,
        "requester_history_after_id": notice.requester_history_after_id,
        **({"opening": asdict(notice.opening)} if notice.opening is not None else {}),
        "followup_attachments": [
            dict(attachment) for attachment in notice.followup_attachments
        ],
    }


def _deserialize_investigation_job(payload: dict[str, Any]) -> TicketInvestigationJob:
    return deserialize_investigation_job(payload, channel_id=payload.get("channel_id"))


def deserialize_investigation_job(
    payload: dict[str, Any], *, channel_id: int,
) -> TicketInvestigationJob:
    return TicketInvestigationJob(
        channel_id=channel_id,
        requested_intent=payload.get("requested_intent"),
        mode=payload.get("mode", "idle"),
        current_specialty=payload.get("current_specialty"),
        last_specialty=payload.get("last_specialty"),
        evidence=deserialize_investigation_evidence(payload.get("evidence", {})),
    )


def deserialize_investigation_evidence(payload: dict[str, Any]) -> InvestigationEvidence:
    return InvestigationEvidence(
        wallet=payload.get("wallet"),
        chain=payload.get("chain"),
        tx_hashes=list(payload.get("tx_hashes", [])),
        tx_chains=dict(payload.get("tx_chains", {})),
        withdrawal_tx_hash=payload.get("withdrawal_tx_hash"),
        withdrawal_target_chain=payload.get("withdrawal_target_chain"),
        withdrawal_target_vault=payload.get("withdrawal_target_vault"),
    )


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _write_json(path: Path, payload: dict[str, Any]) -> bool:
    temp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        temp_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        temp_path.replace(path)
    except OSError as exc:
        logging.error("Failed to write Discord state file %s: %s", path, exc)
        _safe_unlink(temp_path)
        return False
    return True


def _safe_unlink(path: Path) -> bool:
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        logging.warning("Failed to remove Discord state file %s: %s", path, exc)
        return False
    return True


def _format_datetime(value: datetime | None) -> str | None:
    if value is None:
        return None
    return value.isoformat()


def _parse_datetime(raw_value: str | None) -> datetime | None:
    if not raw_value:
        return None
    try:
        return datetime.fromisoformat(raw_value)
    except ValueError:
        return None


def _normalize_optional_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None
