from __future__ import annotations

import asyncio
from dataclasses import dataclass
import html
import json
import logging
import os
import re
import sys
from typing import Any, Literal
from urllib import error, request
from weakref import WeakValueDictionary

from openai import AsyncOpenAI

from ysupport import config


class TelegramApiError(RuntimeError):
    """Raised when Telegram does not return a successful API response."""


class TelegramMessageNotFound(TelegramApiError):
    """Telegram confirmed that the notice targeted by an edit is absent."""


@dataclass(frozen=True)
class TelegramSentMessage:
    chat_id: str
    message_id: int
    message_text: str = ""


_VAGUE_TEAM_WORDS = {"ok", "okay", "noted", "thanks", "seen"}
_VAGUE_TEAM_REPLIES = {
    "thank you",
    "ack",
    "acknowledged",
    "check later",
    "later",
    "we saw it",
    "got it",
    "done",
}

DISMISS_HANDOFF_CALLBACK_DATA = "dismiss_handoff"
DISMISSED_HANDOFF_TEXT = "Dismissed. Telegram replies are closed. Continue in Discord."
REOPEN_TICKET_HANDOFF_PREFIX = "reopen_ticket:"
_DISMISS_HANDOFF_BUTTON_TEXT = "Dismiss and handle in Discord"
_TICKET_REPLY_INSTRUCTIONS = (
    "Reply to this message with what I should tell the user or do next. "
    "Your reply will be used for the next ticket update. "
    "To dismiss the handoff and handle the ticket in Discord, click the button below. "
)
_REPLY_ENABLED_FOOTER = "Reply here to update the ticket."
_LEGACY_REPLY_ENABLED_FOOTER = _TICKET_REPLY_INSTRUCTIONS + (
    "The first reply or button action closes the handoff."
)
_PUBLIC_REPLY_ENABLED_FOOTER = (
    "Reply to this message with the update I should give the user. "
    "I will post one reply to their original Discord message. "
    "Dismiss to handle this concern in Discord. "
    "The first substantive reply or dismissal closes the handoff."
)
PREPARING_HANDOFF_TEXT = "Preparing handoff. Please wait before replying."
_telegram_message_locks: WeakValueDictionary[tuple[str, str], asyncio.Lock] = WeakValueDictionary()

_handoff_summary_async_client: AsyncOpenAI | None = None


def strip_handoff_placeholder(text: str | None) -> str:
    if not text:
        return ""
    stripped = text.replace(config.HUMAN_HANDOFF_TAG_PLACEHOLDER, " ")
    collapsed: list[str] = []
    previous_blank = False
    for line in stripped.splitlines():
        cleaned = re.sub(r"\s+([,.;:!?])", r"\1", re.sub(r"[ \t]+", " ", line).strip())
        if not cleaned:
            if not previous_blank:
                collapsed.append("")
            previous_blank = True
        else:
            collapsed.append(cleaned)
            previous_blank = False
    return "\n".join(collapsed).strip()


_TICKET_HANDOFF_PENDING = "I’ll ask the support team to follow up in this ticket."
_TICKET_HANDOFF_UNCONFIRMED = "I couldn’t confirm the team notification. Please continue in this ticket."


def build_user_handoff_reply(
    base_reply: str | None,
    *,
    location: Literal["ticket", "here"] = "ticket",
    pending: bool = False,
) -> str:
    cleaned = strip_handoff_placeholder(base_reply)
    follow_up = _TICKET_HANDOFF_PENDING if pending else (
        "I've notified the support team about this. "
        f"They'll follow up {'in this ticket' if location == 'ticket' else 'here'}."
    )
    if not cleaned:
        return follow_up
    if cleaned.endswith((".", "!", "?")):
        return f"{cleaned} {follow_up}"
    return f"{cleaned}. {follow_up}"


def apply_unconfirmed_ticket_handoff(text: str) -> str | None:
    if text.endswith(_TICKET_HANDOFF_PENDING):
        return text.removesuffix(_TICKET_HANDOFF_PENDING) + _TICKET_HANDOFF_UNCONFIRMED
    return None

def build_handoff_notice(
    *,
    reason: str,
    summary: str,
    channel_id: int,
    guild_id: int | None,
    ticket_label: str | None = None,
    channel_name: str | None = None,
    message_id: int | None = None,
    reply_enabled: bool = True,
    is_public: bool = False,
    verified_evidence: list[str] | None = None,
) -> str:
    label = ticket_label or (f"#{channel_name}" if channel_name else f"Channel {channel_id}")
    if is_public or not reply_enabled:
        label = f"Public support · {label}"
    channel_url = f"https://discord.com/channels/{guild_id}/{channel_id}"
    if message_id is not None:
        channel_url += f"/{message_id}"
    link_line = (
        f'<a href="{channel_url}">{html.escape(label)}</a>'
        if guild_id is not None
        else f"<b>{html.escape(label)}</b>"
    )
    lines = [link_line]
    if guild_id is not None:
        lines.append("")
    if is_public or not reply_enabled:
        lines.append(f"<b>Issue</b>: {html.escape(_summarize_text(summary))}")
        lines.append(f"<b>Action</b>: {html.escape(_summarize_text(reason))}")
    else:
        lines.extend(["<b>Action</b>", html.escape(_summarize_text(reason)), "",
                      "<b>Context</b>", html.escape(_summarize_text(summary))])
    if verified_evidence and not is_public:
        lines.extend(["", "<b>Verified evidence</b>"])
        lines.extend(html.escape(_summarize_text(fact.replace("`", ""), limit=440)) for fact in verified_evidence[:3])
    lines.append("")
    if reply_enabled:
        lines.append(_PUBLIC_REPLY_ENABLED_FOOTER if is_public else _REPLY_ENABLED_FOOTER)
    else:
        lines.append("Alert only. Respond in Discord. Telegram replies to this alert are ignored.")
    return "\n".join(lines)


def build_ticket_answer_notice(*, channel_name: str, action: str, content: str, discord_url: str) -> str:
    return "\n".join([
        f"<b>#{html.escape(channel_name)} · User replied</b>", "", "<b>Action</b>",
        html.escape(_summarize_text(action)), "Reply here with what you find.", "",
        "<b>User update</b>", html.escape(_summarize_text(content, limit=400)), "",
        f'<a href="{html.escape(discord_url, quote=True)}">View reply in Discord</a>',
    ])


def build_closed_handoff_notice(original_notice: str) -> str:
    return _replace_handoff_footer(
        original_notice,
        "<i>Reply received. Replies closed.</i>",
    )


def build_preparing_handoff_notice(original_notice: str) -> str:
    return _replace_handoff_footer(original_notice, f"<i>{PREPARING_HANDOFF_TEXT}</i>")


def build_pending_delivery_handoff_notice(original_notice: str) -> str:
    return _replace_handoff_footer(
        original_notice,
        "<i>Reply received. Delivering update...</i>",
    )


def build_waiting_for_ticket_answer_notice(original_notice: str) -> str:
    return _replace_handoff_footer(original_notice, "<i>Waiting for the user's answer in Discord.</i>")


def build_active_ticket_handoff_notice(original_notice: str, *, answer_link: str | None = None) -> str:
    footer = _REPLY_ENABLED_FOOTER
    if answer_link is not None:
        footer = f'<a href="{answer_link}">Read the user’s answer in Discord</a>\n\n{footer}'
    return _replace_handoff_footer(original_notice, footer)


def build_failed_delivery_handoff_notice(original_notice: str) -> str:
    return _replace_handoff_footer(
        original_notice,
        "<i>Delivery needs review. Check the ticket for the update before replying in Discord.</i>",
    )


def build_archived_handoff_notice(original_notice: str) -> str:
    return _replace_handoff_footer(
        original_notice,
        "<i>Ticket closed. Replies disabled.</i>",
    )


def build_dismissed_handoff_notice(original_notice: str) -> str:
    return _replace_handoff_footer(
        original_notice,
        f"<i>{DISMISSED_HANDOFF_TEXT}</i>",
    )


def replace_handoff_footer(original_notice: str, replacement: str) -> str:
    lines = original_notice.splitlines()
    if lines and lines[-1].strip() in {_REPLY_ENABLED_FOOTER, _LEGACY_REPLY_ENABLED_FOOTER, _PUBLIC_REPLY_ENABLED_FOOTER}:
        lines[-1] = replacement
        return "\n".join(lines)
    return f"{original_notice}\n\n{replacement}"


_replace_handoff_footer = replace_handoff_footer


def _telegram_disabled_in_tests() -> bool:
    return "unittest" in sys.modules and os.getenv("YSUPPORT_ALLOW_TEST_TELEGRAM") != "1"


async def send_handoff_notice(
    message_text: str,
    *,
    dismiss_enabled: bool = False,
) -> TelegramSentMessage | None:
    return await send_telegram_message(
        chat_id=config.TELEGRAM_YSUPPORT_CHAT,
        message_text=message_text,
        reply_markup=_dismiss_markup() if dismiss_enabled else None,
    )


def _dismiss_markup() -> dict[str, Any]:
    return {"inline_keyboard": [[{
        "text": _DISMISS_HANDOFF_BUTTON_TEXT,
        "callback_data": DISMISS_HANDOFF_CALLBACK_DATA,
    }]]}


async def summarize_handoff_summary(
    *,
    reason: str,
    summary: str,
    support_reply: str | None = None,
    recent_user_messages: list[str] | None = None,
    known_facts: list[str] | None = None,
) -> str | None:
    if "unittest" in sys.modules and os.getenv("YSUPPORT_ALLOW_TEST_LLM") != "1":
        return None
    if not config.OPENAI_API_KEY:
        return None

    cleaned_summary = _summarize_text(summary, limit=600)
    cleaned_support_reply = _summarize_text(strip_handoff_placeholder(support_reply), limit=2400)
    cleaned_messages = [
        _summarize_text(message, limit=500)
        for message in (recent_user_messages or [])
        if (message or "").strip()
    ]
    cleaned_facts = [
        _summarize_text(fact, limit=160)
        for fact in (known_facts or [])
        if (fact or "").strip()
    ]
    if not cleaned_messages and not cleaned_summary and not cleaned_support_reply:
        return None

    payload = {
        "reason": reason,
        "latest_text": cleaned_summary,
        "support_reply": cleaned_support_reply,
        "recent_user_messages": cleaned_messages[-8:],
        "known_facts": cleaned_facts[:6],
    }
    prompt = (
        "Return a JSON object with a single key named summary. "
        "Write one short internal-team summary sentence for a Telegram handoff notice. "
        "Use the recent user context to describe the real issue and what the user currently needs. "
        "Include the key findings from support_reply, rather than repeating only the user's question. "
        "Preserve uncertainty; user claims are not verified findings unless confirmed in support_reply. "
        "The reason states the remaining team action; do not invent a diagnosis or imply that action already happened. "
        "If the latest text is only a short confirmation or escalation request, rely on earlier user context instead of summarizing only that confirmation. "
        "Include the most relevant concrete facts when useful, but stay concise and factual.\n\n"
        f"Context JSON:\n{json.dumps(payload, ensure_ascii=True)}"
    )
    try:
        response = await _get_handoff_summary_async_client().responses.create(
            model=config.TELEGRAM_HANDOFF_SUMMARY_MODEL,
            input=prompt,
            max_output_tokens=120,
            reasoning={"effort": config.TELEGRAM_HANDOFF_SUMMARY_REASONING_EFFORT},
            text={"format": {"type": "json_object"}},
            timeout=config.TELEGRAM_HANDOFF_SUMMARY_TIMEOUT_SECONDS,
        )
    except Exception as exc:
        logging.warning("Telegram handoff summary generation failed: %s", exc)
        return None

    try:
        raw_output = (response.output_text or "").strip()
        if not raw_output:
            return None
        parsed = json.loads(raw_output)
    except Exception as exc:
        logging.warning("Telegram handoff summary parsing failed: %s", exc)
        return None

    if not isinstance(parsed, dict):
        return None
    candidate = str(parsed.get("summary") or "").strip()
    return _summarize_text(candidate) if candidate else None


async def send_telegram_message(
    *,
    chat_id: str | None,
    message_text: str,
    reply_to_message_id: int | None = None,
    reply_markup: dict[str, Any] | None = None,
) -> TelegramSentMessage | None:
    if _telegram_disabled_in_tests():
        return None
    if not config.TELEGRAM_BOT_TOKEN or not chat_id:
        return None

    payload = {
        "chat_id": chat_id,
        "text": message_text,
        "disable_web_page_preview": True,
        "parse_mode": "HTML",
    }
    if reply_to_message_id is not None:
        payload["reply_to_message_id"] = reply_to_message_id
    if reply_markup is not None:
        payload["reply_markup"] = reply_markup
    try:
        response_payload = await _telegram_api_call("sendMessage", payload)
    except TelegramApiError as exc:
        logging.error("%s", exc, exc_info=True)
        return None
    if not response_payload:
        return None
    result = response_payload.get("result") or {}
    message_id = result.get("message_id")
    chat = result.get("chat") or {}
    chat_id = chat.get("id")
    if message_id is None or chat_id is None:
        return None
    return TelegramSentMessage(
        chat_id=str(chat_id),
        message_id=int(message_id),
        message_text=message_text,
    )


def _reopen_markup(ticket_id: int) -> dict[str, Any]:
    return {"inline_keyboard": [[{"text": "Reopen", "callback_data": f"{REOPEN_TICKET_HANDOFF_PREFIX}{ticket_id}"}]]}


async def enable_handoff_reopen(*, chat_id: str, message_id: int, ticket_id: int) -> bool:
    if _telegram_disabled_in_tests():
        return False
    try:
        return bool(await _telegram_api_call("editMessageReplyMarkup", {
            "chat_id": chat_id, "message_id": message_id, "reply_markup": _reopen_markup(ticket_id),
        }))
    except TelegramApiError as exc:
        logging.warning("Could not enable Reopen on Telegram notice %s: %s", message_id, exc)
        return False


async def edit_handoff_notice(
    *,
    chat_id: str,
    message_id: int,
    message_text: str,
    dismiss_enabled: bool = False,
    missing_ok: bool = False,
    raise_on_missing: bool = False,
    reopen_ticket_id: int | None = None,
) -> bool:
    if _telegram_disabled_in_tests():
        return False
    markup = _dismiss_markup() if dismiss_enabled else {"inline_keyboard": []}
    if reopen_ticket_id is not None:
        markup = _reopen_markup(reopen_ticket_id)
    payload = {
        "chat_id": chat_id,
        "message_id": message_id,
        "text": message_text,
        "disable_web_page_preview": True,
        "parse_mode": "HTML",
        "reply_markup": markup,
    }
    try:
        response_payload = await _telegram_api_call("editMessageText", payload)
    except TelegramMessageNotFound:
        if raise_on_missing:
            raise
        return missing_ok
    except TelegramApiError as exc:
        logging.error("%s", exc, exc_info=True)
        return False
    return bool(response_payload)


async def answer_telegram_callback_query(
    *,
    callback_query_id: str,
    message_text: str,
) -> bool:
    if _telegram_disabled_in_tests():
        return False
    payload = {
        "callback_query_id": callback_query_id,
        "text": message_text,
    }
    try:
        response_payload = await _telegram_api_call("answerCallbackQuery", payload)
    except TelegramApiError as exc:
        logging.warning("%s", exc)
        return False
    return bool(response_payload)


async def delete_telegram_message(
    *,
    chat_id: str,
    message_id: int,
) -> bool:
    if _telegram_disabled_in_tests():
        return False
    payload = {
        "chat_id": chat_id,
        "message_id": message_id,
    }
    try:
        response_payload = await _telegram_api_call("deleteMessage", payload)
    except TelegramApiError as exc:
        logging.warning("%s", exc)
        return False
    return bool(response_payload)


async def retire_handoff_notice(
    *,
    chat_id: str,
    message_id: int,
    fallback_message_text: str,
) -> bool:
    if await delete_telegram_message(
        chat_id=chat_id,
        message_id=message_id,
    ):
        return True
    return await edit_handoff_notice(
        chat_id=chat_id,
        message_id=message_id,
        message_text=fallback_message_text,
    )


async def fetch_telegram_updates(offset: int | None = None) -> list[dict[str, Any]]:
    if not config.TELEGRAM_BOT_TOKEN or not config.TELEGRAM_YSUPPORT_CHAT:
        return []
    payload: dict[str, Any] = {
        "timeout": 25,
        "allowed_updates": ["message", "callback_query"],
    }
    if offset is not None:
        payload["offset"] = offset
    response_payload = await _telegram_api_call("getUpdates", payload)
    if not response_payload:
        return []
    result = response_payload.get("result")
    if isinstance(result, list):
        return [item for item in result if isinstance(item, dict)]
    return []


async def _telegram_api_call(
    method: str,
    payload: dict[str, Any],
) -> dict[str, Any] | None:
    if not config.TELEGRAM_BOT_TOKEN:
        return None
    url = f"https://api.telegram.org/bot{config.TELEGRAM_BOT_TOKEN}/{method}"

    body = json.dumps(payload).encode("utf-8")
    editing = method in {"editMessageText", "editMessageReplyMarkup"}

    def _send() -> dict[str, Any] | None:
        req = request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=35) as response:
                parsed = json.loads(response.read().decode("utf-8"))
                return parsed if isinstance(parsed, dict) else None
        except error.HTTPError as exc:
            if exc.code == 400 and (editing or method == "deleteMessage"):
                try:
                    detail = json.loads(exc.read(4096))
                except (ValueError, OSError):
                    detail = {}
                description = str(detail.get("description", "")).lower() if isinstance(detail, dict) else ""
                expected = ("bad request: message is not modified" if editing
                    else "bad request: message to delete not found")
                if description.startswith(expected):
                    return {"ok": True, "result": True}
                if editing and description == "bad request: message to edit not found":
                    raise TelegramMessageNotFound("Telegram handoff notice no longer exists.") from exc
            raise

    try:
        if editing or method == "deleteMessage":
            key = (str(payload["chat_id"]), str(payload["message_id"]))
            lock = _telegram_message_locks.setdefault(key, asyncio.Lock())
            async with lock:
                sending = asyncio.create_task(asyncio.to_thread(_send))
                try:
                    result = await asyncio.shield(sending)
                except asyncio.CancelledError:
                    # A canceled await cannot stop urllib's thread. Retain ownership
                    # until it settles so a later archive/delete cannot overtake it.
                    while not sending.done():
                        try:
                            await asyncio.shield(sending)
                        except asyncio.CancelledError:
                            continue
                        except Exception:
                            break
                    if not sending.cancelled():
                        sending.exception()
                    raise
        else:
            result = await asyncio.to_thread(_send)
    except TelegramMessageNotFound:
        raise
    except Exception as exc:
        raise TelegramApiError(f"Telegram API call {method} failed: {exc}") from exc
    if not result or result.get("ok") is not True:
        raise TelegramApiError(f"Telegram API call {method} failed: {result}")
    return result


def _get_handoff_summary_async_client() -> AsyncOpenAI:
    global _handoff_summary_async_client
    if _handoff_summary_async_client is None:
        _handoff_summary_async_client = AsyncOpenAI(api_key=config.OPENAI_API_KEY)
    return _handoff_summary_async_client


def is_substantive_team_reply(text: str | None) -> bool:
    normalized = re.sub(r"\s+", " ", (text or "").strip().lower())
    normalized = normalized.strip(" .,!?:;")
    if not normalized:
        return False
    if normalized in _VAGUE_TEAM_REPLIES:
        return False
    words = normalized.split()
    if len(words) <= 2 and all(word in _VAGUE_TEAM_WORDS for word in words):
        return False
    return True


def build_vague_team_reply_feedback() -> str:
    return (
        "That reply is too vague to send to the user. "
        "Reply with the exact update I should give them. "
        "Only one clear reply will be used."
    )


def _summarize_text(text: str, limit: int = 260) -> str:
    compact = re.sub(r"\s+", " ", text).strip()
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3].rstrip() + "..."
