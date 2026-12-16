from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import logging

import discord

from ysupport import config, stats
from ysupport.bot.discord_support_runtime import _detect_ticket_owner_user_id
from ysupport.integrations.handoff import (
    build_archived_handoff_notice,
    build_dismissed_handoff_notice,
    edit_handoff_notice,
)
from ysupport.bot.state import (
    cancel_handoff_delivery,
    cancel_pending_ticket_task,
    channels_awaiting_initial_button_press,
    clear_team_handoff_notice,
    clear_ticket_channel_state,
    initial_ticket_prompt_by_channel,
    last_bot_reply_ts_by_channel,
    mark_ticket_awaiting_initial_button,
    persist_ticket_state,
    remember_ticket_owner_user_id,
    stopped_channels,
    team_handoff_notice_by_channel,
)
from ysupport.bot.views import InitialInquiryView


async def initialize_ticket_channel(channel: discord.abc.GuildChannel) -> None:
    if not isinstance(channel, discord.TextChannel) or not channel.category:
        return
    if channel.category.id not in config.CATEGORY_CONTEXT_MAP:
        return

    project_context = config.CATEGORY_CONTEXT_MAP.get(channel.category.id, "unknown")
    stats.record("tickets_opened", ticket_id=channel.id)
    logging.info(
        "New %s ticket channel created: %s (ID: %s). Initializing state.",
        project_context.capitalize(),
        channel.name,
        channel.id,
    )
    clear_ticket_channel_state(channel.id, keep_stopped=False, delete_persisted=True)
    mark_ticket_awaiting_initial_button(channel.id)
    await cancel_pending_ticket_task(channel.id)
    await cancel_handoff_delivery(channel.id)
    await asyncio.sleep(1.5)
    ticket_owner_user_id = await _detect_ticket_owner_user_id(channel)
    if channel.id not in channels_awaiting_initial_button_press or channel.id in stopped_channels:
        return
    if ticket_owner_user_id is not None:
        remember_ticket_owner_user_id(channel.id, ticket_owner_user_id)
    else:
        logging.info(
            "Could not detect ticket owner from opener messages for channel %s.",
            channel.id,
        )

    await send_initial_ticket_welcome(channel, project_context)


async def send_initial_ticket_welcome(channel: discord.TextChannel, project_context: str) -> None:
    welcome_message = (
        f"Welcome to {project_context.capitalize()} Support!\n\n\n"
        "Press a category button below to get started.\n"
        "You can share details now or after you choose a category.\n\n\n"
        "To process your request accurately, please wait for my response after "
        "you see the *'ySupport is typing...'* indicator before sending another "
        "message.\n\n"
        "---\n"
        "**IGNORE FRIEND REQUESTS**\n"
        "**DO NOT RESPOND TO DMS**\n\n"
        "**WE WILL NEVER ADD OR DM YOU**"
    )
    try:
        await channel.send(
            welcome_message,
            view=InitialInquiryView(),
            nonce=f"w:{channel.id}",
            suppress_embeds=True,
        )
        if channel.id in channels_awaiting_initial_button_press and channel.id not in stopped_channels:
            last_bot_reply_ts_by_channel[channel.id] = datetime.now(timezone.utc)
            initial_ticket_prompt_by_channel[channel.id] = "ready"
            persist_ticket_state(channel.id)
    except discord.Forbidden:
        logging.error(
            "Missing permissions to send initial message with buttons in %s",
            channel.id,
        )
    except Exception as exc:
        logging.error(
            "Error sending initial message with buttons in %s: %s",
            channel.id,
            exc,
            exc_info=True,
        )


async def clear_deleted_ticket_channel(channel: discord.abc.GuildChannel) -> None:
    if not isinstance(channel, discord.TextChannel):
        return
    notice = team_handoff_notice_by_channel.get(channel.id)
    # Invalidate queued delivery before cancellation or Telegram requests can yield.
    clear_team_handoff_notice(channel.id)
    await cancel_pending_ticket_task(channel.id)
    await cancel_handoff_delivery(channel.id)
    stats.forget_ticket(channel.id)
    if notice is not None and notice.telegram_message_id:
        text = (build_dismissed_handoff_notice(notice.message_text or "")
                if notice.status == "dismissed_pending_edit"
                else build_archived_handoff_notice(notice.message_text or "Ticket closed. Replies disabled."))
        try:
            await edit_handoff_notice(
                chat_id=notice.telegram_chat_id,
                message_id=notice.telegram_message_id,
                message_text=text,
            )
        except Exception:
            logging.warning(
                "Failed to archive Telegram handoff notice for deleted channel %s.",
                channel.id,
                exc_info=True,
            )
    clear_ticket_channel_state(channel.id, keep_stopped=False, delete_persisted=True)
