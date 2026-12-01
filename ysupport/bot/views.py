import asyncio
import logging

import discord
from discord.ui import View, Button, button

from ysupport import config
from ysupport.integrations.handoff import build_dismissed_handoff_notice, retire_handoff_notice
from ysupport.bot.state import (
    active_ticket_executor_tasks,
    active_ticket_payloads,
    cancel_handoff_delivery,
    cancel_pending_ticket_task,
    conversation_threads,
    has_team_handoff_context,
    hydrate_ticket_state,
    mark_ticket_channel_stopped,
    pending_messages,
    pending_attachments_by_channel,
    pending_ticket_sources,
    pending_tasks,
    persist_ticket_state,
    remember_team_handoff_followup,
    retained_handoff_attachments,
    stop_ticket_channel,
    stop_reasons_by_channel,
    stopped_channels,
    team_handoff_notice_by_channel,
    ticket_owner_user_id_by_channel,
)


def _has_ticket_contributor_role(user: discord.abc.User) -> bool:
    contributor_role_id = config.TICKET_CONTRIBUTOR_ROLE_ID
    if contributor_role_id is None:
        return False
    roles = getattr(user, "roles", None) or []
    return any(getattr(role, "id", None) == contributor_role_id for role in roles)


def is_ticket_support_staff(user: discord.abc.User) -> bool:
    guild_permissions = getattr(user, "guild_permissions", None)
    return _has_ticket_contributor_role(user) or bool(
        getattr(guild_permissions, "administrator", False)
    )


async def take_over_ticket_for_staff(channel_id: int) -> bool:
    if not has_team_handoff_context(channel_id):
        return await stop_ticket_for_manual_support(channel_id)
    reason = stop_reasons_by_channel.get(channel_id)
    has_handoff = channel_id in team_handoff_notice_by_channel
    # Staff participation pauses automation without resolving an outstanding handoff.
    # An explicit stop must remain stronger than a later staff acknowledgement.
    if channel_id not in stopped_channels or reason in {
        "staff_takeover",
        "runtime_error",
    }:
        queued_text = pending_messages.pop(channel_id, None)
        if queued_text:
            conversation_threads.setdefault(channel_id, []).append(
                {"role": "user", "content": queued_text}
            )
        if has_handoff and (queued_attachments := pending_attachments_by_channel.pop(channel_id, [])):
            remember_team_handoff_followup(channel_id, queued_attachments)
        mark_ticket_channel_stopped(channel_id, reason="staff_takeover")
    task = pending_tasks.get(channel_id)
    await cancel_pending_ticket_task(channel_id)
    pending_ticket_sources.pop(channel_id, None)
    if task is not None and active_ticket_executor_tasks.get(channel_id) is task:
        active_ticket_executor_tasks.pop(channel_id, None)
    pending_messages.pop(channel_id, None)
    if has_handoff:
        pending_attachments_by_channel.pop(channel_id, None)
    else:
        pending_attachments_by_channel[channel_id] = retained_handoff_attachments(channel_id)
    active_ticket_payloads.pop(channel_id, None)
    return persist_ticket_state(channel_id)


async def stop_ticket_for_manual_support(channel_id: int) -> bool:
    handoff_notice = team_handoff_notice_by_channel.get(channel_id)
    stopped_durably = stop_ticket_channel(channel_id)
    await cancel_pending_ticket_task(channel_id)
    await cancel_handoff_delivery(channel_id)

    if not stopped_durably:
        if handoff_notice is not None:
            team_handoff_notice_by_channel[channel_id] = handoff_notice
        logging.error(
            "Stopped channel %s in memory, but durable cleanup failed.",
            channel_id,
        )
        return False

    if handoff_notice is None:
        return True

    retired = await retire_handoff_notice(
        chat_id=handoff_notice.telegram_chat_id,
        message_id=handoff_notice.telegram_message_id,
        fallback_message_text=build_dismissed_handoff_notice(
            handoff_notice.message_text or "Dismissed. Handle in Discord."
        ),
    )
    if retired:
        return True

    team_handoff_notice_by_channel[channel_id] = handoff_notice
    retry_persisted = persist_ticket_state(channel_id)
    logging.warning(
        "Stopped ticket %s, but could not remove or edit Telegram handoff "
        "notice %s; cleanup retry persisted=%s.",
        channel_id,
        handoff_notice.telegram_message_id,
        retry_persisted,
    )
    return True


class _TicketOwnerView(View):
    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        channel_id = interaction.channel_id
        if channel_id is not None:
            hydrate_ticket_state(channel_id)
        owner_user_id = (
            ticket_owner_user_id_by_channel.get(channel_id)
            if channel_id is not None
            else None
        )
        if owner_user_id is not None and interaction.user.id == owner_user_id:
            return True
        message = (
            "Only the ticket owner can use these controls."
            if owner_user_id is not None
            else (
                "I couldn't verify the ticket owner yet. Send one message in this "
                "ticket, then try the button again."
            )
        )
        if not interaction.response.is_done():
            await interaction.response.send_message(message, ephemeral=True)
        return False


class InitialInquiryView(_TicketOwnerView):
    def __init__(self, *, timeout=None):
        super().__init__(timeout=timeout)

    async def handle_button_click_and_prompt(
        self, interaction: discord.Interaction, intent_category: str | None,
        *, prompt_message: str | None = None,
    ) -> None:
        await interaction.response.defer()
        if not isinstance(channel := interaction.channel, discord.TextChannel):
            return
        try:
            result = await interaction.client.select_initial_ticket_category(channel, interaction.user.id, intent_category)
        except (discord.HTTPException, discord.RateLimited, asyncio.TimeoutError, OSError):
            logging.warning("Could not start initial ticket intake in %s.", channel.id, exc_info=True)
            await interaction.followup.send(
                "I couldn’t start yet. Try the category again and I’ll use what you already shared.",
                ephemeral=True,
            )
            return
        if result == "busy":
            await interaction.followup.send(
                "A staff request is still running. Try choosing a category again when it finishes.",
                ephemeral=True,
            )
            return
        if result == "redirect_pending":
            await interaction.followup.send(
                "Choose **BD / Partnerships / Listings** again to finish the redirect.",
                ephemeral=True,
            )
            return
        if result == "unavailable":
            return

        try:
            if result == "prompt" and prompt_message is not None:
                await channel.send(prompt_message, suppress_embeds=True)
        finally:
            await self._disable_category_buttons(interaction)

    async def _disable_category_buttons(self, interaction: discord.Interaction) -> None:
        try:
            view_to_disable = View.from_message(interaction.message)
            if view_to_disable:
                for child_button in view_to_disable.children:
                    if isinstance(child_button, Button):
                        child_button.disabled = True
                await interaction.edit_original_response(view=view_to_disable)
        except Exception as e:
            logging.warning(f"Could not disable initial inquiry buttons in {interaction.channel_id} on message {interaction.message.id if interaction.message else 'Unknown'}: {e}")

    @button(label="💼 Deposits / Withdrawals", style=discord.ButtonStyle.secondary, custom_id="initial_deposits_withdrawals", row=0)
    async def deposits_withdrawals_button(self, interaction: discord.Interaction, button: Button):
        prompt = (
            "Got it. If you want deposit or withdrawal help, send your wallet address (0x...). "
            "If you are trying to find a vault or check vault info first, send the token, vault name, "
            "or vault address instead."
        )
        await self.handle_button_click_and_prompt(
            interaction, "data_deposits_withdrawals_start", prompt_message=prompt,
        )

    @button(label="📖 General Info/How-To", style=discord.ButtonStyle.secondary, custom_id="initial_general_info", row=1)
    async def general_info_button(self, interaction: discord.Interaction, button: Button):
        project_ctx_name = "Yearn"
        if interaction.channel.category and interaction.channel.category.id in config.CATEGORY_CONTEXT_MAP:
            project_ctx_name = config.CATEGORY_CONTEXT_MAP[interaction.channel.category.id].capitalize()
        prompt = f"Great! What specific information or product are you looking for, or what how-to question do you have about {project_ctx_name}?"
        await self.handle_button_click_and_prompt(interaction, "docs_qa", prompt_message=prompt)

    @button(label="🔎 Investigate Issue", style=discord.ButtonStyle.secondary, custom_id="initial_bug_report", row=1)
    async def bug_report_button(self, interaction: discord.Interaction, button: Button):
        prompt = (
            "Describe the issue in as much detail as you have. You can send multiple messages now and I will review them together. "
            "Include the product or vault involved, the exact page or URL if relevant, what you expected to happen, what actually happened, "
            "any error text, any tx hash, and your browser/device or wallet if that matters."
        )
        await self.handle_button_click_and_prompt(interaction, "investigate_issue", prompt_message=prompt)

    @button(label="🤝 BD / Partnerships / Listings", style=discord.ButtonStyle.secondary, custom_id="initial_bd_partner", row=2)
    async def bd_partner_button(self, interaction: discord.Interaction, button: Button):
        await self.handle_button_click_and_prompt(interaction, None)

    @button(label="❓ Other/My Issue Isn't Listed", style=discord.ButtonStyle.secondary, custom_id="initial_other_issue", row=2)
    async def other_issue_button(self, interaction: discord.Interaction, button: Button):
        prompt = "Okay, please describe your issue or question in detail below. I'll do my best to assist or find the right help for you."
        await self.handle_button_click_and_prompt(interaction, "other_free_form", prompt_message=prompt)


class StopBotView(_TicketOwnerView):
    def __init__(self, *, timeout=None):
        super().__init__(timeout=timeout)

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        channel_id = interaction.channel_id
        if channel_id is not None:
            hydrate_ticket_state(channel_id)
        owner_user_id = (
            ticket_owner_user_id_by_channel.get(channel_id)
            if channel_id is not None
            else None
        )
        if (
            owner_user_id is not None
            and interaction.user.id == owner_user_id
        ) or is_ticket_support_staff(interaction.user):
            return True
        message = (
            "Only the ticket owner or support team can stop the bot."
            if owner_user_id is not None
            else (
                "I couldn't verify the ticket owner yet. Send one message in this "
                "ticket, then try the button again. Support team members can still "
                "use this control."
            )
        )
        if not interaction.response.is_done():
            await interaction.response.send_message(message, ephemeral=True)
        return False

    @button(label="Stop Bot", style=discord.ButtonStyle.secondary, custom_id="stop_bot_button")
    async def stop_button_callback(self, interaction: discord.Interaction, button: Button):
        channel_id = interaction.channel.id
        user_who_clicked = interaction.user

        logging.info(f"Stop Bot button clicked in channel {channel_id} by {user_who_clicked.name} ({user_who_clicked.id})")
        if not interaction.response.is_done():
            await interaction.response.defer()

        stopped_durably = await stop_ticket_for_manual_support(channel_id)

        if not stopped_durably:
            failure_message = (
                "The bot stopped, but I couldn't save that setting for a restart. "
                "Please try Stop Bot again."
            )
            try:
                await interaction.followup.send(
                    failure_message,
                    ephemeral=True,
                    suppress_embeds=True,
                )
            except Exception:
                if interaction.channel:
                    await interaction.channel.send(
                        failure_message,
                        suppress_embeds=True,
                    )
            return

        try:
            if interaction.message:
                disabled_view = View.from_message(interaction.message)
                if disabled_view:
                    for child_button in disabled_view.children:
                        if isinstance(child_button, Button):
                            child_button.disabled = True
                    await interaction.message.edit(view=disabled_view)
                    logging.info(f"Disabled Stop Bot button on message {interaction.message.id}")
        except discord.HTTPException as e:
            logging.warning(f"Could not disable Stop Bot button on message {interaction.message.id if interaction.message else 'Unknown'}: {e.status} {e.text}")
        except Exception as e:
            logging.error(f"Unexpected error disabling Stop Bot button on message {interaction.message.id if interaction.message else 'Unknown'}: {e}", exc_info=True)

        confirmation_message = "Support bot stopped for this channel. ySupport contributors are available for further inquiries."
        try:
            await interaction.followup.send(confirmation_message, ephemeral=False, suppress_embeds=True)
        except Exception:
            if interaction.channel:
                await interaction.channel.send(confirmation_message, suppress_embeds=True)
