import asyncio
from typing import Union

import discord

from ysupport import config


def split_long_message(text: str) -> list[str]:
    """Split text into Discord-sized chunks."""
    if len(text) <= config.MAX_DISCORD_MESSAGE_LENGTH:
        return [text]

    chunks = []
    current_chunk = ""
    for line in text.split('\n'):
        if len(line) > config.MAX_DISCORD_MESSAGE_LENGTH:
            for i in range(0, len(line), config.MAX_DISCORD_MESSAGE_LENGTH):
                part = line[i:i + config.MAX_DISCORD_MESSAGE_LENGTH]
                if current_chunk:
                    chunks.append(current_chunk)
                    current_chunk = ""
                chunks.append(part)
            continue

        if (
            current_chunk
            and len(current_chunk) + len(line) + 1
            > config.MAX_DISCORD_MESSAGE_LENGTH
        ):
            chunks.append(current_chunk)
            current_chunk = line
        else:
            current_chunk = f"{current_chunk}\n{line}" if current_chunk else line

    if current_chunk:
        chunks.append(current_chunk)
    return chunks


async def send_long_message(
    target: Union[discord.TextChannel, discord.Message],
    text: str,
    view: discord.ui.View = None,
    *,
    reference: discord.MessageReference | None = None,
    nonce: str | None = None,
):
    """Send every Discord chunk and return the first message."""
    reply_kwargs = {"reference": reference, "mention_author": False} if reference is not None else {}
    if nonce is not None:
        if len(text) > config.MAX_DISCORD_MESSAGE_LENGTH:
            raise ValueError("A tracked Discord reply must fit in one message.")
        reply_kwargs.update(nonce=nonce, allowed_mentions=discord.AllowedMentions.none())

    chunks = split_long_message(text)
    channel = target.channel if isinstance(target, discord.Message) else target
    first_message = None
    for idx, chunk in enumerate(chunks):
        if idx == 0:
            if isinstance(target, discord.Message):
                first_message = await target.reply(chunk, view=view, suppress_embeds=True)
            else:
                first_message = await target.send(chunk, view=view, suppress_embeds=True, **reply_kwargs)
        else:
            await channel.send(chunk, suppress_embeds=True, **reply_kwargs)
        if idx < len(chunks) - 1:
            await asyncio.sleep(0.3)
    return first_message
