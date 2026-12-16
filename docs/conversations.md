# How ySupport handles Discord conversations

## Automatic ticket replies

The owner can type before or after choosing a category. ySupport can send one
reminder while waiting for a choice. Choosing an automated category starts
intake with the owner's recent messages and screenshots, or shows the category
prompt when the ticket has no details yet.

The bot normally collects messages for two seconds. The classifier checks the
request before Codex runs. Each turn gets the current request, response schema,
and tool map.

Ticket owners can add text or images to the active turn through the Codex app
server's `turn/steer`. Classifier and intake checks apply to the new input. The
bot removes it from the queue after Codex confirms receipt. If receipt is late
or uncertain, the bot drops the draft and skips the next collection delay.

An edit or deletion of active input invalidates the draft before delivery starts.
The bot retries with the revised input. Each transaction hash keeps the chain
identified by its explorer link or an explicit statement. A correction can
update the chain for one receipt.

After a restart, ySupport checks Discord and resumes an eligible first request
that was still queued. The next ticket interaction restores other unfinished
input in a fresh Codex session.

## Staff takeover and private handoffs

A staff message pauses automatic Discord replies. Reply to an open Telegram
handoff in plain language. “What email address did they use?” asks ySupport to
look in the ticket and answer in Telegram. “Ask them what email address they
used” sends a Discord question when the address is missing. To have the
requester confirm an address already in the ticket, ask for confirmation.

The first Discord reply shares the findings and says ySupport will ask the
team. A worker sends the Telegram notice afterward. If delivery cannot be
confirmed, ySupport reports that in Discord.

Progress keeps the handoff open. When a requester answers a team question or
adds new information, ySupport acknowledges it in Discord and sends a new
Telegram reply with the next action, excerpt, and source link. A courtesy-only
message can stay quiet. Contributors can reply to the original notice or later
notices. On startup or after reconnecting, ySupport checks Discord for requester
updates posted while it was offline. If Telegram cannot confirm a follow-up send, ySupport adds its
source link to the original notice.

A final update closes the Telegram handoff and keeps the Discord conversation.
**Dismiss** closes replies and leaves the notice visible. **Reopen** creates a
fresh notice from the latest Discord context. For an older dismissed notice with
no button, reply to it in Telegram to reveal **Reopen**. Each ticket can have one
active handoff. Automatic Discord replies stay paused.

**Stop Bot** in Discord cancels queued or active delivery and releases the
execution slot. For one bot reply, staff can use `y:`. It reads the message
staff reply to and up to four recent user images from ticket history. Staff
images carry a separate label.

The bot saves contributor replies and processes them in order with the current
ticket context. If the handoff closes first, the bot tells queued contributors
it has closed. Independent workers keep polling and dismissal available. Notice edits and deletion stay ordered
after canceled HTTP calls. Each notice names the channel, summarizes the bot's
answer, and gives the remaining team action.

The team update uses a fresh Codex session, recent text and images, and older
messages fetched by ID. Recorded screenshots take priority. The bot redrafts
once if context changes and saves a fingerprint before sending. Recovery and
staff follow-ups keep older history. Missing context and uncertain delivery go
to the team for review. Telegram notice cleanup retries independently.

## Public concerns

An authorized contributor starts or continues a public turn by replying with a
configured trigger.

Each public handoff links to the original Discord message and saves its own
question, findings, and attachments. The **Preparing** notice can accept one
substantive reply once the bot saves the context and sends its first Discord
reply. Registered early replies wait for delivery. The bot leaves earlier
updates unacknowledged so Telegram can retry them. Recovery skips the initial
Discord reply.

The bot checks the latest 50 messages for replies linked to the concern. It
uses current screenshots and redrafts once if the source or linked replies
change. Refreshing an image URL alone leaves the draft valid. If the team
already answered in Discord, the bot can close the handoff without another post.

The bot saves a content hash and the latest message ID before sending. Recovery
checks up to 50 later messages for an exact reply from the bot to the original
message. An uncertain send goes to the team for review. A stable Discord nonce
deduplicates HTTP retries.

Delivery, **Dismiss**, or confirmed deletion of the source message or channel
clears the retained conversation. A temporary or permission error keeps it
available for review. Notice cleanup retries independently, including on a
fresh trigger after restart. A confirmed missing notice completes cleanup.
**Dismiss** leaves the notice visible with replies closed. Continue the
conversation in Discord. Older alert-only notices also require a Discord reply.

See the [runtime and tool reference](reference.md) and [privacy policy](../PRIVACY.md).
