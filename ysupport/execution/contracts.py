from dataclasses import dataclass, field
from typing import Any, Literal

from agents import TResponseInputItem

from ysupport.bot.state import BotRunContext, TicketInvestigationJob


PRIVATE_TICKET_CONTEXT_LIMIT = 30
PRIVATE_TICKET_HANDOFF_CONTEXT_LIMIT = 2 * PRIVATE_TICKET_CONTEXT_LIMIT
TELEGRAM_HANDOFF_TURN_SOURCE = "telegram_team"
HandoffReplyAction = Literal["reply_in_telegram", "ask_user", "update_user", "close", "no_update"]


@dataclass
class TicketAgentFlowOutcome:
    raw_final_reply: str
    conversation_history: list[TResponseInputItem]
    completed_agent_key: str | None
    requires_human_handoff: bool
    handoff_reason: str | None = None
    verified_evidence: list[str] = field(default_factory=list)
    handoff_reply_action: HandoffReplyAction | None = None
    next_staff_action: str | None = None


@dataclass
class TicketTurnRequest:
    aggregated_text: str
    input_list: list[TResponseInputItem]
    current_history: list[TResponseInputItem]
    run_context: BotRunContext
    investigation_job: TicketInvestigationJob
    workflow_name: str
    precomputed_boundary: dict[str, Any] | None = None
    attachments: list[dict[str, Any]] = field(default_factory=list)
    turn_source: str = "user"
    turn_instruction: str | None = None
