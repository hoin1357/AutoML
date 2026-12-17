"""Preserve visible user-declared rule restrictions without adding research approvals."""

from .contracts.consultation import matches_consultation_offer
from .model_lab.design_agreement import bind_customer_decision


def bind_studio_customer_decision(handoff, *, consultation_receipt, transcript):
    """Verify optional restrictions in the existing accepted offer, with no new prompt."""
    decision = bind_customer_decision(
        handoff, consultation_receipt=consultation_receipt, transcript=transcript,
    )
    policy = (decision.handoff.get("decision_terms") or {}).get("rule_policy")
    if policy is None or all(v is None for v in policy.values()):
        return decision

    evidence = decision.evidence
    receipt = evidence["consultation_receipt"]
    offer_id = evidence["acceptance"]["proposal_turn_id"]
    offers = [call["envelope"]["payload"] for call in receipt["calls"]
              if call.get("consultation_turn_id") == offer_id
              and call["envelope"]["action"] == "propose_scope_adjustment"]
    shown = [turn["text"] for turn in evidence["transcript"]
             if turn["turn_id"] == offer_id and turn["role"] == "consultation"]
    if len(offers) != 1 or len(shown) != 1 or not matches_consultation_offer(shown[0], offers[0]):
        raise ValueError("The comparison and allowed fallback rules must appear in the exact accepted offer.")
    return decision
