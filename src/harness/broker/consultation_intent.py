"""Structural evidence for interactive offers. The customer, not the role, authorizes work."""

import re

from pydantic import BaseModel, ConfigDict, Field

from harness.contracts.consultation import DecisionColumn, _scope_keys

from .column_eligibility import LATE_BASIS


POLICY = "interactive-proposal.v1"
STOP_COMMANDS = frozenset({
    "거절", "거절합니다", "중단", "중단합니다", "취소", "취소합니다", "그만", "stop", "cancel", "decline",
})


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    turn_id: str = Field(min_length=1, max_length=100)
    quote: str = Field(min_length=5, max_length=500)


class RevisionEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    evidence: list[Evidence] = Field(min_length=1, max_length=4)
    restored_inputs: list[DecisionColumn] = Field(max_length=128)


def stop_command(text: str) -> bool:
    command = " ".join(text.strip().rstrip(".!。").split()).casefold()
    if command in STOP_COMMANDS:
        return True
    # These are explicit whole-work commands, not guesses from a word inside prose.
    return bool(re.fullmatch(
        r"(?:(?:이|이번|현재|전체)\s+)?(?:작업|프로젝트|상담|분석|연구)(?:을|를|은|는)?\s+"
        r"(?:취소|중단)(?:합니다|하겠습니다|할게요|해\s*주세요)?",
        command,
    ))


def _scope_key(text):
    return next(iter(_scope_keys([text])))


def _refs(terms, field):
    return {(ref["table_id"], ref["column"]) for ref in terms.get(field) or []}


def _keys(ref):
    table, column = ref
    return {_scope_key(column), _scope_key(f"{table}.{column}")}


def _authored(evidence, turns, *, latest_only=False):
    if not turns or turns[-1]["role"] != "customer":
        return False
    customer = {turn["turn_id"]: turn["text"] for turn in turns
                if turn["role"] == "customer" and not stop_command(turn["text"])}
    if latest_only:
        customer = {turns[-1]["turn_id"]: customer.get(turns[-1]["turn_id"], "")}
    return all(item.quote.strip() == item.quote and item.quote in customer.get(item.turn_id, "")
               for item in evidence)


def authored_input_timing(terms, turns, source_turn_ids, *, tainted=()):
    customer = {turn["turn_id"]: turn["text"] for turn in turns if turn["role"] == "customer"
                and turn["turn_id"] in source_turn_ids and turn["turn_id"] not in tainted}
    return all(item.quote.strip() == item.quote
               and item.quote in customer.get(item.customer_turn_id, "")
               and not LATE_BASIS.search(item.quote) and not LATE_BASIS.search(item.known_at)
               for item in terms.input_timing or ())


def authored_stop(document, turns):
    evidence = Evidence.model_validate(document)
    return _authored([evidence], turns, latest_only=True)


def removed_exclusions(previous, current):
    return _scope_keys(previous.get("excluded_inputs") or []) - _scope_keys(current.get("excluded_inputs") or [])


class UnconfirmedRetiredOutcome(ValueError):
    """An old target has not been excluded or freshly approved as a known input."""


def _retired_outcome_permission(before, after, exclusions, turns):
    current_outcomes = _refs(after, "outcome_columns")
    if not current_outcomes:
        return set()  # A non-modeling scope has no newly selected outcome.
    retired = _refs(before, "outcome_columns") - current_outcomes
    if not retired:
        return set()
    signals = _refs(after, "signal_columns")
    excluded = _scope_keys(exclusions or ())
    latest = turns[-1]  # The caller has already checked that this is a real customer turn.
    timed = {
        (item["table_id"], item["column"])
        for item in after.get("input_timing") or ()
        if item["customer_turn_id"] == latest["turn_id"]
        and item["decision_time"] == after["decision_time"]
        and item["quote"].strip() == item["quote"] and item["quote"] in latest["text"]
        and not LATE_BASIS.search(item["quote"]) and not LATE_BASIS.search(item["known_at"])
    }
    usable = {ref for ref in retired & signals & timed if not (_keys(ref) & excluded)}
    if any(ref not in usable and not (_keys(ref) & excluded) for ref in retired):
        raise UnconfirmedRetiredOutcome("An old target needs a new input-time receipt or exclusion.")
    return usable


def validate_edit(previous, current, document, turns):
    """Require current-turn evidence, exact restored fields and intact prior denials.

    Evidence grounds a *proposal*, not permission to train. The caller still
    requires separate acceptance of the exact displayed revised agreement.
    """
    proof = RevisionEvidence.model_validate(document)
    if (not _authored(proof.evidence, turns)
            or not any(item.turn_id == turns[-1]["turn_id"] for item in proof.evidence)):
        raise ValueError("The edit must cite the linked customer's latest words.")
    before, after = previous["decision_terms"], current["decision_terms"]
    if before.get("input_scope") == "only_listed" and after.get("input_scope") is None:
        raise ValueError("Changing a listed-only scope requires a visible new input scope.")
    for old, new in (
        (previous.get("rejected_terms"), current.get("rejected_terms")),
        (previous.get("rejected_external_tables"), current.get("rejected_external_tables")),
        (before.get("rejected_external_tables"), after.get("rejected_external_tables")),
    ):
        if _scope_keys(old or []) - _scope_keys(new or []):
            raise ValueError("A revision cannot relax a prior source or operating restriction.")
    prior = _refs(before, "signal_columns")
    proposed = _refs(after, "signal_columns")
    newly_usable = _retired_outcome_permission(before, after, current.get("excluded_inputs"), turns)
    protected = (_refs(before, "grain_columns") | _refs(after, "grain_columns")
                 | (_refs(before, "outcome_columns") - newly_usable) | _refs(after, "outcome_columns"))
    if (proposed - prior) & protected:
        raise ValueError("An identity or result cannot be added as a current predictor.")
    restored = {(ref.table_id, ref.column) for ref in proof.restored_inputs}
    if len(restored) != len(proof.restored_inputs) or not restored <= proposed - prior:
        raise ValueError("Restored inputs must be uniquely identified newly proposed predictors.")
    removed = removed_exclusions(previous, current)
    resolved = set()
    for key in removed:
        matches = {ref for ref in proposed if key in _keys(ref)}
        if len(matches) != 1 or not matches <= restored or any(key in _keys(ref) for ref in protected | prior):
            raise ValueError("Only explicit restored inputs may be removed from the exclusion list.")
        resolved.update(matches)
    if resolved != restored:
        raise ValueError("Restoration evidence does not match the previous exclusions.")
    return proof.model_dump(mode="json")
