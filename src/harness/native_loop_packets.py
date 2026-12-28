"""Closed aggregate packets for bounded native Search. No scores supplied by a role.

Shape validation alone is not execution authority: the live owner supplies
the original wires as `previous`, and the controller also binds its actual
worker results to those wires and the evaluator's immutable release.
"""
import math
import re

from ._artifact_io import json_bytes
from .native_loop_trials import (CODES, MAX_TRIALS, lock_from_search, measure_choice,
                                 recipe_info, select_trial, _need)
from .model_lab.declarative_equivalence_actual_frozen import check_policy
from .model_lab.declarative_limits import MAX_ROWS
from . import equivalence_fixture_worker as worker


def _same(a, b):
    return json_bytes(a) == json_bytes(b)


def _int(v, lo, hi):
    return type(v) is int and lo <= v <= hi


def _cid(v):
    return type(v) is str and re.fullmatch("[a-f0-9]{32}", v) is not None


def _obj(props):
    return dict(type="object", properties=props, required=list(props), additionalProperties=False)


def _check_scores(scores, nfold, nrows):
    _need(type(scores) is dict and set(scores) ==
          {"search_rows", "fold_count", "candidate_mean_score", "baseline_mean_score"}
          and _int(scores["search_rows"], nrows, nrows)
          and _int(scores["fold_count"], nfold, nfold)
          and all(type(scores[k]) is float and math.isfinite(scores[k])
                  for k in ("candidate_mean_score", "baseline_mean_score")), "scores")


def search_packet(profile, nfold):
    from .equivalence_actual_controller import _search_payload, _search_schema
    payload = _search_payload(profile, nfold)
    payload.update(capability="bounded_role_selected_numeric_trials", trial_limit=MAX_TRIALS)
    return payload, _search_schema(profile["task"])


def _decision_schema(task, history, remaining_calls):
    branches = []
    if len(history) < MAX_TRIALS and remaining_calls >= 3:
        branches.append(_obj(dict(action={"const": "measure"},
                                  seed={"type": "integer", "minimum": 0, "maximum": 2**32 - 1},
                                  experiment=worker.experiment_schema(task, numeric_only=True))))
    ids = list(dict.fromkeys(r["candidate_id"] for r in history if r["status"] == "measured"))
    if remaining_calls >= 2 and ids:
        branches.append(_obj(dict(action={"const": "freeze"}, candidate_id={"enum": ids})))
    branches.append(_obj(dict(action={"enum": ["defer", "report"]})))
    return {"oneOf": branches}


def decision_packet(profile, nfold, lock, history, *, remaining_calls):
    _need(1 <= len(history) <= MAX_TRIALS and type(remaining_calls) is int and remaining_calls >= 1, "budget")
    return (dict(search_profile=profile, fold_count=nfold, comparison_lock=lock, history=history,
                 trial_limit=MAX_TRIALS, order="proposal_order_no_ranking",
                 can_measure=len(history) < MAX_TRIALS and remaining_calls >= 3),
            _decision_schema(profile["task"], history, remaining_calls))


def prefinal_packet(cid, names, confirmation, policy):
    from .equivalence_actual_controller import _decision_payload
    return (_decision_payload("prefinal", cid, names, confirmation, policy),
            {"oneOf": [_obj(dict(action={"const": "evaluate_final"}, candidate_id={"const": cid})),
                       _obj(dict(action={"enum": ["defer", "report"]}, candidate_id={"type": "null"}))]})


def native_loop_schema(stage, payload, binding, *, remaining_calls):
    task = binding.outer_plan.task
    if stage == "search":
        from .equivalence_actual_controller import _search_schema
        return _search_schema(task)
    if stage == "prefinal":
        return prefinal_packet(payload["candidate_id"], {}, {}, {})[1]
    _need(type(stage) is str and re.fullmatch("decision_[1-8]", stage), "stage")
    return _decision_schema(task, payload["history"], remaining_calls)


def _profile(profile, nfold, binding):
    from .equivalence_actual_controller import (_search_payload, _search_schema,
                                                verify_equivalence_research_packet)
    verify_equivalence_research_packet("search", _search_payload(profile, nfold),
                                       _search_schema(binding.outer_plan.task), binding)


def _history_shape(rows, profile, nfold):
    ids, baseline = set(), None
    for i, row in enumerate(rows, 1):
        _need(type(row) is dict and set(row) == {"trial", "candidate_id", "status", "reason_code",
              "search", "reused_from", "recipe"} and _int(row["trial"], i, i), "history")
        if row["status"] == "measured":
            _need(row["reason_code"] is None and _cid(row["candidate_id"])
                  and row["recipe"] is not None, "history")
            _check_scores(row["search"], nfold, profile["row_count"])
            score = row["search"]["baseline_mean_score"]
            _need(baseline is None or score == baseline, "baseline_changed")
            baseline = score
        else:
            _need(row["status"] == "rejected" and row["reason_code"] in CODES
                  and row["candidate_id"] is None and row["search"] is None
                  and (row["recipe"] is None) == (row["reason_code"] == "invalid_numeric_recipe"), "history")
        ref = row["reused_from"]
        if ref is not None:
            _need(_int(ref, 1, i-1) and rows[ref-1]["reused_from"] is None and
                  _same(row, {**rows[ref-1], "trial": i, "reused_from": ref}), "reused")
        elif row["status"] == "measured":
            _need(row["candidate_id"] not in ids, "unique")
            ids.add(row["candidate_id"])


def _previous(rows, profile, nfold, lock, previous, binding):
    """Authenticate all stated recipe summaries and duplicate references against
    ordered original proposals; measurements are separately verified by owner.
    """
    _need(len(previous) == len(rows) and 1 <= len(rows) <= MAX_TRIALS, "history")
    keys = {}
    for j, ((stage, packet, answer), row) in enumerate(zip(previous, rows, strict=True)):
        _need(stage == ("search" if j == 0 else "decision_"+str(j))
              and _same(packet.get("search_profile"), profile) and packet["fold_count"] == nfold, "history")
        if j > 0:
            _need(packet["can_measure"] is True and _same(packet["history"], rows[:j])
                  and _same(packet["comparison_lock"], lock), "append_only")
        choice = measure_choice(stage, answer, lock)
        key, summary, chosen = recipe_info(choice, profile, binding)
        _need(_same(row["recipe"], summary), "recipe")
        if chosen is None:
            _need(row["status"] == "rejected" and row["reason_code"] == "invalid_numeric_recipe"
                  and row["reused_from"] is None, "recipe")
        else:
            _need(row["reused_from"] == keys.get(key), "reused")
            keys.setdefault(key, j+1)


def verify_native_loop_packet(stage, payload, schema, binding, *, remaining_calls, previous=None):
    """Fail closed before dispatch. Noninitial packets need the original wire
    history: arbitrary nested summaries are NOT accepted as trusted context.
    """
    try:
        _need(type(payload) is dict and type(schema) is dict and type(remaining_calls) is int
              and remaining_calls >= 1 and _same(schema, native_loop_schema(
                  stage, payload, binding, remaining_calls=remaining_calls)), "packet")
        task, nfold = binding.outer_plan.task, binding.inner_plan.n_splits
        if stage == "search":
            _need(not previous and remaining_calls >= 3, "budget")
            p = payload["search_profile"]
            _profile(p, nfold, binding)
            _need(_same(payload, search_packet(p, nfold)[0]), "packet")
        elif stage != "prefinal":
            i = int(stage.removeprefix("decision_"))
            p, rows, lock = payload["search_profile"], payload["history"], payload["comparison_lock"]
            _need(type(rows) is list and len(rows) == i and type(previous) in (tuple, list)
                  and len(previous) == i, "history")
            _profile(p, nfold, binding)
            _need(_same(lock, lock_from_search(previous[0][2])) and lock["metric_id"] in worker.dev._SUPPORTED_METRICS[task]
                  and lock["rule_id"] in worker.dev.baseline_rule_ids(task), "lock")
            _history_shape(rows, p, nfold)
            _previous(rows, p, nfold, lock, previous, binding)
            _need(_same(payload, decision_packet(p, nfold, lock, rows, remaining_calls=remaining_calls)[0]), "packet")
        else:
            _need(type(previous) in (tuple, list) and 2 <= len(previous) <= MAX_TRIALS+1, "history")
            last, packet, selection = previous[-1]
            rows, p, lock = packet["history"], packet["search_profile"], packet["comparison_lock"]
            _need(last == "decision_"+str(len(rows)) and len(rows) == len(previous)-1
                  and set(selection) == {"action", "candidate_id"} and selection["action"] == "freeze"
                  and _same(lock, lock_from_search(previous[0][2])), "selection")
            _profile(p, nfold, binding)
            _history_shape(rows, p, nfold)
            _previous(rows, p, nfold, lock, previous[:-1], binding)
            entries = [(s, None, a, row) for (s, _, a), row in zip(previous[:-1], rows, strict=True)]
            cid = selection["candidate_id"]
            _, names, _ = select_trial(cid, entries)
            scores = payload["confirmation"]
            _need(type(scores) is dict and set(scores) == {"row_count", "candidate_score", "baseline_score"}
                  and _int(scores["row_count"], 1, MAX_ROWS)
                  and all(type(scores[k]) is float and math.isfinite(scores[k])
                          for k in ("candidate_score", "baseline_score")), "confirmation")
            _need(_same(payload, prefinal_packet(cid, names, scores, lock["confirmation_policy"])[0]), "selected")
        return True
    except (TypeError, KeyError, IndexError, ValueError, OverflowError, RecursionError, AttributeError):
        raise ValueError("native_loop_packet_invalid") from None
