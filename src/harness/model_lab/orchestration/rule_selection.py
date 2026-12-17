"""Explicit Studio fallback selection. No data semantics are inferred from prose.

Use only existing Search/evaluation primitives. Never read independent outcomes when choosing
a rule. The old referee and its engine fingerprint remain intact for historical receipts.
"""
from dataclasses import replace
import math
from pathlib import Path

from ...contracts.common import canonical_sha256
from .. import referee as r


def _search(recipe, development):
    recipe_bytes, document, parsed = r._read_recipe(recipe)
    development, _ = r._development_input(development, legacy_dataframe=True)
    search, digest = r._prepare_development(document, parsed, development, search_only=True, register=False)
    parsed = r.resolve_classes(parsed, search)
    subsets = r.all_feature_subsets(search, parsed)
    baselines, _, ranked = r._rank_rules(r.make_folds(search, parsed), parsed, subsets["all_features"], search)
    return recipe_bytes, document, parsed, development, search, digest, subsets, baselines, ranked


def _facts(data, policy, agreement_sha256):
    _, _, parsed, _, _, development_sha256, _, scores, ranked = data
    metric = r._primary_metric(parsed)
    base = ranked[0]
    permitted = (policy or {}).get("allowed_fallback_rule_ids")
    reference = (policy or {}).get("comparison_rule_id")
    options = {name: scores[name][metric] for name in sorted(scores)
               if (permitted is None or name in permitted)
               and r._eligible_rule(parsed, scores, [name]) is not None}
    ref_score = scores.get(reference, {}).get(metric)
    known = isinstance(ref_score, (int, float)) and math.isfinite(ref_score)
    return {"strongest_baseline": base, "strongest_baseline_score": scores[base][metric],
            "strongest_baseline_metrics": scores[base], "primary_metric": metric,
            "development_sha256": development_sha256,
            "choice_evidence": {"version": "studio-explicit-rule.v2", "agreement_sha256": agreement_sha256,
                                "policy_sha256": canonical_sha256(policy), "comparison_rule_id": reference,
                                "comparison_score": ref_score if known else None, "eligible_rules": options,
                                "primary_metric": metric},
            **({"primary_slice_id": parsed.primary_slice_id} if parsed.primary_slice_id else {})}


def measure(recipe, development, policy, agreement_sha256):
    return _facts(_search(recipe, development), policy, agreement_sha256)


def choice_denial(summary, selected, reason, task):
    e = (summary or {}).get("choice_evidence") or {}
    if not e:
        return "no_registered_rule_evidence"
    reference = e.get("comparison_rule_id")
    if reference is not None and e["comparison_score"] is None:
        return "agreed_comparison_rule_not_measured"
    if not isinstance(reason, str) or not reason.strip():
        return "fallback_reason_required"
    if not isinstance(selected, str) or selected not in e["eligible_rules"]:
        return "no_registered_fallback_matches_selection"
    # Regression has every registered reference in the final receipt. Other tasks
    # expose only the executed policy and strongest benchmark as scored identities.
    if reference is not None and task != "regression" and reference not in {selected, summary["strongest_baseline"]}:
        return "agreed_comparison_rule_unavailable_in_assessment"
    return None


def bind(summary, selected, reason, task):
    if choice_denial(summary, selected, reason, task):
        return None
    e = summary["choice_evidence"]
    reference = e["comparison_rule_id"]
    return {"version": e["version"], "comparison_rule_id": reference,
            "recommended_rule_id": selected, "strongest_baseline": summary["strongest_baseline"],
            "agreement_sha256": e["agreement_sha256"], "policy_sha256": e["policy_sha256"],
            "development_sha256": summary["development_sha256"], "primary_metric": e["primary_metric"],
            "comparison_search_score": e["comparison_score"], "selected_search_score": e["eligible_rules"][selected],
            "reason": reason}


def require_legacy_fallback_unrestricted(policy):
    """The existing standalone evaluator cannot silently discard new terms."""
    if policy is not None and (not isinstance(policy, dict)
            or policy.get("comparison_rule_id") is not None
            or policy.get("allowed_fallback_rule_ids") is not None):
        raise ValueError("Explicit rule constraints require the Studio named-rule decision path.")


def freeze(recipe, development, output, package, choice):
    """Rebind the accepted scope and the role's exact chosen ID before spending any assessment right."""
    data = _search(recipe, development)
    recipe_bytes, document, parsed, raw, search, digest, subsets, scores, _ = data
    policy = (package.decision_terms or {}).get("rule_policy")
    facts = _facts(data, policy, package.agreement_sha256)
    selected = choice["recommended_rule_id"]
    if bind(facts, selected, choice["reason"], parsed.task) != choice or r._confirmation_is_claimed(parsed):
        raise ValueError("Explicit rule choice is not bound to this evaluation.")
    # Use the same host-side training/snapshot path as the legacy referee; never fit on Confirmation.
    strongest = facts["strongest_baseline"]
    fit_recipe = replace(parsed, confirmation_fraction=None)
    query_keys = r.static_ranking_query_keys(raw, parsed) if parsed.static_ranking else None
    r._register_recipe(parsed, document, digest)
    snapshots, _, _ = r._freeze_state(None, search, fit_recipe, subsets, "all_features", strongest, selected,
                                        "deploy_rule", development_query_keys=query_keys)
    rec = {k: v for k, v in facts.items() if k != "choice_evidence"}
    rec.update(eligible_rule=selected, primary_score=choice["selected_search_score"], metrics=scores[selected],
               comparison_rule_id=choice["comparison_rule_id"], rule_choice=choice)
    report = {**rec, "status": "QUALIFIED", "deployment_recommendation": "deploy_rule",
              "pre_holdout_recommendation": "deploy_rule", "deployed_rule": selected, "task": parsed.task}
    snapshots.update({"recipe.json": recipe_bytes, "report.json": r._json_bytes(report),
                      "rule_recommendation.json": r._json_bytes(rec)})
    r._commit_run(Path(output), snapshots)
    return report
