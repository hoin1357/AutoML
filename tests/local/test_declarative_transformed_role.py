"""Synthetic capability, relay and exact Search-to-freeze evidence; no real records."""
from copy import deepcopy
from dataclasses import replace
import json

import pytest

from harness._artifact_io import sha256
from harness.broker.context import RoleContext
from harness.broker.release import canonical_json
from harness.contracts.common import canonical_sha256
from harness.model_lab.declarative_dev_evidence import measured_dev_rows
from harness.model_lab.declarative_final_choice import build_freeze_choice
from harness.model_lab.declarative_finish_evidence import verify_prospective_search_finish
from harness.model_lab.orchestration import schema
from harness.model_lab.orchestration.context import _declarative_measurement_context
from harness.model_lab.orchestration.declarative_controller import _search_role_capability
from test_dot_assessment_transport import _exchange, provider
from test_declarative_final_choice import fixtures

V = "static-feature-transform.v1"
TYPES = {"tone": "categorical", "height": "numeric"}
POLICY = {"version": V, "features": {
    "tone": {"kind": "one_hot", "missing_tokens": [""], "missing": "bucket", "unknown": "all_zero"},
    "height": {"kind": "numeric", "missing_tokens": ["?"], "impute": "median", "constant": None},
}}
EXPERIMENT = {"estimator_id": "linear_regularized", "objective": "logloss",
              "params": {}, "feature_cols": ["tone", "height"], "preprocessing": POLICY}
RAW = {"action": "submit_candidate", "experiment": canonical_json(EXPERIMENT), "reason": None,
       "missing_signals": None, "recommended_bundle_id": None}
FINISH = RAW | {"action": "finish_search_for_assessment", "experiment": None, "reason": "Fixture complete."}


def role(version=None, *, fixture=False):
    params = {"fixture_only": fixture, "comparison_rule_id": "majority_class"}
    if version is not None:
        params["feature_transform_version"] = version
    instruction, wire, name, phase = _search_role_capability(params)
    return RoleContext((("system", instruction), ("user", canonical_json(phase))), "model_design", name, wire)


def test_profile_cannot_be_selected_by_llm_or_upgraded_by_omission():
    for decoder in (schema.decode_declarative_dev_turn, schema.decode_declarative_assessment_search_turn):
        with pytest.raises(ValueError):
            decoder(RAW)
    parse = lambda obj, **kw: schema.decode_declarative_assessment_search_turn(
        obj, feature_transform_version=V, column_types=kw.get("types", TYPES))
    assert parse(RAW)["experiment"] == EXPERIMENT
    for invalid in ({k: v for k, v in EXPERIMENT.items() if k != "preprocessing"},
                    EXPERIMENT | {"preprocessing": POLICY | {"fitted_state": {"forbidden": 3}}},
                    EXPERIMENT | {"preprocessing": POLICY | {"version": "different"}},
                    EXPERIMENT | {"feature_cols": ["tone"]}):
        with pytest.raises(ValueError):
            parse(RAW | {"experiment": canonical_json(invalid)})
    with pytest.raises(ValueError):
        parse(RAW, types={"height": "numeric", "tone": "numeric"})
    for version in (False, "", "auto"):
        with pytest.raises(ValueError): role(version)
    assert parse(FINISH) == FINISH
    assert parse(RAW | {"action": "measure_baseline", "experiment": '{"rule_id":"majority_class"}'})[
        "experiment"] == {"rule_id": "majority_class"}


def test_versioned_transport_does_not_accept_legacy_or_forged_search_schema(tmp_path):
    normal, opt = provider(tmp_path/"old"), provider(tmp_path/"new", feature_transform_version=V)
    old, new = role(), role(V)
    assert opt.run_spec()["feature_transform_version"] == V and "feature_transform_version" not in normal.run_spec()
    assert new.schema_name != old.schema_name and new.schema_json != old.schema_json and new.messages != old.messages
    assert normal.accepts(old) and not normal.accepts(new) and opt.accepts(new) and not opt.accepts(old)
    assert not opt.accepts(replace(new, schema_json=old.schema_json))
    from harness.broker.dot_transport import DotAgentMailboxTransport
    # Even a direct call to the underlying ordinary relay cannot create a request for the new schema.
    denied = DotAgentMailboxTransport._exchange(object(), new, timeout=1, max_response_bytes=1024)
    assert denied.status == "unsupported"


def test_finish_validates_registered_transform_profile_from_host_not_from_response(tmp_path):
    ctx = role(V); mb = tmp_path/"box"
    relay = provider(mb, feature_transform_version=V)
    raw = canonical_json(FINISH)
    path, _, result, _ = _exchange(relay, mb, ctx, raw=raw)
    assert result.status == "completed"
    pin = {"schema_version": "prospective-search-finish.v1",
           "request_context_sha256": canonical_sha256({"messages": ctx.messages, "schema": ctx.schema_json}),
           "raw_response_sha256": sha256(raw.encode()), "official_access_authorized": False, "provider_verified": False}
    state = {"status":"search_completed_for_assessment", "fixture_only": False, "official_evaluation": False,
             "stop_reason": FINISH["action"], "stop_rationale": FINISH["reason"], "prospective_assessment_search": True,
             "research": {"decision": {"action": FINISH["action"], "source": "researcher"}},
             "binding": {"assessment_host_authority": "a"*64, "feature_transform_version": V,
                         "schema":sha256(ctx.schema_json.encode()), "instruction":sha256(ctx.messages[0][1].encode())},
             "search_finish_receipt": pin}
    kwargs=dict(state=state, request_json=path.read_bytes(), response_json=(path.parent/"response.json").read_bytes(),
                diagnostic_json=(path.parent/"diagnostic.json").read_bytes(), expected_host_authority_sha256="a"*64,
                expected_model="gpt-6.2-astra", expected_effort="ultra")
    assert len(verify_prospective_search_finish(**kwargs, feature_transform_version=V)) == 64
    with pytest.raises(ValueError):
        verify_prospective_search_finish(**kwargs)
    with pytest.raises(ValueError):
        verify_prospective_search_finish(**(kwargs | {"state":state | {"fixture_only":True}}), feature_transform_version=V)


def transformed_measurement():
    state = fixtures()
    state["transform_column_types"] = TYPES
    state["binding"].update(feature_transform_version=V, transform_ontology=canonical_sha256(TYPES))
    entry = state["declarative_measurements"][1]
    entry["experiment"] = deepcopy(EXPERIMENT)
    entry["binding"]["spec_sha256"] = canonical_sha256(entry["experiment"])
    entry["experiment_id"] = "decl-" + canonical_sha256(entry["binding"])[:24]
    entry["measurement"].update(feature_transform_version=V, preprocessing_sha256=canonical_sha256(POLICY))
    entry["measurement_sha256"] = canonical_sha256(entry["measurement"])
    return state, entry


def test_freeze_role_gets_exact_unfitted_chosen_experiment_only():
    state, entry = transformed_measurement()
    rows = measured_dev_rows(state)
    assert "experiment" not in next(r for r in rows if r["measurement_kind"]=="model")
    packet = build_freeze_choice(state, authority_sha256="a"*64, recipe_sha256="b"*64,
                                  comparison_rule_id="majority_class")
    content = json.loads(packet.role_context.messages[1][1])
    assert len(content["models"]) == 1
    assert content["models"][0]["experiment"] == EXPERIMENT
    assert content["models"][0]["experiment_id"] == entry["experiment_id"]
    # Even independently rehashed field edits cannot change fitted-policy intent.
    entry["measurement"]["preprocessing_sha256"] = "9"*64
    entry["measurement_sha256"] = canonical_sha256(entry["measurement"])
    assert not [r for r in measured_dev_rows(state) if r["measurement_kind"] == "model"]


def test_bad_ontology_binding_and_new_policy_only_on_new_profile():
    state, _ = transformed_measurement()
    state["transform_column_types"] = {"height":"numeric", "tone":"numeric"}
    assert measured_dev_rows(state) == []
    state["binding"].pop("feature_transform_version")
    assert not [r for r in measured_dev_rows(state) if r.get("experiment_id") == state["declarative_measurements"][1]["experiment_id"]]


def test_search_context_repeats_exact_policy_and_never_fitted_state():
    from types import SimpleNamespace
    recipe = SimpleNamespace(task="binary", target_col="outcome", feature_cols=list(TYPES), column_types=TYPES)
    entry = {"action":"submit_candidate", "evaluation_status":"reserved", "experiment_id":"decl-"+"b"*24,
             "experiment":EXPERIMENT, "fit_vocabulary":["fabricated"], "train_median":5}
    projected = _declarative_measurement_context(entry, recipe, feature_transform_version=V)
    assert projected["experiment"] == EXPERIMENT
    assert "fit_vocabulary" not in canonical_json(projected) and "train_median" not in canonical_json(projected)


@pytest.mark.parametrize("fixture,prior_instruction", [
    (True, "e0f06d5756ccf85b99473a21f73c50fb9e66c47e4ad2655252aaa498954f726b"),
    (False, "c6c122ecd1b1226a4d5e87dd7e3de5fe90749a28eeeb6774caae6c23b1cc508c"),
])
def test_legacy_prospective_wire_golden_from_stage5(fixture, prior_instruction):
    ctx = role(fixture=fixture)
    assert sha256(ctx.messages[0][1].encode()) == prior_instruction
    assert sha256(ctx.schema_json.encode()) == "ef1f78171638670fca5360e2a95f6d6197ea24dac03ed913148dc5d4d48067ce"
