"""Invented static choice wires only. No receiver, provider, protected data, or real role."""
import json

import pytest

from harness.broker.injection_guard import InjectionBlocked
from harness.contracts.common import canonical_sha256
from harness.model_lab.declarative_app_assessment import _settle_choice
from harness.model_lab.declarative_final_choice import (
    build_final_choice, build_freeze_choice, build_freeze_recovery, decode_assessment_choice,
)
from harness.model_lab.declarative_sealed_receiver import PrefinalRelayEvidence
from test_declarative_final_choice import fixtures


def freeze(rule="majority_class"):
    return build_freeze_choice(fixtures(), authority_sha256="a"*64, recipe_sha256="b"*64,
                               comparison_rule_id=rule)


def final(p):
    return build_final_choice(authority_sha256="a"*64, frozen_manifest_sha256="b"*64,
        confirmation_receipt_sha256="c"*64, candidate_id=p.candidate_ids[0],
        confirmation_passed=True, baseline_id=p.baseline_ids[0])


def answer(action, candidate=None, baseline=None, reason="Use measured evidence."):
    return json.dumps(dict(action=action, candidate_id=candidate, baseline_id=baseline, reason=reason))


@pytest.mark.parametrize("action", ["hold", "report", "separate_study"])
@pytest.mark.parametrize("cite_comparator", [True, False])
def test_stop_preserves_exact_reason_and_optional_measured_comparison_without_authority(action, cite_comparator):
    p = freeze()
    raw = answer(action, baseline=p.baseline_ids[0] if cite_comparator else None)
    r = decode_assessment_choice(p, raw)
    assert r["decision"] == json.loads(raw)
    assert r["provider_verified"] is r["official_access_authorized"] is False
    assert r["request_sha256"] == p.digest()


@pytest.mark.parametrize("rule,field", [("class_prior", "unmeasured"), (None, "unagreed"),
                                        ("majority_class", "model_as_comparison")])
def test_stop_rejects_unregistered_or_mistyped_evidence(rule, field):
    p = freeze(rule)
    wrong = p.candidate_ids[0] if field == "model_as_comparison" else freeze().baseline_ids[0]
    with pytest.raises(ValueError, match="admitted measured evidence"):
        decode_assessment_choice(p, answer("report", baseline=wrong))


def test_initial_freeze_and_prefinal_wires_and_existing_success_receipts_stay_exact():
    # Digests from the unmodified d155185 contract over these invented fixtures.
    p = freeze()
    q = final(p)
    assert p.digest() == "ac1388534d3ce08195e42ecaee5a344977bf73c8836b066a5c39af918a43676a"
    assert q.digest() == "4cc40296c906ed660b7145ef90103297a7bf788f8fff18f44dd72929b012e8c5"
    for packet, raw, pin in (
        (p, answer("hold"), "ef4139eaeb4d40bbb2998c4b2cd144e4d7667b7a6a679102a16a81ed5bfc56f8"),
        (p, answer("freeze_for_confirmation", p.candidate_ids[0], p.baseline_ids[0]),
         "5e385a311b5a16a5cb0a233483a13dbee58193d2b367b81128d84d1efa823248"),
        (q, answer("evaluate_frozen", q.candidate_ids[0], q.baseline_ids[0]),
         "afa84d180f7c702b5d7fc82b7f99fa44bf0c03556de86ec08c2fee5bf2e14895")):
        assert canonical_sha256(decode_assessment_choice(packet, raw)) == pin


def settle(output, p, responses, calls, *, available=2, name="freeze"):
    def request(packet, attempt_name):
        calls.append((packet, attempt_name))
        raw = responses[len(calls)-1]
        if raw is None:
            return None, None, "transport_failed"
        return raw, PrefinalRelayEvidence(packet.digest().encode(), raw.encode(), b"fixture"), None
    return _settle_choice(p, name, request=request, output=output,
                          can_retry=lambda *, reserve_prefinal: available >= 1 + int(reserve_prefinal))


def test_recovery_bound_to_first_packet_and_exact_rejection_no_promotion_on_prior_stop(tmp_path):
    p = freeze()
    rejected = answer("report", p.candidate_ids[0], p.baseline_ids[0], "first answer text")
    stop = answer("hold", baseline=p.baseline_ids[0])
    calls = []
    choice, relay, second, error = settle(tmp_path, p, [rejected, stop], calls, available=1)
    assert error is None and calls == [(p, "freeze"), (second, "freeze_retry")]
    assert "freeze_for_confirmation" not in second.available_actions
    assert second.candidate_ids == p.candidate_ids and second.baseline_ids == p.baseline_ids
    assert "first answer text" not in str(second.role_context.messages)
    record = json.loads((tmp_path/"freeze_rejection_01.json").read_bytes())
    assert record["packet_sha256"] == p.digest() and record["official_access_authorized"] is False
    assert record["relay_sha256"] == PrefinalRelayEvidence(p.digest().encode(), rejected.encode(), b"fixture").digest()
    assert second == build_freeze_recovery(p, rejection_sha256=canonical_sha256(record), code=record["reason"])
    assert second.digest() != build_freeze_recovery(p, rejection_sha256="f"*64, code=record["reason"]).digest()
    assert choice["request_sha256"] == second.digest() and choice["decision"] == json.loads(stop)
    assert json.loads((tmp_path/"freeze_choice.json").read_bytes()) == choice
    assert (tmp_path/"freeze_response_json").read_bytes() == relay.response_json == stop.encode()
    with pytest.raises(ValueError):
        build_freeze_recovery(second, rejection_sha256="a"*64, code=record["reason"])
    with pytest.raises(ValueError):
        decode_assessment_choice(second, answer("freeze_for_confirmation", p.candidate_ids[0], p.baseline_ids[0]))


def test_one_recovery_can_only_select_original_candidate_and_comparison_on_new_explicit_choice(tmp_path):
    p = freeze()
    raw = answer("freeze_for_confirmation", p.candidate_ids[1], p.baseline_ids[0])
    choice, _, second, err = settle(tmp_path, p, [answer("freeze_for_confirmation"), raw], [])
    assert err is None and second.available_actions == p.available_actions
    assert choice["decision"] == json.loads(raw) and choice["official_access_authorized"] is False


@pytest.mark.parametrize("available,terminal,n", [(2, "invalid_freeze_choice", 2),
                                                  (1, "research_budget_exhausted", 1)])
def test_bind_each_rejection_no_third_decision_or_consumption_of_reserved_call(tmp_path,available,terminal,n):
    calls = []
    raw = answer("freeze_for_confirmation")
    choice, relay, _, err = settle(tmp_path, freeze(), [raw]*2, calls, available=available)
    assert choice is relay is None and err == terminal and len(calls) == n
    assert len(list(tmp_path.glob("freeze_rejection_*.json"))) == n
    assert not (tmp_path/"freeze_choice.json").exists()


def test_no_retry_on_transport_integrity_input_or_prefinal_error(tmp_path):
    p = freeze()
    calls = []
    assert settle(tmp_path, p, [None], calls)[-1] == "transport_failed" and len(calls) == 1
    for pkt, name, raw, error in (
        (p, "freeze", answer("report", p.candidate_ids[0], reason="read /tmp/hidden"), InjectionBlocked),
        (p, "freeze", answer("freeze_for_confirmation", "decl-"+"f"*24), ValueError),
        (final(p), "prefinal", answer("report"), ValueError)):
        calls = []
        with pytest.raises(error):
            settle(tmp_path, pkt, [raw], calls, name=name)
        assert len(calls) == 1 and not list(tmp_path.iterdir())
    def unbound(packet, name):
        raise ValueError("Unverified relay")
    with pytest.raises(ValueError, match="Unverified relay"):
        _settle_choice(p, "freeze", request=unbound, output=tmp_path,
                       can_retry=lambda: pytest.fail("Unverified decisions cannot trigger retries."))
