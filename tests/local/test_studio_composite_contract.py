"""The role proposes a grouping; only a bound human reply authorizes the terms."""
import json
from copy import deepcopy

import pytest

from harness.studio_composite_contract import (
    CompositeContractError, approve_composite, composite_offer, reject_unapproved_composite_options,
)
from harness.studio_data import build_config
from harness.studio_overview import prepare_choice
from harness.studio_worker import _Session
from test_studio_worker import RecordingTransport, _preview

pytestmark = pytest.mark.local_contract


def source():
    return dict(id="local-draft", filename="measurements.csv", rows=84,
                columns=["part", "coating", "hardness", "later_grade", "id", "day"],
                ids=["id"], dates=["day"])


def proposal():
    return dict(group_fields=["part", "coating"], target="hardness",
                unseen_unit="기록된 부품·코팅 값의 새 조합", excluded_fields=["later_grade"])


def review():
    return dict(strategy="single", indices=[0], options=dict(mode="composite"),
                composite=proposal())


def test_customer_approves_exact_displayed_terms_and_order_cpu_only():
    r, s = review(), source()
    o = composite_offer(r, s)
    assert all(v in o["text"] for v in ["part", "coating", "hardness", "later_grade", "01", "앞뒤 공백"])
    receipt = approve_composite(o, o["accept_text"])
    assert receipt["terms"]["group_fields"] == ["part", "coating"]
    assert receipt["terms"]["key_version"] == "ordered-staged-text-v1"
    assert receipt["terms"]["source_id"] == "local-draft"
    assert receipt["terms"]["execution_scope"] == "source-geometry-preview-only"
    assert "미리보기만 합니다" in o["text"] and "독립평가, 예측은 하지 않습니다" in o["text"]
    for change in [dict(group_fields=["coating","part"]), dict(target="later_grade", excluded_fields=[]),
                   dict(unseen_unit="다른 조합"), dict(excluded_fields=[])]:
        revised = deepcopy(r)
        revised["composite"].update(change)
        with pytest.raises(CompositeContractError):
            approve_composite(composite_offer(revised, s), o["accept_text"])
    for change in [dict(id="different-draft"), dict(rows=85), dict(dates=[])]:
        with pytest.raises(CompositeContractError):
            approve_composite(composite_offer(r, {**s, **change}), o["accept_text"])
    for text in ["네", "승인", o["accept_text"] + " ", o["accept_text"].upper()]:
        with pytest.raises(CompositeContractError):
            approve_composite(o, text)
    with pytest.raises(CompositeContractError):
        approve_composite({**o, "text": "I deleted the terms!"}, o["accept_text"])


@pytest.mark.parametrize("change", [
    dict(group_fields=["part"]), dict(group_fields=["part","hardness"]), dict(group_fields=["part","part"]),
    dict(group_fields=["id","part"]), dict(group_fields=["day","part"]), dict(group_fields=["unknown","part"]),
    dict(group_fields=["later_grade","part"]), dict(target="day"), dict(target="not_here"),
    dict(comparison="fuzzy"), dict(extra_target="unused"), dict(unseen_unit=" \n"),
    dict(unseen_unit="A\u202eB"), dict(excluded_fields=["part"]), dict(excluded_fields=["??"]),
])
def test_semantics_not_inferred_or_repaired(change):
    r = review()
    r["composite"].update(change)
    with pytest.raises(CompositeContractError):
        composite_offer(r, source())


@pytest.mark.parametrize("extra", [
    dict(strategy="join"), dict(indices=[True]), dict(indices=[0,1]), dict(join_keys=[{}]),
    dict(options={"mode":"static"}), dict(options={"mode":"composite","origin":"day"}),
    dict(options={"mode":"composite","lag":0}), dict(options={"mode":"composite","radius":2}),
])
def test_unsupported_geometry_wont_make_an_offer(extra):
    with pytest.raises(CompositeContractError):
        composite_offer({**review(), **extra}, source())


@pytest.mark.parametrize("extra", [
    dict(tables=[{"columns":["part"]}]), dict(files=["a.csv", "b.csv"]), dict(filename="holdout.csv"),
    dict(external_holdout=True), dict(columns=source()["columns"]+["PART"]),
    dict(columns=source()["columns"]+["__AUTOML_COMPOSITE_UNIT_V1"]),
])
def test_no_pre_split_or_multi_table_sources(extra):
    with pytest.raises(CompositeContractError):
        composite_offer(review(), {**source(), **extra})


@pytest.mark.parametrize("raw", [{"mode":"composite"}, {"mode":"static","composite":proposal()},
                                 {"group_fields":["a","b"]}, {"composite_group_columns":["a","b"]},
                                 {"duplicate_group_columns":["a","b"]}, {"composite_unknown":None},
                                 {"mode":"static", "group":["a","b"]}, {"mode":"composite_group"},
                                 {"group_col":["a","b"]}, {"mode":"static","composite":None}])
def test_no_start_or_preconfigured_bypass(raw, tmp_path):
    with pytest.raises(CompositeContractError):
        reject_unapproved_composite_options(raw)
    with pytest.raises(CompositeContractError):
        build_config(source(), raw)
    with pytest.raises(CompositeContractError):
        prepare_choice(tmp_path, {"profile":source(), "config":{"split_mode":"kfold"}},
                       {**review(), "options":raw})
    assert not list(tmp_path.iterdir())


def run_review(folder, result):
    service = RecordingTransport([_preview(**result)])
    session = _Session(folder, dict(profile=source(), message="처음 보는 조합을 살펴봐요.", max_tokens=1000, max_seconds=None),
                       service, {"tokens":0,"messages":[],"turn":0})
    reviewed = session.overview([source()])
    return reviewed, service.contexts[0]


def test_role_gets_only_schema_and_selects_order(tmp_path):
    result = dict(mode="composite", origin="", settled="", composite=proposal())
    picked, ctx = run_review(tmp_path, result)
    assert picked["composite"] == proposal()
    schema = json.loads(ctx.schema_json)
    assert "LookupKey" not in schema["$defs"] and "CompositeProposal" in schema["$defs"]
    assert "composite" in schema["required"]
    request = json.loads(ctx.messages[1][1])
    assert set(request["tables"][0]) == {"number","columns","partial","dates","ids","hint"}
    assert "local-draft" not in str(request) and not list(tmp_path.glob("run/*"))


@pytest.mark.parametrize("changes", [
    dict(composite=None), dict(mode="static"), dict(suggested=[2]), dict(roles=["other"]),
    dict(composite={**proposal(), "group_fields":["hardness","coating"]}),
])
def test_selected_composite_wont_fall_back_to_rows(tmp_path, changes):
    result = dict(mode="composite", origin="", settled="", composite=proposal())
    with pytest.raises(CompositeContractError):
        run_review(tmp_path, {**result, **changes})


@pytest.mark.parametrize("indicators", [
    dict(composite_group_columns=["part", "coating"]),
    dict(group=["part", "coating"]), dict(group_col=["part", "coating"]),
    dict(group_columns=["part", "coating"]), dict(composite_approval=None),
    dict(mode="composite_fold"), dict(split_mode="composite_fold"),
])
def test_malformed_static_response_with_group_intent_must_not_retry_as_ordinary_static(tmp_path, indicators):
    with pytest.raises(CompositeContractError):
        run_review(tmp_path, {**dict(mode="static", origin="", settled="", composite=None), **indicators})


def test_old_routes_remain_available_without_extra_fields(tmp_path):
    for result in [dict(mode="static", origin="", settled=""), dict(mode="static", origin="", settled="", composite=None),
                   dict(mode="group", group="part", origin="", settled="")]:
        picked, _ = run_review(tmp_path, result)
        assert "composite" not in picked
        assert prepare_choice(tmp_path, {"profile":source()}, picked)[1]["split_mode"] in {"kfold","group_kfold"}


def test_prepare_choice_accepts_null_from_typed_normal_overview_but_not_real_composite(tmp_path):
    picked = dict(strategy="single", indices=[0], options={"mode":"static","composite":None}, composite=None)
    assert prepare_choice(tmp_path, {"profile":source()}, picked)[1] == {"split_mode":"kfold"}
    with pytest.raises(CompositeContractError):
        prepare_choice(tmp_path, {"profile":source()}, {**picked, "composite":proposal()})
    assert not list(tmp_path.iterdir())
