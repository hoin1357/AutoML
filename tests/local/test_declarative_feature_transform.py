"""Synthetic-only behavioral and failure tests of the opt-in static transform."""
from copy import deepcopy
import hashlib
import json

import numpy as np
import pytest

from harness.model_lab import declarative_feature_transform as ft


def num(impute="median", tokens=("",), constant=None):
    return {"kind": "numeric", "missing_tokens": list(tokens), "impute": impute, "constant": constant}


def cat(missing="bucket", unknown="all_zero", tokens=("",)):
    return {"kind": "one_hot", "missing_tokens": list(tokens), "missing": missing, "unknown": unknown}


def spec(**cols):
    return {"version": ft.TRANSFORM_VERSION, "features": cols}


def fitted():
    return ft.fit_transform_state(spec(n=num(), c=cat()), ["n", "c"], {"c": "categorical", "n": "number"},
                                  [["1", "NA"], ["3", "001"], ["", ""], ["100", "1"], ["3", "missing"]])


def test_train_only_median_and_ordinally_sorted_tagged_vocab_survive_json_roundtrip():
    state = fitted()
    assert state["columns"] == [{"kind": "numeric", "fill": 3.0}, {"kind": "one_hot", "vocabulary": [
        {"tag": "value", "value": "001"}, {"tag": "value", "value": "1"},
        {"tag": "value", "value": "NA"}, {"tag": "value", "value": "missing"}, {"tag": "missing"}]}]
    wire = json.dumps(state, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    replay = json.loads(wire)
    assert ft.validate_transform_state(replay, expected_feature_cols=("n", "c"),
                                       expected_spec=spec(n=num(), c=cat())) == 6
    first = ft.transform_state_sha256(replay)
    assert first == hashlib.sha256(wire).hexdigest()
    result = ft.apply_transform_state(replay, [["", "001"], ["9999", " 1"], ["", "NA"],
                                                ["123", "missing"], ["4", ""]])
    assert result.dtype == np.float64
    np.testing.assert_array_equal(result, [[3, 1, 0, 0, 0, 0], [9999, 0, 0, 0, 0, 0], [3, 0, 0, 1, 0, 0],
                                           [123, 0, 0, 0, 1, 0], [4, 0, 0, 0, 0, 1]])
    assert ft.transform_state_sha256(replay) == first  # No fitting/learning on new rows.
    # A different actual training fold must not share statistics or vocab.
    fold = ft.fit_transform_state(spec(n=num(), c=cat()), ["n", "c"], {"n": "numeric", "c": "string"},
                                  [["2", "OnlyHere"], ["4", "onlyHere"], ["20", ""]])
    assert fold["encoded_width"] == 4
    np.testing.assert_array_equal(ft.apply_transform_state(fold, [["", "001"]]), [[4, 0, 0, 0]])


def test_all_missing_explicit_policy_no_auto_substitution():
    rows = [["?"], ["?"]]
    with pytest.raises(ValueError, match="requires observed training"):
        ft.fit_transform_state(spec(n=num(tokens=["?"])), ["n"], {"n": "integer"}, rows)
    with pytest.raises(ValueError, match="rejected missing"):
        ft.fit_transform_state(spec(n=num("reject", tokens=["?"])), ["n"], {"n": "integer"}, rows)
    state = ft.fit_transform_state(spec(n=num("constant", ["?"], -2.5)), ["n"], {"n": "float"}, rows)
    np.testing.assert_array_equal(ft.apply_transform_state(state, [["?"], ["+1.25e2"]]), [[-2.5], [125]])
    bucket = ft.fit_transform_state(spec(c=cat(tokens=["?"])), ["c"], {"c": "category"}, rows)
    assert bucket["encoded_width"] == 1
    np.testing.assert_array_equal(ft.apply_transform_state(bucket, [["?"], ["new"]]), [[1], [0]])


def test_missing_and_unknown_have_distinct_reject_policies_and_safe_errors():
    state = ft.fit_transform_state(spec(c=cat("reject", "reject", ["private-secret-token"])), ["c"],
                                   {"c": "enum"}, [["known"]])
    for token, kind in (("private-secret-token", "missing"), ("private-other", "category")):
        with pytest.raises(ValueError, match=kind) as e:
            ft.apply_transform_state(state, [[token]])
        assert token not in str(e.value)
    with pytest.raises(ValueError, match="rejected missing"):
        ft.fit_transform_state(spec(c=cat("reject")), ["c"], {"c": "text"}, [[""]])
    state = ft.fit_transform_state(spec(c=cat(tokens=[])), ["c"], {"c": "string"}, [[""]])
    assert state["columns"][0]["vocabulary"] == [{"tag": "value", "value": ""}, {"tag": "missing"}]


@pytest.mark.parametrize("broken", [
    {}, {"version": "other", "features": {"n": num()}},
    {**spec(n=num()), "default": "guess"}, spec(n=num(), surprise=cat()), spec(n={}),
    spec(n={**num(), "strategy": "auto"}), spec(n={k: v for k, v in num().items() if k != "constant"}),
    spec(n=num("mean")), spec(n=num("median", constant=0)), spec(n=num("constant")),
    spec(n=num("constant", constant=True)), spec(n=num("constant", constant=1e13)),
    spec(n=num("constant", constant=float("nan"))), spec(n=num(tokens=["?", "?"])),
    spec(n={"kind": "one_hot", "missing_tokens": [], "unknown": "all_zero"}), spec(n=cat("drop")),
    spec(n=cat(unknown="extend")), spec(n={**cat(), "missing_tokens": [""] * 17}),
    spec(n={**cat(), "missing_tokens": None}), spec(n={**cat(), "missing_tokens": [None]}),
])
def test_closed_policy_and_conditional_fields(broken):
    with pytest.raises(ValueError):
        ft.validate_preprocessing(broken, ["n"], {"n": "number"})


@pytest.mark.parametrize(("policy", "types"), [(num(), {}), (num(), {"n": "string"}),
                                               (cat(), {"n": "number"}), (cat(), {"n": "identifier"}),
                                               (num(), {"n": "date"}), (num(), None)])
def test_require_explicit_matching_ontology(policy, types):
    with pytest.raises(ValueError):
        ft.fit_transform_state(spec(n=policy), ["n"], types, [["2"]])


@pytest.mark.parametrize("token", ["", "NA", "NaN", "1e309", "-Inf", "1000000000001", "1_000", True, None, 2])
def test_invalid_numeric_never_auto_imputed_or_coerced(token):
    policy = spec(n=num("median", ["?"]))
    state = ft.fit_transform_state(policy, ["n"], {"n": "integer"}, [["1"]])
    with pytest.raises(ValueError):
        ft.apply_transform_state(state, [[token]])
    with pytest.raises(ValueError):
        ft.fit_transform_state(policy, ["n"], {"n": "integer"}, [[token]])


def test_policy_state_detached_from_callers_and_each_other():
    policy = spec(c=cat())
    state = ft.fit_transform_state(policy, ["c"], {"c": "category"}, [["original"]])
    before = ft.transform_state_sha256(state)
    policy["features"]["c"]["missing_tokens"].append("original")
    assert before == ft.transform_state_sha256(state)
    with pytest.raises(ValueError):
        ft.validate_transform_state(state, expected_spec=policy)
    with pytest.raises(ValueError):
        ft.validate_transform_state(state, expected_feature_cols=["other"])


@pytest.mark.parametrize("mutate", [
    lambda s: s.update(version="v0"), lambda s: s.update(encoded_width=True),
    lambda s: s.update(encoded_width=2), lambda s: s.update(path="/unused"),
    lambda s: s["columns"].pop(), lambda s: s["columns"][0].update(fill=float("inf")),
    lambda s: s["columns"][1]["vocabulary"].reverse(), lambda s: s["columns"][1]["vocabulary"].pop(),
    lambda s: s["columns"][1]["vocabulary"][0].update(value="NA"),
    lambda s: s["columns"][1]["vocabulary"][0].update(value=""),
    lambda s: s["columns"][1]["vocabulary"][0].update(payload="x"),
    lambda s: s["columns"][1]["vocabulary"][0].update(tag="missing"),
    lambda s: s["feature_cols"].reverse(), lambda s: s.update(columns="not-a-list"),
])
def test_forged_structural_state_rejected(mutate):
    state = deepcopy(fitted())
    mutate(state)
    with pytest.raises(ValueError):
        ft.apply_transform_state(state, [["1", "known"]])


def test_constant_and_reject_fill_invariants():
    for r in [num("reject"), num("constant", constant=3)]:
        s = ft.fit_transform_state(spec(n=r), ["n"], {"n": "float"}, [["1"]])
        s["columns"][0]["fill"] = 5
        with pytest.raises(ValueError):
            ft.validate_transform_state(s)


def test_order_is_raw_feature_order_not_policy_map_order_or_lexicographic_order():
    raw = [["a2", "b2"], ["a1", "b1"]]
    state = ft.fit_transform_state(spec(a=cat("reject"), z=cat("reject")), ["z", "a"],
                                   {"a": "category", "z": "text"}, raw)
    np.testing.assert_array_equal(ft.apply_transform_state(state, [["a2", "b1"]]), [[0, 1, 1, 0]])


@pytest.mark.parametrize("bad", [[], ["1"], [None], [[]], [["1", "extra"]], [["a" * 1025]],
                                 [["\ud800"]], iter([["1"]])])
def test_bounded_raw_lexical_input_shape(bad):
    with pytest.raises(ValueError):
        ft.fit_transform_state(spec(c=cat()), ["c"], {"c": "category"}, bad)


def test_raw_category_and_encoded_width_and_no_pruning():
    pol = {f"f{i}": num("reject") for i in range(65)}
    with pytest.raises(ValueError):
        ft.fit_transform_state(spec(**pol), list(pol), {k: "numeric" for k in pol}, [["1"] * len(pol)])
    cols = ["a", "b", "c", "d"]
    policy = spec(**{c: cat("reject", tokens=[]) for c in cols})
    rows = [[str(i)] * 4 for i in range(64)]
    state = ft.fit_transform_state(policy, cols, {c: "category" for c in cols}, rows)
    assert state["encoded_width"] == 256
    with pytest.raises(ValueError, match="Categorical width"):
        ft.fit_transform_state(spec(a=cat()), ["a"], {"a": "categorical"}, [[str(i)] for i in range(64)])
    cols = [*cols, "e"]
    with pytest.raises(ValueError, match="dimensions"):
        ft.fit_transform_state(spec(**{c: cat("reject") for c in cols}), cols, {c: "category" for c in cols},
                               [[str(i)] * 5 for i in range(64)])


def test_dense_allocation_budget_precedes_allocation(monkeypatch):
    cols = ["a", "b", "c", "d"]
    p = spec(**{c: cat("reject", tokens=[]) for c in cols})
    rows = [[str(i)] * 4 for i in range(64)]
    state = ft.fit_transform_state(p, cols, {c: "category" for c in cols}, rows)
    monkeypatch.setattr(np, "zeros", lambda *a, **k: pytest.fail("must fail before allocation"))
    with pytest.raises(ValueError, match="dimensions"):
        ft.apply_transform_state(state, [rows[0]] * 12501)
    too_many = [rows[i % 64] for i in range(12501)]
    with pytest.raises(ValueError, match="dimensions"):
        ft.fit_transform_state(p, cols, {c: "category" for c in cols}, too_many)


def test_actual_one_mib_state_budget_includes_utf8_and_policy():
    # Precise UTF-8 bytes, not code points: four 64-wide columns of
    # 1024-character supplementary-codepoint tokens exceed 1 MiB with framing.
    names = list("abcd")
    rows = [[chr(0x1F400 + i) * 1024] * 4 for i in range(64)]
    with pytest.raises(ValueError, match="Invalid fitted"):
        ft.fit_transform_state(spec(**{n: cat("reject") for n in names}), names, {n: "text" for n in names}, rows)
