"""Mechanical outer split checks using invented data only."""
import csv
from dataclasses import asdict
from hashlib import sha256
import io
import pytest

from harness.contracts.common import canonical_json, canonical_sha256
from harness.model_lab.declarative_combined_plan import CombinedOuterSplitPlan
from harness.model_lab.declarative_combined_partition import derive_combined_static_partitions
from harness.source_intake_reservation import CombinedDerivation
from harness.studio_data import prepare_data


_SOURCE_BINDING = "1" * 64
_ROLE_EVIDENCE = "2" * 64
_HEADER = ["obs_id", "area", "site", "feature", "outcome", "memo"]


def _csv(header, rows, *, terminator="\n"):
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator=terminator)
    writer.writerow(header)
    writer.writerows(rows)
    return output.getvalue().encode("utf-8")


def _records(raw):
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    header = next(reader)
    return header, list(reader)


def _rows(n):
    return [[str(i), f"area-{i % 5}", f"site-{i % 11}", f"00{i}", str(i % 7),
             f"합성 {i}, \"quoted\"\nnext"] for i in range(n)]


def _plan(**updates):
    document = dict(schema_version="combined-outer-split-plan.v1", task="regression", target_col="outcome",
                    grain_columns=["obs_id"], row_grain_table=None, strategy="position_hash", group_cols=[],
                    fraction_numerator=1, fraction_denominator=5, seed=17,
                    decision_time="At observation before outcome.", prediction_horizon="Same observation.",
                    rationale="Independent observations with documented physical record keys.")
    return CombinedOuterSplitPlan.model_validate({**document, **updates})


def _split(raw, plan=None, **updates):
    plan = _plan() if plan is None else plan
    pins = dict(expected_source_sha256=sha256(raw).hexdigest(), expected_plan_sha256=plan.plan_sha256,
                source_binding_sha256=_SOURCE_BINDING, role_evidence_sha256=_ROLE_EVIDENCE)
    return derive_combined_static_partitions(raw, plan, **{**pins, **updates})


def _reference_rank(plan, value, *, binding=_SOURCE_BINDING):
    prefix = canonical_json({"schema_version": "combined-outer-unit-rank.v1", "strategy": plan.strategy,
                             "source_binding_sha256": binding, "seed": plan.seed}) + b"\0"
    key = canonical_json(value)
    return sha256(prefix + key).digest(), key


def _reference_position_holdout(plan, count):
    ordered = sorted(range(count), key=lambda i: (_reference_rank(plan, i)[0], i))
    return sorted(ordered[:count * plan.fraction_numerator // plan.fraction_denominator])


def test_position_exact_floor_order_membership_receipts_and_studio_canonical_bytes(tmp_path):
    plan, rows = _plan(), _rows(103)
    raw = _csv(_HEADER, rows)
    result = _split(raw, plan)
    hold_ids = _reference_position_holdout(plan, len(rows))
    selected = set(hold_ids)
    dev_ids = [i for i in range(len(rows)) if i not in selected]
    assert len(hold_ids) == 20 and len(dev_ids) == 83
    assert result.development_csv == _csv(_HEADER, [rows[i] for i in dev_ids], terminator="\r\n")
    assert result.holdout_csv == _csv(_HEADER, [rows[i] for i in hold_ids], terminator="\r\n")
    assert (result.full_units, result.development_units, result.holdout_units) == (103, 83, 20)
    assert result.derivation == CombinedDerivation(
        full_normalized_sha256=sha256(raw).hexdigest(),
        development_sha256=sha256(result.development_csv).hexdigest(),
        holdout_sha256=sha256(result.holdout_csv).hexdigest(),
        full_rows=103, development_rows=83, holdout_rows=20,
        development_membership_sha256=canonical_sha256(dev_ids),
        holdout_membership_sha256=canonical_sha256(hold_ids),
        plan_sha256=plan.plan_sha256, role_evidence_sha256=_ROLE_EVIDENCE)
    # Round-trip the existing Studio data canonicalizer using only a
    # disposable synthetic DEV snapshot (no production app/store).
    upload = tmp_path / "invented.csv"
    prepared = tmp_path / "prepared.csv"
    upload.write_bytes(result.development_csv)
    prepare_data(upload, prepared)
    assert prepared.read_bytes() == result.development_csv
    assert "합성" not in repr(result)  # prevent inadvertent raw repr of child bytes
    assert set(asdict(result.derivation)) == {
        "full_normalized_sha256", "development_sha256", "holdout_sha256", "full_rows",
        "development_rows", "holdout_rows", "development_membership_sha256",
        "holdout_membership_sha256", "plan_sha256", "role_evidence_sha256"}


def test_position_determinism_label_independence_and_explicit_reorder_semantics():
    rows, plan = _rows(103), _plan()
    raw = _csv(_HEADER, rows)
    first, repeat = _split(raw, plan), _split(raw, plan)
    assert first == repeat
    mutated = [row[:4] + [f"outcome-{i}"] + row[5:] for i, row in enumerate(rows)]
    changed = _split(_csv(_HEADER, mutated), plan)
    assert changed.derivation.development_membership_sha256 == first.derivation.development_membership_sha256
    assert changed.derivation.holdout_membership_sha256 == first.derivation.holdout_membership_sha256
    assert changed.derivation.full_normalized_sha256 != first.derivation.full_normalized_sha256
    assert changed.derivation.holdout_sha256 != first.derivation.holdout_sha256

    # Position mode binds logical ordinal addresses within the original
    # body. Reordering is a different body, not a stable observation key.
    reordered = _split(_csv(_HEADER, list(reversed(rows))), plan)
    assert reordered.derivation.holdout_membership_sha256 == first.derivation.holdout_membership_sha256
    assert reordered.derivation.full_normalized_sha256 != first.derivation.full_normalized_sha256
    assert {row[0] for row in _records(reordered.holdout_csv)[1]} != {
        row[0] for row in _records(first.holdout_csv)[1]}
    other_source = _split(raw, plan, source_binding_sha256="3" * 64)
    other_seed = _split(raw, _plan(seed=18))
    assert all(item.derivation.holdout_membership_sha256 != first.derivation.holdout_membership_sha256
               for item in (other_source, other_seed))


def test_group_composite_exact_lexical_units_floor_and_reordered_rows():
    plan = _plan(strategy="group_hash", group_cols=["area", "site"])
    keys = [("a", "bc"), ("ab", "c")] + [(f"a{i}", f"b{i}") for i in range(9)]
    rows = []
    for size, key in enumerate(keys, 6):
        for _ in range(size):
            i = len(rows)
            rows.append([str(i), *key, f"f{i}", str(i % 2), ""])
    # Deliberately interleave groups.
    rows = rows[::2] + rows[1::2]
    result = _split(_csv(_HEADER, rows), plan)
    selected = set(sorted(keys, key=lambda key: _reference_rank(plan, list(key)))[:2])
    held_ids = [i for i, row in enumerate(rows) if tuple(row[1:3]) in selected]
    dev_ids = [i for i in range(len(rows)) if i not in set(held_ids)]
    assert (result.full_units, result.development_units, result.holdout_units) == (11, 9, 2)
    assert result.derivation.holdout_rows == len(held_ids)
    assert result.derivation.development_rows == len(dev_ids)
    assert result.derivation.holdout_membership_sha256 == canonical_sha256(held_ids)
    assert result.derivation.development_membership_sha256 == canonical_sha256(dev_ids)
    assert _records(result.holdout_csv) == (_HEADER, [rows[i] for i in held_ids])
    assert _records(result.development_csv) == (_HEADER, [rows[i] for i in dev_ids])
    reverse = _split(_csv(_HEADER, list(reversed(rows))), plan)
    assert {tuple(row[1:3]) for row in _records(reverse.holdout_csv)[1]} == selected
    assert _records(reverse.holdout_csv)[1] == list(reversed(_records(result.holdout_csv)[1]))
    assert reverse.derivation.holdout_membership_sha256 != result.derivation.holdout_membership_sha256
    changed_labels = [row[:4] + ["different-label"] + row[5:] for row in rows]
    changed = _split(_csv(_HEADER, changed_labels), plan)
    assert changed.derivation.holdout_membership_sha256 == result.derivation.holdout_membership_sha256


def test_exact_duplicate_crossing_fails_without_reassignment_but_same_side_is_preserved():
    plan = _plan(grain_columns=[], row_grain_table="input")
    rows = _rows(100)
    hold_ids = _reference_position_holdout(plan, len(rows))
    dev_ids = [i for i in range(len(rows)) if i not in set(hold_ids)]
    crossing = [list(row) for row in rows]
    crossing[hold_ids[0]] = crossing[dev_ids[0]][:]
    with pytest.raises(ValueError, match="Exact source records cross"):
        _split(_csv(_HEADER, crossing), plan)
    same_side = [list(row) for row in rows]
    same_side[dev_ids[1]] = same_side[dev_ids[0]][:]
    good = _split(_csv(_HEADER, same_side), plan)
    # Not an invented row ID or hidden replacement/deduplication.
    assert _records(good.development_csv) == (_HEADER, [same_side[i] for i in dev_ids])
    assert _records(good.holdout_csv) == (_HEADER, [same_side[i] for i in hold_ids])
    assert good.derivation.full_rows == len(rows)


def test_row_and_group_minima_use_exact_integer_fraction_without_retry():
    # 35 rows at exactly floor(35/7)=5 held; preserve all 30 DEV.
    fit = _split(_csv(_HEADER, _rows(35)), _plan(fraction_numerator=1, fraction_denominator=7))
    assert (fit.derivation.development_rows, fit.derivation.holdout_rows) == (30, 5)
    with pytest.raises(ValueError, match="row minima"):
        _split(_csv(_HEADER, _rows(35)), _plan(fraction_numerator=2, fraction_denominator=5))
    with pytest.raises(ValueError, match="row minima"):
        _split(_csv(_HEADER, _rows(34)))
    rows = _rows(36)
    for i, row in enumerate(rows):
        row[1] = f"g{i // 3}"
    grouped = _plan(strategy="group_hash", group_cols=["area"])
    good = _split(_csv(_HEADER, rows), grouped)
    assert (good.full_units, good.holdout_units, good.derivation.holdout_rows) == (12, 2, 6)
    # One selected group does not have five rows; don't choose extra groups.
    with pytest.raises(ValueError, match="row minima"):
        _split(_csv(_HEADER, rows), _plan(strategy="group_hash", group_cols=["area"],
                                        fraction_numerator=1, fraction_denominator=10))
    for i, row in enumerate(rows):
        row[1] = f"g{i % 9}"
    with pytest.raises(ValueError, match="empty unit set"):
        _split(_csv(_HEADER, rows), _plan(strategy="group_hash", group_cols=["area"],
                                        fraction_numerator=1, fraction_denominator=10))


def test_missing_blank_and_nonunique_physical_keys_fail_safely():
    rows = _rows(60)
    missing = [row[1:] for row in rows]
    with pytest.raises(ValueError, match="columns are absent"):
        _split(_csv(_HEADER[1:], missing))
    rows[0][0] = " \t "
    with pytest.raises(ValueError, match="nonblank"):
        _split(_csv(_HEADER, rows))
    rows[0][0] = rows[1][0]
    with pytest.raises(ValueError, match="not unique"):
        _split(_csv(_HEADER, rows))
    rows[0][0] = "0"
    rows[0][1] = ""
    with pytest.raises(ValueError, match="nonblank"):
        _split(_csv(_HEADER, rows), _plan(strategy="group_hash", group_cols=["area"]))


def test_exact_identity_and_unstable_studio_inputs_rejected_before_return():
    rows, plan = _rows(60), _plan()
    raw = _csv(_HEADER, rows)
    for overrides in ({"expected_source_sha256": "0" * 64}, {"expected_plan_sha256": "0" * 64},
                      {"source_binding_sha256": "invalid"}, {"role_evidence_sha256": "invalid"}):
        with pytest.raises(ValueError):
            _split(raw, plan, **overrides)
    pinned = plan.plan_sha256
    plan.grain_columns.append("outcome")
    with pytest.raises(ValueError):
        _split(raw, plan, expected_plan_sha256=pinned)
    with pytest.raises(ValueError, match="header would change"):
        _split(_csv([*_HEADER[:-1], " memo"], rows), _plan())
    rows[0] = [""] * len(_HEADER)
    with pytest.raises(ValueError, match="Studio cannot preserve"):
        _split(_csv(_HEADER, rows), _plan())
    rows = _rows(60)
    rows[0][-1] = "\0"
    with pytest.raises(ValueError, match="Studio cannot preserve"):
        _split(_csv(_HEADER, rows), _plan())
    for malformed in (b"obs_id,outcome\n1,2\n\xff", b"obs_id,outcome\n1,\"unterminated",
                      b"obs_id,obs_id,outcome\n0,1,2\n"):
        with pytest.raises(ValueError):
            _split(malformed)


def test_capacity_profile_boundary_guards_before_any_partition():
    plan = _plan(grain_columns=[], row_grain_table="input")
    over_rows = b"x,outcome\n" + b"0,1\n" * 50_001
    with pytest.raises(ValueError, match="dimensions"):
        _split(over_rows, plan)
    wide_header = b",".join([b"outcome", *(f"x{i}".encode() for i in range(50))]) + b"\n"
    over_cell_budget = wide_header + (b"1," * 50 + b"1\n") * 20_001
    with pytest.raises(ValueError, match="Expanded CSV cell count"):
        _split(over_cell_budget, plan)
    raw = _csv(["feature", "outcome"], ((i, 2 * i) for i in range(50_000)))
    good = _split(raw, plan)
    assert (good.derivation.full_rows, good.derivation.development_rows, good.derivation.holdout_rows) == (
        50_000, 40_000, 10_000)
