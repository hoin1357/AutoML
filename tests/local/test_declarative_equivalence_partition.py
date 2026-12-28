"""Exact-tuple outer split: invented field strings only, no projects, downloads or fits."""
import csv
from dataclasses import replace
from hashlib import sha256
import io

import unittest

from harness.contracts.common import canonical_json, canonical_sha256
from harness.model_lab.declarative_combined_plan import CombinedPublisherDescriptor
from harness.model_lab.declarative_equivalence_partition import (
    derive_equivalence_partitions, rank_equivalence_ids, verify_equivalence_membership,
)
from harness.model_lab.declarative_equivalence_plan import EquivalenceDescriptor, EquivalencePlan


BINDING = "a" * 64
ROLE = "b" * 64
HEADER = ("first", "second", "result", "note")
KEYS = (("a", "b,c"), ("a,b", "c"), ("a", "a\rb"), ("a", "a\nb"), ("a", "a\r\nb"),
        ("001", "x"), ("1", "x"), ("1.0", "x"), (" a", ""), ("a", ""), ("", ""),
        ('"quote"', "na"), ("NA", " "), ("é", "정"), ("e\u0301", "정"))


def _csv(rows, header=HEADER):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\r\n")
    writer.writerow(header)
    writer.writerows(rows)
    return stream.getvalue().encode()


def _rows():
    # Interleave repeated inputs with both agreeing and conflicting labels,
    # exact row copies and an unused field. Copies are observations, not errors.
    return [(a, b, str(j % 2), "synthetic private memo" if j < 4 else "changed metadata")
            for j in range(5) for a, b in KEYS]


def _params(raw, *, binding=BINDING, **updates):
    publisher = CombinedPublisherDescriptor.model_validate(dict(
        schema_version="combined-publisher-descriptor.v2", table_id="input",
        columns=[dict(name=name, data_type="text", role=role, unit=None)
                 for name, role in zip(HEADER, ("input", "input", "outcome", "metadata"))],
        documented_grain_keys=[], documented_group_keys=[], observation_description="Synthetic records.",
        documented_independence_basis={"kind": "unknown", "description": None}))
    descriptor = EquivalenceDescriptor.model_validate(dict(schema_version="equivalence-descriptor.v1",
        approved_predictor_cols=list(HEADER[:2]), comparison="exact_csv_lexical",
        scope="unseen_full_predictor_tuples_only", publisher_descriptor_sha256=publisher.descriptor_sha256,
        source_binding_sha256=binding))
    plan = EquivalencePlan.model_validate(dict(schema_version="equivalence-plan.v1",
        descriptor_sha256=descriptor.descriptor_sha256, task="binary", target_col="result",
        tuple_cols=list(HEADER[:2]), seed=73, fraction_numerator=1, fraction_denominator=5,
        conflict_policy="retain_all_rows") | updates)
    return dict(publisher_descriptor=publisher, descriptor=descriptor, plan=plan,
                expected_descriptor_sha256=descriptor.descriptor_sha256, expected_plan_sha256=plan.plan_sha256,
                role_evidence_sha256=ROLE, source_binding_sha256=binding,
                expected_source_sha256=sha256(raw).hexdigest())


def _split(rows, **choices):
    raw = _csv(rows)
    return derive_equivalence_partitions(raw, **_params(raw, **choices))


def _rank(keys, *, seed=73, binding=BINDING, domain="outer_holdout"):
    # Reference ranking does not use production grouping or ranking code.
    prefix = canonical_json(dict(schema_version="equivalence-unit-rank.v1", source_binding_sha256=binding,
                                 seed=seed, domain=domain)) + b"\0"
    units = {canonical_sha256(list(k)) for k in keys}
    return sorted(units, key=lambda unit: (sha256(prefix + bytes.fromhex(unit)).digest(), unit))


class EquivalencePartitionTests(unittest.TestCase):
    def test_outer_complete_ordered_lexemes_all_rows_ledger_and_private_repr(self):
        rows = _rows()
        result = _split(rows)
        d, s = result.derivation, result.sidecar
        expected_groups = _rank(KEYS)
        held_groups = set(expected_groups[:3])
        ids = [canonical_sha256(list(row[:2])) for row in rows]
        hold = tuple(i for i, g in enumerate(ids) if g in held_groups)
        dev = tuple(i for i, g in enumerate(ids) if g not in held_groups)
        assert (d.full_units, d.development_units, d.holdout_units) == (15, 12, 3)
        assert (d.full_rows, d.development_rows, d.holdout_rows) == (75, 60, 15)
        assert (s.development_ordinals, s.holdout_ordinals) == (dev, hold)
        assert (s.development_group_ids, s.holdout_group_ids) == (tuple(ids[i] for i in dev), tuple(ids[i] for i in hold))
        assert (result.development_csv, result.holdout_csv) == (_csv(rows[i] for i in dev), _csv(rows[i] for i in hold))
        assert set(s.development_group_ids).isdisjoint(s.holdout_group_ids)
        assert (d.development_membership_sha256, d.holdout_membership_sha256) == (canonical_sha256(dev), canonical_sha256(hold))
        assert d.full_normalized_sha256 == sha256(_csv(rows)).hexdigest()
        assert (d.development_sha256, d.holdout_sha256) == tuple(sha256(v).hexdigest() for v in (result.development_csv, result.holdout_csv))
        assert (d.schema_version, d.scope, d.conflict_policy) == ("equivalence-outer-derivation.v1",
                                                                 "unseen_full_predictor_tuples_only", "retain_all_rows")
        assert d.sidecar_sha256 == s.sidecar_sha256
        verify_equivalence_membership(d, s, expected_derivation_sha256=d.derivation_sha256)
        assert all("synthetic private memo" not in repr(x) for x in (result, d, s))
        assert not any(g in repr(s) for g in ids)
        assert result == _split(rows)


    def test_outcome_and_ignored_fields_do_not_enter_group_identity_or_rank_even_if_every_label_changes(self):
        rows = _rows()
        base = _split(rows)
        changed = _split([(a, b, "constant", f"metadata {i}") for i, (a, b, _, _) in enumerate(rows)])
        assert base.sidecar == changed.sidecar
        assert base.derivation.full_normalized_sha256 != changed.derivation.full_normalized_sha256
        assert base.derivation.derivation_sha256 != changed.derivation.derivation_sha256
        reversed_order = _split(rows[::-1])
        assert set(base.sidecar.holdout_group_ids) == set(reversed_order.sidecar.holdout_group_ids)
        assert base.sidecar.holdout_ordinals != reversed_order.sidecar.holdout_ordinals
        added_copies = _split(rows + rows[:2] * 10)
        assert set(added_copies.sidecar.holdout_group_ids) == set(base.sidecar.holdout_group_ids)
        assert added_copies.derivation.full_rows == 95  # no deduplication or multiplicity reweighting
        for opts in ({"seed": 74}, {"binding": "c" * 64}):
            other = _split(rows, **opts)
            assert set(other.sidecar.holdout_group_ids) == set(_rank(KEYS, **opts)[:3])
            assert set(other.sidecar.holdout_group_ids) != set(base.sidecar.holdout_group_ids)


    def test_exact_csv_equivalence_is_decoded_field_identity_not_quote_syntax_or_float_conversion(self):
        rows = _rows()
        raw = _csv(rows)
        represented = raw.replace(b"001,x,", b'"001","x",')
        assert represented != raw
        old = derive_equivalence_partitions(raw, **_params(raw))
        new = derive_equivalence_partitions(represented, **_params(represented))
        assert new.sidecar == old.sidecar
        assert new.development_csv == old.development_csv
        assert new.holdout_csv == old.holdout_csv
        assert new.derivation.full_normalized_sha256 != old.derivation.full_normalized_sha256


    def test_integer_fraction_and_post_assignment_minima_fail_without_fallback(self):
        rows = [(f"u{i}", "x", str(i % 2), "") for i in range(35)]
        exact = _split(rows, fraction_denominator=7)
        assert (exact.derivation.development_rows, exact.derivation.holdout_rows) == (30, 5)
        for bad in (rows[:-1], [("same", "unit", "x", "")] * 75):
            with self.assertRaisesRegex(ValueError, "minima|empty unit set"):
                _split(bad, fraction_denominator=7)
        # The exact plan selects one unit, which has a single row despite other
        # groups having sufficient rows. Never retune number of groups/seed.
        keys = [(f"u{i}", "x") for i in range(10)]
        selected = _rank(keys)[0]
        rows = [(a, b, "0", "") for a, b in keys
                for _ in range(1 if canonical_sha256([a, b]) == selected else 6)]
        with self.assertRaisesRegex(ValueError, "minima"):
            _split(rows, fraction_denominator=10)


    def test_closed_source_schema_csv_and_pins_reject_safely(self):
        raw = _csv(_rows())
        p = _params(raw)
        for key in ("expected_descriptor_sha256", "expected_source_sha256", "expected_plan_sha256", "source_binding_sha256"):
            with self.assertRaises(ValueError):
                derive_equivalence_partitions(raw, **(p | {key: "0" * 64}))
        with self.assertRaises(ValueError):
            derive_equivalence_partitions(raw, **(p | {"role_evidence_sha256": 0}))
        for malformed in (_csv(_rows(), header=("second", "first", "result", "note")), raw + b'"unterminated',
                          raw + b"too,few,cells\r\n", raw + b"too,many,columns,here,x\r\n", raw + b"\xff",
                          raw + b"a,b,ok,secret\x00raw\r\n", raw + b",,,\r\n"):
            with self.assertRaises(ValueError) as exc:
                derive_equivalence_partitions(malformed, **_params(malformed))
            assert "secret" not in str(exc.exception)


    def test_membership_verifier_rejects_substitution_unordered_incomplete_and_crossing_groups(self):
        result = _split(_rows())
        s, d = result.sidecar, result.derivation
        with self.assertRaises(ValueError):
            verify_equivalence_membership(d, s, expected_derivation_sha256="0" * 64)
        other = _split(_rows(), seed=75)
        with self.assertRaises(ValueError):
            verify_equivalence_membership(d, other.sidecar, expected_derivation_sha256=d.derivation_sha256)
        # Even fully rehashed malformed semantics cannot pass the structural check.
        for bad in (replace(s, development_ordinals=s.development_ordinals[::-1]),
                    replace(s, development_ordinals=(True, *s.development_ordinals[1:])),
                    replace(s, development_group_ids=(s.holdout_group_ids[0], *s.development_group_ids[1:])),
                    replace(s, holdout_ordinals=s.holdout_ordinals[1:])):
            rd = replace(d, sidecar_sha256=bad.sidecar_sha256,
                         development_membership_sha256=canonical_sha256(bad.development_ordinals),
                         holdout_membership_sha256=canonical_sha256(bad.holdout_ordinals))
            with self.assertRaises(ValueError):
                verify_equivalence_membership(rd, bad, expected_derivation_sha256=rd.derivation_sha256)


    def test_unit_rank_domains_and_closed_arguments(self):
        ids = [canonical_sha256(k) for k in KEYS]
        for domain in ("outer_holdout", "inner_confirmation", "search_folds"):
            got = rank_equivalence_ids(ids + ids[::-1], source_binding_sha256=BINDING, seed=73, domain=domain)
            assert list(got) == _rank(KEYS, domain=domain)
        for extra in ({"seed": True}, {"seed": -1}, {"domain": "invented"}, {"source_binding_sha256": "x"}):
            with self.assertRaises(ValueError):
                rank_equivalence_ids(ids, **(dict(source_binding_sha256=BINDING, seed=0, domain="outer_holdout") | extra))
