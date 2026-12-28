"""Wholly invented input for inactive outer -> nested membership; not a dataset result."""
import csv
from dataclasses import FrozenInstanceError, replace
from hashlib import sha256
import io

import unittest

from harness.contracts.common import canonical_json
from harness.model_lab.declarative_combined_plan import CombinedPublisherDescriptor
from harness.model_lab.declarative_equivalence_nested import (
    EquivalenceInnerPlan, build_nested_equivalence_partitions, validate_equivalence_search_view,
)
from harness.model_lab.declarative_equivalence_partition import derive_equivalence_partitions
from harness.model_lab.declarative_equivalence_plan import EquivalenceDescriptor, EquivalencePlan

_SOURCE_BINDING = "4" * 64
_HEADER = ["material", "shade", "result", "note"]


def _rows(groups=64, copies=3):
    data = [[f"cloth-{g//4:02}", ("원", 'comma,quote"', "line\r\nbreak", "one ")[g % 4],
             str((g+j) % 2), f"batch-{j}"] for j in range(copies) for g in range(groups)]
    return data + [data[0][:]]  # exact duplicate in addition to conflicting labels


def _csv(rows):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\r\n")
    writer.writerow(_HEADER)
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _read(raw):
    return list(csv.reader(io.StringIO(raw.decode("utf-8"), newline=""), strict=True))


def _derive(rows):
    publisher = CombinedPublisherDescriptor.model_validate({
        "schema_version": "combined-publisher-descriptor.v2", "table_id": "input",
        "columns": [{"name": col, "role": role, "data_type": "categorical", "unit": None}
                    for col, role in zip(_HEADER, ("input", "input", "outcome", "metadata"))],
        "documented_grain_keys": [], "documented_group_keys": [],
        "observation_description": "Invented textile measurements.",
        "documented_independence_basis": {"kind": "unknown", "description": None},
    })
    descriptor = EquivalenceDescriptor(schema_version="equivalence-descriptor.v1",
                                       publisher_descriptor_sha256=publisher.descriptor_sha256,
                                       source_binding_sha256=_SOURCE_BINDING, approved_predictor_cols=_HEADER[:2],
                                       comparison="exact_csv_lexical", scope="unseen_full_predictor_tuples_only")
    plan = EquivalencePlan(schema_version="equivalence-plan.v1", descriptor_sha256=descriptor.descriptor_sha256,
                           task="binary", target_col="result", tuple_cols=_HEADER[:2],
                           fraction_numerator=1, fraction_denominator=4, seed=31, conflict_policy="retain_all_rows")
    source = _csv(rows)
    outer = derive_equivalence_partitions(source, plan, publisher_descriptor=publisher, descriptor=descriptor,
                                          expected_source_sha256=sha256(source).hexdigest(),
                                          expected_plan_sha256=plan.plan_sha256,
                                          expected_descriptor_sha256=descriptor.descriptor_sha256,
                                          source_binding_sha256=_SOURCE_BINDING, role_evidence_sha256="a"*64)
    return outer, EquivalenceInnerPlan("equivalence-inner-plan.v1", plan.plan_sha256, 1, 4, 37, 3, 57)


def _nested(outer, plan, **kwargs):
    options = dict(outer_derivation=outer.derivation, outer_sidecar=outer.sidecar,
                   expected_outer_derivation_sha256=outer.derivation.derivation_sha256,
                   expected_inner_plan_sha256=plan.plan_sha256, inner_role_evidence_sha256="c"*64)
    options.update(kwargs)
    return build_nested_equivalence_partitions(outer.development_csv, plan, **options)


def _rank(keys, seed, domain):
    """Independent specification over physical tuples, not sidecar group_ids."""
    prefix = canonical_json(dict(schema_version="equivalence-unit-rank.v1", domain=domain,
                                 source_binding_sha256=_SOURCE_BINDING, seed=seed)) + b"\0"
    def rank(key):
        opaque = sha256(canonical_json(list(key))).digest()
        return sha256(prefix + opaque).digest(), opaque
    return sorted(set(keys), key=rank)


def _keys(rows):
    return {tuple(row[:2]) for row in rows}


class EquivalenceNestedTests(unittest.TestCase):
    def test_all_boundaries_against_independent_group_oracle_and_exact_search_bytes(self):
        rows = _rows()
        outer, plan = _derive(rows)
        nested = _nested(outer, plan)
        view = validate_equivalence_search_view(nested.search_view,
                                                expected_projection_sha256=nested.receipt.search_projection_sha256)
        keys = _keys(rows)
        final = set(_rank(keys, 31, "outer_holdout")[:len(keys)//4])
        dev = keys - final
        confirm = set(_rank(dev, 37, "inner_confirmation")[:len(dev)//4])
        search = _rank(dev-confirm, 57, "search_folds")
        search_rows = [row for row in rows if tuple(row[:2]) in search]
        confirmation_rows = [row for row in rows if tuple(row[:2]) in confirm]
        assert view.search_csv == _csv(search_rows)
        assert nested.confirmation_csv == _csv(confirmation_rows)
        assert outer.holdout_csv == _csv([row for row in rows if tuple(row[:2]) in final])
        source_dev = [row for row in rows if tuple(row[:2]) in dev]
        assert [source_dev[i] for i in nested.search_indices] == search_rows
        assert [source_dev[i] for i in nested.confirmation_indices] == confirmation_rows
        assert len(rows) == nested.receipt.search_rows + nested.receipt.confirmation_rows + outer.derivation.holdout_rows
        union = []
        for k, fold in enumerate(view.folds):
            tr = _keys([search_rows[i] for i in fold.train_indices])
            va = _keys([search_rows[i] for i in fold.validation_indices])
            assert va == set(search[k::3])
            assert tr == set(search)-va
            assert not tr & va and not (tr | va) & (final | confirm) and not final & confirm
            union.extend(fold.validation_indices)
        assert sorted(union) == list(range(len(search_rows)))
        assert not hasattr(view, "confirmation_csv") and not hasattr(view, "sidecar")
        assert not hasattr(view, "holdout_csv") and not hasattr(view, "development_group_ids")
        assert _read(view.search_csv)[0] == _HEADER                # no synthetic ID/column


    def test_label_and_unrelated_metadata_mutation_changes_content_pins_not_membership(self):
        rows = _rows()
        one, plan = _derive(rows)
        two, same = _derive([[a,b,str(1-int(label)),note+" changed"] for a,b,label,note in rows])
        x, y = _nested(one, plan), _nested(two, same)
        assert plan == same and one.sidecar == two.sidecar
        assert x.search_indices == y.search_indices and x.confirmation_indices == y.confirmation_indices
        assert x.search_view.folds == y.search_view.folds
        assert one.derivation.derivation_sha256 != two.derivation.derivation_sha256
        assert x.receipt.search_sha256 != y.receipt.search_sha256
        assert x.receipt.confirmation_sha256 != y.receipt.confirmation_sha256
        assert x.receipt.receipt_sha256 != y.receipt.receipt_sha256


    def test_different_outer_body_or_role_cannot_replay_identical_search_projection(self):
        rows = _rows()
        original, plan = _derive(rows)
        changed = [r[:] for r in rows]
        changed[original.sidecar.holdout_ordinals[0]][2] += "-changed"
        other, same = _derive(changed)
        nested = _nested(original, plan)
        for replacement in (_nested(other, same), _nested(original, plan, inner_role_evidence_sha256="d"*64)):
            assert nested.search_view.search_csv == replacement.search_view.search_csv
            assert nested.search_view.folds == replacement.search_view.folds
            with self.assertRaisesRegex(ValueError, "identity"):
                validate_equivalence_search_view(replacement.search_view,
                                                 expected_projection_sha256=nested.receipt.search_projection_sha256)

    def test_reordering_changes_coordinates_not_which_group_is_held_or_validated(self):
        rows = _rows()
        def group_sets(data):
            outer, plan = _derive(data)
            nested = _nested(outer, plan)
            search_rows = _read(nested.search_view.search_csv)[1:]
            return (_keys(_read(outer.holdout_csv)[1:]), _keys(_read(nested.confirmation_csv)[1:]),
                    tuple(_keys([search_rows[i] for i in f.validation_indices]) for f in nested.search_view.folds))
        assert group_sets(rows) == group_sets(list(reversed(rows)))


    def test_exact_plan_body_receipt_sidecar_and_role_pin_checks(self):
        outer, plan = _derive(_rows())
        with self.assertRaises(FrozenInstanceError):
            plan.n_splits = 4
        for args in [dict(expected_outer_derivation_sha256="1"*64), dict(expected_inner_plan_sha256="1"*64),
                     dict(outer_derivation=replace(outer.derivation, plan_sha256="1"*64)),
                     dict(inner_role_evidence_sha256="absent"),
                     dict(outer_sidecar=replace(outer.sidecar, development_group_ids=outer.sidecar.development_group_ids[::-1]))]:
            with self.assertRaises(ValueError):
                _nested(outer, plan, **args)
        with self.assertRaises(ValueError):
            _nested(outer, replace(plan, outer_plan_sha256="1"*64))
        with self.assertRaises(ValueError):
            _nested(outer, replace(plan, search_seed=58), expected_inner_plan_sha256=plan.plan_sha256)
        for wrong_body in (outer.holdout_csv, _csv(_rows()), outer.development_csv + b"\n"):
            with self.assertRaises(ValueError):
                _nested(replace(outer, development_csv=wrong_body), plan)


    def test_fixed_split_infeasible_not_retried_or_adjusted(self):
        outer, plan = _derive(_rows(groups=8, copies=12))
        # DEV = six groups. Explicit 1/2 confirmation leaves three for five folds,
        # regardless of large row count. No backoff to a smaller count or seed.
        with self.assertRaisesRegex(ValueError, "Insufficient distinct groups"):
            _nested(outer, replace(plan, confirmation_denominator=2, n_splits=5))
        outer, plan = _derive(_rows(groups=32, copies=2))
        with self.assertRaisesRegex(ValueError, "Confirmation.*minima"):
            _nested(outer, replace(plan, confirmation_denominator=24))
        outer, plan = _derive(_rows(groups=40, copies=1))
        with self.assertRaisesRegex(ValueError, "Search fold.*minima"):
            _nested(outer, plan)


    def test_view_mutation_rejected_including_row_order_and_fold_swaps(self):
        outer, plan = _derive(_rows())
        nested = _nested(outer, plan)
        view, pin = nested.search_view, nested.receipt.search_projection_sha256
        for update in [dict(search_csv=outer.holdout_csv),
                       dict(search_csv=_csv(list(reversed(_read(view.search_csv)[1:])))),
                       dict(folds=tuple(reversed(view.folds))), dict(schema_version="v0"),
                       dict(scope="unseen_people"), dict(outer_plan_sha256="0"*64), dict(inner_plan_sha256="1"*64)]:
            with self.assertRaises(ValueError):
                validate_equivalence_search_view(replace(view, **update), expected_projection_sha256=pin)
        broken = replace(view, folds=(replace(view.folds[0], validation_indices=view.folds[1].validation_indices), *view.folds[1:]))
        with self.assertRaisesRegex(ValueError, "partition"):
            validate_equivalence_search_view(broken, expected_projection_sha256=broken.projection_sha256)


    def test_strict_inner_contract_rejects_no_implicit_fallback(self):
        plan = EquivalenceInnerPlan("equivalence-inner-plan.v1", "b"*64, 1, 4, 37, 3, 57)
        for field, value in [
            ("schema_version", "equivalence-inner-plan.v0"), ("confirmation_numerator", True),
            ("confirmation_denominator", 0), ("confirmation_numerator", 4), ("n_splits", 1), ("n_splits", 6),
            ("confirmation_seed", -1), ("search_seed", 2**32), ("outer_plan_sha256", "no pin"),
        ]:
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                replace(plan, **{field: value})
