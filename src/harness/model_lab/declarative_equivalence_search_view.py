"""Inert synthetic-fixture role views for the exact lexical equivalence route.

The documentary view has no body argument. The post-split view takes only a
pinned Search projection, never a full source, development artifact, evaluator
container, or filesystem path. These dictionaries are NOT accepted legacy
profile artifacts, grants, or transport messages. No role is actually called.
The fixture host must authenticate pins independently of the supplied objects.
"""
import csv
import io

from .declarative_combined_plan import _checked_descriptor
from .declarative_equivalence_nested import EquivalenceSearchView, validate_equivalence_search_view
from .declarative_equivalence_plan import validate_equivalence_descriptor, validate_equivalence_plan


def _column_fact(col):
    # Closed documentary projection. Do not forward arbitrary publisher text,
    # body samples, physical IDs, source locators or host commitments.
    return {"name": col.name, "documented_type": col.data_type}


def build_equivalence_documentary_view(*, publisher_descriptor, descriptor,
                                       source_binding_sha256, expected_descriptor_sha256):
    """Pre-body metadata for the fixture role, even before a plan exists.

    Announcing a documented outcome *name* does not publish its values or
    distribution. Candidate inputs are exactly the externally approved list;
    unknowns and structural columns do not become predictors by inspection.
    """
    pub = _checked_descriptor(publisher_descriptor)
    approved = validate_equivalence_descriptor(
        publisher_descriptor=pub, descriptor=descriptor, source_binding_sha256=source_binding_sha256,
        expected_descriptor_sha256=expected_descriptor_sha256,
    )
    by_name = {col.name: col for col in pub.columns}
    return {
        "schema_version": "synthetic-equivalence-documentary-view.v1",
        "fixture_only": True, "table_id": pub.table_id,
        "split_claim": approved.scope, "comparison": approved.comparison,
        "approved_inputs": [_column_fact(by_name[name]) for name in approved.approved_predictor_cols],
        "documented_outcomes": [_column_fact(col) for col in pub.columns if col.role == "outcome"],
    }


def build_equivalence_search_profile(*, publisher_descriptor, descriptor, plan, search_view,
                                     source_binding_sha256, expected_descriptor_sha256, expected_plan_sha256,
                                     expected_inner_plan_sha256, expected_projection_sha256):
    """Build only aggregate, exact-lexical Search facts for admitted inputs.

    No automatic target/feature/threshold/missingness choice. Empty means an
    exactly empty decoded CSV string, not a missing-data policy. Whitespace
    and tokens such as 'NA' are literal nonempty strings. Distinctness uses
    exact decoded strings; no normalization, numeric conversion or imputation.
    """
    pub = _checked_descriptor(publisher_descriptor)
    checked_plan = validate_equivalence_plan(
        publisher_descriptor=pub, descriptor=descriptor, plan=plan, source_binding_sha256=source_binding_sha256,
        expected_descriptor_sha256=expected_descriptor_sha256, expected_plan_sha256=expected_plan_sha256,
    )
    view = search_view
    if (type(view) is not EquivalenceSearchView or view.scope != "unseen_full_predictor_tuples_only" or view.source_binding_sha256 != source_binding_sha256
            or view.descriptor_sha256 != expected_descriptor_sha256 or view.outer_plan_sha256 != expected_plan_sha256
            or type(expected_inner_plan_sha256) is not str or view.inner_plan_sha256 != expected_inner_plan_sha256):
        raise ValueError("equivalence_search_scope_mismatch")
    validate_equivalence_search_view(view, expected_projection_sha256=expected_projection_sha256)
    raw = view.search_csv
    rows = 0
    with io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader)
        if header != [col.name for col in pub.columns]:
            raise ValueError("equivalence_search_header_mismatch")
        fields = checked_plan.tuple_cols
        positions = [header.index(name) for name in fields]
        empty = [0 for _ in fields]
        distinct = [set() for _ in fields]
        for row in reader:
            rows += 1
            for j, pos in enumerate(positions):
                value = row[pos]
                if value == "":
                    empty[j] += 1
                else:
                    distinct[j].add(value)
    return {
        "schema_version": "synthetic-equivalence-search-profile.v1",
        "fixture_only": True, "population": "search_only", "split_claim": view.scope,
        "task": checked_plan.task, "target_col": checked_plan.target_col, "row_count": rows,
        "approved_inputs": [
            {**_column_fact(pub.columns[pos]), "empty_string_rows": nempty, "distinct_nonempty_strings": len(values)}
            for pos, nempty, values in zip(positions, empty, distinct, strict=True)
        ],
    }
