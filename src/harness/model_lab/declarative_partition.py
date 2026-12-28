"""Trusted static partition materialization for a future frozen-model assessment.

The host passes the already admitted development CSV and registered recipe,
not a path or an LLM-supplied locator. This module uses the stock Search mask
before type inference and materializes two independent byte snapshots. Only
Search bytes may enter a final fit. The companion Confirmation bytes belong
to the app judge; no official Holdout bytes are accepted here. The returned
receipt is content identity, not permission, qualification or a score.
"""
from dataclasses import dataclass
import csv
import hashlib
import io
import re

import numpy as np

from harness import _llm_json
from harness.contracts.common import canonical_sha256
from ._referee_data import parse_recipe, prepare_frame, resolve_classes
from .declarative_dev import _SUPPORTED_METRICS
from .declarative_limits import MAX_DATA_BYTES, validate_csv_bounds


def _sha(data):
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class StaticDevPartitions:
    # Trusted host only, deliberately never included in LLM evidence packets.
    training_csv: bytes
    confirmation_csv: bytes
    receipt: dict


def materialize_static_dev_partitions(development_csv: bytes, recipe_json: bytes, *,
                                      expected_development_sha256: str, expected_recipe_sha256: str,
                                      feature_transform_version: str | None = None) -> StaticDevPartitions:
    """Make disjoint exact snapshots from one registered static development file."""
    if feature_transform_version is not None and feature_transform_version != "static-feature-transform.v1":
        raise ValueError("Unsupported static feature transform profile.")
    if (type(development_csv) is not bytes or not 0 < len(development_csv) <= MAX_DATA_BYTES
            or type(recipe_json) is not bytes or not 0 < len(recipe_json) <= 256 * 1024
            or any(not isinstance(x, str) or not re.fullmatch(r"[a-f0-9]{64}", x)
                   for x in (expected_development_sha256, expected_recipe_sha256))):
        raise ValueError("Expected bounded immutable registered inputs.")
    document = _llm_json.loads(recipe_json)
    recipe = parse_recipe(document)
    if (_sha(development_csv) != expected_development_sha256
            or canonical_sha256(document) != expected_recipe_sha256
            or expected_development_sha256 in recipe.holdout_digests):
        raise ValueError("Development and recipe identity must be verified, never a Holdout input.")
    if (recipe.task not in _SUPPORTED_METRICS or recipe.chronological
            or recipe.split_mode not in {"kfold", "stratified_kfold", "group_kfold"}
            or recipe.confirmation_fraction is None
            or recipe.final_fit_scope not in {"search_only", "development_excluding_confirmation"}
            or recipe.history_policy is not None or recipe.feature_available_on or recipe.slice_specs):
        raise ValueError("A registered static Search/Confirmation split is required for this tool.")
    try:
        row_count = validate_csv_bounds(development_csv, skip_blank_rows=True)
        search = prepare_frame(development_csv, recipe, search_only=True, preserve_source_rows=True)
        # Stock parser preserves source logical-row identifiers before type
        # inference. Never recompute split on a normalized full dataframe.
        ids = list(map(int, search.index))
        if (not ids or any(type(x) not in (int, np.int64, np.int32) for x in search.index)
                or ids != sorted(set(ids)) or ids[0] < 0 or ids[-1] >= row_count or len(ids) >= row_count):
            raise ValueError("Search membership is invalid or Confirmation is empty.")
        selected = set(ids)
        confirmation_ids = [i for i in range(row_count) if i not in selected]

        # Materialize the exact already-validated logical records without
        # retaining a Python list of every decoded cell of the source.
        with (io.TextIOWrapper(io.BytesIO(development_csv), encoding="utf-8-sig", newline="") as source,
              io.StringIO(newline="") as training_stream,
              io.StringIO(newline="") as confirmation_stream):
            reader = csv.reader(source, strict=True)
            # The transform profile preserves quoted CR and LF as literal
            # category lexemes. Legacy numeric snapshot bytes remain unchanged.
            terminator = "\r\n" if feature_transform_version is not None else "\n"
            writers = [csv.writer(stream, lineterminator=terminator) for stream in (training_stream, confirmation_stream)]
            header = next(reader)
            for writer in writers:
                writer.writerow(header)
            for index, row in enumerate(row for row in reader if row):
                writers[0 if index in selected else 1].writerow(row)
            training = training_stream.getvalue().encode("utf-8")
            confirmation = confirmation_stream.getvalue().encode("utf-8")
        if not search.reset_index(drop=True).equals(prepare_frame(training, recipe).reset_index(drop=True)):
            raise ValueError("Materialized Search bytes differ from registered Search population.")
        resolved = resolve_classes(recipe, search)
        if recipe.task in {"binary", "multiclass"} and set(resolved.classes) != set(search[recipe.target_col]):
            raise ValueError("Registered classes are not all present in the Search population.")
        digests = (_sha(training), _sha(confirmation))
        if (len(set(digests)) != 2 or expected_development_sha256 in digests
                or set(digests) & set(recipe.holdout_digests)):
            raise ValueError("Partition identities are not distinct from the sealed input.")
        receipt = {"schema_version": "trusted-static-partitions.v1", "source_sha256": expected_development_sha256,
                   "recipe_sha256": expected_recipe_sha256, "training_sha256": digests[0],
                   "confirmation_sha256": digests[1], "training_rows": len(ids),
                   "confirmation_rows": len(confirmation_ids),
                   "search_membership_sha256": canonical_sha256(ids),
                   "confirmation_membership_sha256": canonical_sha256(confirmation_ids),
                   "class_order_sha256": canonical_sha256(list(resolved.classes)),
                   "official_holdout_read": False, "scored": False}
        return StaticDevPartitions(training, confirmation, receipt)
    except (ValueError, TypeError, UnicodeError, csv.Error, IndexError, KeyError, OverflowError) as error:
        # This is a host error, not row data or a research instruction.
        raise ValueError("Could not materialize the registered static DEV partitions.") from None
