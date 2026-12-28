"""Inert frozen numeric pair bound to the original relational source and join.

This codec fits directly into its own schema. It does not accept, rewrite or
unwrap a previously fitted model from another source protocol.
"""
from . import declarative_equivalence_actual_frozen as kernel
from .declarative_equivalence_actual_frozen import MAX_ARTIFACT_BYTES, check_policy, require_numeric, engine_sha256

PINS = kernel.PINS + (
    "bundle_descriptor_sha256", "join_plan_sha256", "prebody_sha256",
    "join_role_evidence_sha256", "archive_sha256", "member_identities_sha256",
    "join_receipt_sha256", "prediction_contract_sha256",
)
_FMT = ("bundle-assessment-frozen-pair.v1","bundle-assessment-model.v1","bundle-assessment-comparator.v1",PINS)

def fit_actual_frozen(*,search_view,pins,profile,header,measure_choice,policy):
    return kernel._fit_pair(_FMT,search_view,pins,profile,header,measure_choice,policy)

def read_actual_frozen_manifest(artifact,expected_sha256):
    return kernel._manifest(_FMT,artifact,expected_sha256)

def predict_actual_frozen(artifact,expected_sha256,feature_csv):
    return kernel._predict_pair(_FMT,artifact,expected_sha256,feature_csv)

def score_actual_frozen(artifact,expected_sha256,held_csv):
    return kernel._score_pair(_FMT,artifact,expected_sha256,held_csv)
