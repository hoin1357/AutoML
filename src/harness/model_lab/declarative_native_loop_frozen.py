"""Independent v2 frozen artifact formats; fit directly, never translate v1 pairs."""
from . import declarative_equivalence_actual_frozen as kernel
from .declarative_bundle_actual_frozen import PINS as BUNDLE_PINS
from .declarative_equivalence_actual_frozen import MAX_ARTIFACT_BYTES, check_policy, require_numeric, engine_sha256


def _fmt(bundle):
    if type(bundle) is not bool:
        raise ValueError("native_loop_artifact_family")
    prefix="bundle-loop" if bundle else "equivalence-loop"
    pins=(BUNDLE_PINS if bundle else kernel.PINS)+("trial_chain_sha256",)
    return tuple(prefix+s for s in ("-frozen-pair.v2","-model.v2","-comparator.v2"))+(pins,)


def fit_actual_frozen(*,search_view,pins,profile,header,measure_choice,policy,bundle=False):
    return kernel._fit_pair(_fmt(bundle),search_view,pins,profile,header,measure_choice,policy)


def read_actual_frozen_manifest(artifact,expected_sha256,*,bundle=False):
    return kernel._manifest(_fmt(bundle),artifact,expected_sha256)


def predict_actual_frozen(artifact,expected_sha256,feature_csv,*,bundle=False):
    return kernel._predict_pair(_fmt(bundle),artifact,expected_sha256,feature_csv)


def score_actual_frozen(artifact,expected_sha256,held_csv,*,bundle=False):
    return kernel._score_pair(_fmt(bundle),artifact,expected_sha256,held_csv)
