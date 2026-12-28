"""Native original-bundle study bound to the live eight-turn app relay.

This controller uses the common numeric Search/research protocol with a
relational codec and original joined source provenance. No automatic feature
choice: a lookup output is used only when explicitly selected by the role.
"""
from dataclasses import dataclass
from .equivalence_actual_controller import _NativeNumericStudy, ActualEquivalenceResult, _need
from .model_lab import declarative_bundle_actual_frozen as frozen
from .model_lab.declarative_bundle_plan import validate_bundle_feature_selection


@dataclass(frozen=True,slots=True,repr=False)
class ActualBundleResult(ActualEquivalenceResult):
    """Native outcome; an aggregate and optional frozen artifact, not a score permit."""


class ActualBundleController(_NativeNumericStudy):
    _result_type=ActualBundleResult
    _namespace="bundle"
    _codec=frozen
    _bundle=True

    def __init__(self,*,relay,evaluator,binding,release,on_stage=None):
        from .broker.dot_bundle_native_transport import DotBundleNativeTransport, BundleNativeBinding
        from .model_lab.app_bundle_actual_process import ActualBundleEvaluator, ActualBundleSearchRelease
        _need(type(self) is ActualBundleController and not hasattr(self,"_owner")
              and type(relay) is DotBundleNativeTransport and type(evaluator) is ActualBundleEvaluator
              and type(binding) is BundleNativeBinding and type(release) is ActualBundleSearchRelease
              and (on_stage is None or callable(on_stage)) and evaluator.authority is relay
              and evaluator.binding is binding and relay.require_verified_binding(binding.binding_sha256) is binding)
        self._init_state(relay,evaluator,binding,release,on_stage)

    def _deferral(self):
        from .broker.dot_bundle_native_transport import BundleNativeDeferred
        return BundleNativeDeferred

    def _validate_features(self, b, spec, view):
        super()._validate_features(b,spec,view)
        validate_bundle_feature_selection(b.bundle_descriptor,b.join_plan,list(spec.features),
                                          expected_prebody_sha256=b.prebody_sha256)

    def _source(self):
        from .model_lab.app_bundle_actual_process import _bundle_pins
        return super()._source() | _bundle_pins(self._binding,self._release.source_receipt)

    def _terminal(self,stage,action="hold",**facts):
        if action=="report" and stage in ("freeze","prefinal"):
            from .bundle_actual_audit import commit_bundle_development_report
            from ._artifact_io import json_bytes
            saved=commit_bundle_development_report(self,stage)
            # Same public Search facts, stripped of even already-spent
            # Confirmation facts. No artifact, candidate promotion or score.
            return self._result_type(json_bytes(dict(status="reported",stage=stage,action="report_dev_results",
                **{k:saved[k] for k in ("metric_id","rule_id","estimator_id","training_objective","search")})))
        return super()._terminal(stage,action,**facts)
