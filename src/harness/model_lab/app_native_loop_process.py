"""Original-owner evaluator for distinct v2 research transports and grants.

The two planning families retain their original intake receipts and cross-version
collision ledgers. Only this process holds evaluation populations; its live v2
controller can request one Confirmation and explicitly one Final for the same pair.
"""
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from functools import partial
import os
from pathlib import Path

from harness import _llm_json
from harness._artifact_io import json_bytes
from harness.evaluator_reservation import LedgerState
from harness.source_intake_reservation import ApprovedSource
from . import app_equivalence_actual_process as flat
from . import app_bundle_actual_process as relational
from . import declarative_native_loop_frozen as codec
from . import declarative_native_loop_registry as grants
from .app_evaluator_process import _write_once, _harden_child, _open_registry
from .declarative_judge import _read_body
from .declarative_limits import MAX_DATA_BYTES
from .declarative_source_intake import NormalizationPlan, normalization_plan_document, normalization_plan_from_document
from .declarative_equivalence_custody import EquivalenceIntakeBinding, equivalence_source_receipt_json, equivalence_source_receipt_from_json
from .declarative_bundle_actual_custody import BundleIntakeBinding, bundle_source_receipt_json, bundle_source_receipt_from_json

def _need(ok):
    if not ok: raise ValueError("native_loop_evaluator_scope")


@dataclass(frozen=True,slots=True,repr=False)
class EquivalenceLoopSearchRelease(flat.ActualEquivalenceSearchRelease): pass


@dataclass(frozen=True,slots=True,repr=False)
class BundleLoopSearchRelease(relational.ActualBundleSearchRelease): pass


@dataclass(frozen=True,slots=True,repr=False)
class EquivalenceLoopMeasurement(flat.ActualEquivalenceMeasurement):
    schema_version: str = "native-equivalence-loop-measurement.v2"
    def __post_init__(self):
        self._validate("native-equivalence-loop-measurement.v2")


@dataclass(frozen=True,slots=True,repr=False)
class BundleLoopMeasurement(flat.ActualEquivalenceMeasurement):
    schema_version: str = "native-bundle-loop-measurement.v2"
    def __post_init__(self):
        self._validate("native-bundle-loop-measurement.v2")


def _parse(raw,*,bundle):
    m = (BundleLoopMeasurement if bundle else EquivalenceLoopMeasurement)(**_llm_json.loads(raw))
    _need(json_bytes(asdict(m))==raw)
    return m


def _claim(reg,ref,b,r,mode):
    _need(type(ref) is dict and set(ref)=={"handle","claim_id","authority_sha256"})
    a=grants.verify_native_loop_claim(reg,**ref)
    _need(a.receipt==r and a.planning_binding_sha256==b.binding_sha256 and a.fixture_only is (mode==flat._TEST))
    return a


def _check_manifest(blob,g,r,b,*,bundle):
    m=codec.read_actual_frozen_manifest(blob,g["artifact_sha256"],bundle=bundle)
    if bundle:
        from .declarative_bundle_plan import validate_bundle_feature_selection
        _need(all(m[k]==v for k,v in relational._bundle_pins(b,r).items()))
        validate_bundle_feature_selection(b.bundle_descriptor,b.join_plan,m["feature_cols"],expected_prebody_sha256=b.prebody_sha256)
    return flat._check_numeric_manifest(m,g,r,b)


def _frozen(phase,r,m,g,a,*,bundle):
    version=("bundle" if bundle else "equivalence")+"-loop-phase-binding.v2"
    f=flat._frozen(phase,r,m,g,a,version=version)
    return replace(f,holdout_alias_digests=tuple(sorted(r.content_digests-{f.holdout_sha256}))) if bundle else f


def _loader(bundle):
    from harness.broker.dot_native_loop_transport import load_bundle_loop_binding, load_equivalence_loop_binding
    return load_bundle_loop_binding if bundle else load_equivalence_loop_binding


def _child(pipe,*,bundle):
    from .declarative_equivalence_registry import equivalence_search_release_guard
    from .declarative_bundle_actual_registry import bundle_search_release_guard
    from .bundle_intake_diagnostics import intake_step, intake_rejection_frame
    try:
        _harden_child()
        with open(os.devnull,"wb",buffering=0) as sink:
            for fd in (1,2): os.dup2(sink.fileno(),fd)
        pipe.send_bytes(b"native-ready")
        d=_llm_json.loads(pipe.recv_bytes(flat._CONFIG_LIMIT))
        _need(d["schema"]==("bundle" if bundle else "equivalence")+"-loop-evaluator.v2")
        deadline,mode,root=d["deadline"],d["mode"],Path(d["state_dir"])
        flat._private(root); flat._live(deadline)
        reg,intake,conf,final=_open_registry(d["registry"])
        s=ApprovedSource(**(d["source"]|{"aliases":tuple(d["source"]["aliases"])}))
        flat._source_mode(s,d["approved_host"],mode)
        b=_loader(bundle)(d["binding"].encode(),expected_binding_sha256=d["binding_sha256"],source=s)
        _write_once(root/"planning.json",b.to_bytes())
        if bundle:
            ignored=tuple(d["ignored_members"])
            low=BundleIntakeBinding.from_planning(s,b,member_aliases={k:tuple(v) for k,v in d["member_aliases"].items()},
                                                 ignored_members=ignored)
            r,v,held,snapshot=relational._acquire(pipe,deadline,mode,s,b,low,ignored,reg,intake,root,extract_refs=True)
            guard,encode=bundle_search_release_guard,bundle_source_receipt_json
        else:
            norm=normalization_plan_from_document(d["normalization"])
            flat._authorized(s,d["approved_host"],norm,mode,b)
            r,v,held=flat._acquire(pipe,deadline,mode,s,norm,b,reg,intake,root)
            guard,encode,snapshot=equivalence_search_release_guard,equivalence_source_receipt_json,None
        with intake_step("bundle_search_release") if bundle else nullcontext():
            pipe.send_bytes(encode(r))
            _need(flat._recv(pipe,32,deadline)==b"search")
            with guard(reg,r):
                pipe.send_bytes(json_bytes([asdict(f) for f in v.folds]))
                pipe.send_bytes(v.search_csv)
        del v
        ref=_llm_json.loads(flat._recv(pipe,2048,deadline))
        a=_claim(reg,ref,b,r,mode)
        _write_once(root/"admission_claim.json",json_bytes(ref))
        pipe.send_bytes(b"claim-bound")
        def cache(m):
            if m.phase=="final" and snapshot is not None:
                from .bundle_reference_snapshot import store_reference_snapshot
                try: store_reference_snapshot(root,snapshot,source_receipt=r)
                except (ValueError,OSError,TypeError): pass
        prev=artifact=None
        for phase,ledger,data in zip(("confirmation","final"),(conf,final),held,strict=True):
            prev,artifact=flat._run_numeric_phase(pipe,deadline,mode,phase,data,artifact,r,b,a,ledger,root,prev,
                partial(_check_manifest,bundle=bundle),partial(_frozen,bundle=bundle),
                partial(codec.score_actual_frozen,bundle=bundle),BundleLoopMeasurement if bundle else EquivalenceLoopMeasurement,
                partial(_parse,bundle=bundle),on_committed=cache if bundle and phase=="final" else None)
    except BaseException as exc:
        try: pipe.send_bytes(intake_rejection_frame(exc) if bundle else b"native-rejected")
        except (OSError,EOFError): pass
    finally: pipe.close()


class _LoopEvaluator(flat._NativeNumericEvaluator):
    _claim_type=staticmethod(lambda: grants.NativeLoopClaimedHost)
    _claim_for=staticmethod(_claim)

    def _setup(self,reg,state_dir,authority,host,enable_actual,test_transport):
        from harness.broker import dot_native_loop_transport as transport
        _need(type(authority) is (transport.DotBundleLoopTransport if self._bundle else transport.DotEquivalenceLoopTransport)
              and type(enable_actual) is bool and ((enable_actual and test_transport is None) or
              (not enable_actual and type(test_transport) is bytes and 0<len(test_transport)<=MAX_DATA_BYTES)))
        self._init_state(reg,state_dir,authority,host,enable_actual,test_transport)

    def _permit_type(self):
        from harness.native_loop_controller import ActualBundleLoopController,ActualEquivalenceLoopController
        return ActualBundleLoopController if self._bundle else ActualEquivalenceLoopController

    def _config_doc(self,b):
        doc=dict(schema=("bundle" if self._bundle else "equivalence")+"-loop-evaluator.v2",registry=self._config,
                 source=asdict(self._source),state_dir=str(self.state_dir),mode=self._mode,deadline=self._deadline,
                 approved_host=self._host,binding=b.to_bytes().decode(),binding_sha256=self._binding_pin)
        if self._bundle:
            self._low=BundleIntakeBinding.from_planning(self._source,b,member_aliases=self._roster,ignored_members=self._ignored)
            doc.update(member_aliases=self._roster,ignored_members=self._ignored)
        else:
            flat._authorized(self._source,self._host,self._norm,self._mode,b)
            doc.update(normalization=normalization_plan_document(self._norm))
        return json_bytes(doc)


class ActualEquivalenceLoopEvaluator(_LoopEvaluator):
    _bundle=False
    _planning_calls=2
    _release_type=EquivalenceLoopSearchRelease
    _commit_for=staticmethod(flat._commit)
    _child_entry=staticmethod(partial(_child,bundle=False))
    _measure_type=EquivalenceLoopMeasurement
    _parse_measurement=staticmethod(partial(_parse,bundle=False))
    _intake_readback=flat.ActualEquivalenceEvaluator._intake_readback

    def __init__(self,*,registry,state_dir,authority,approved_publisher_host,normalization,enable_actual=False,test_transport=None):
        _need(type(self) is ActualEquivalenceLoopEvaluator and not hasattr(self,"_owner") and type(normalization) is NormalizationPlan
              and normalization.digest==authority.source.normalization_sha256)
        self._norm=normalization
        self._setup(registry,state_dir,authority,approved_publisher_host,enable_actual,test_transport)


class ActualBundleLoopEvaluator(_LoopEvaluator):
    _bundle=True
    _bundle_intake_diagnostics=True
    _planning_calls=3
    _release_type=BundleLoopSearchRelease
    _commit_for=staticmethod(relational._commit_for)
    _child_entry=staticmethod(partial(_child,bundle=True))
    _measure_type=BundleLoopMeasurement
    _parse_measurement=staticmethod(partial(_parse,bundle=True))
    _intake_readback=relational.ActualBundleEvaluator._intake_readback

    def __init__(self,*,registry,state_dir,authority,approved_publisher_host,member_aliases,ignored_members=(),enable_actual=False,test_transport=None):
        _need(type(self) is ActualBundleLoopEvaluator and not hasattr(self,"_owner") and type(member_aliases) is dict
              and 2<=len(member_aliases)<=3 and all(type(k) is str and type(v) is tuple and v
              and all(type(a) is str for a in v) for k,v in member_aliases.items()) and type(ignored_members) is tuple)
        self._roster,self._ignored=dict(member_aliases),ignored_members
        self._setup(registry,state_dir,authority,approved_publisher_host,enable_actual,test_transport)


def _claim_context(state_dir,registry,project_id,*,bundle):
    publication=(grants.bundle_loop_claimed_for_publication if bundle else grants.equivalence_loop_claimed_for_publication)(registry,project_id)
    a=publication.authority
    root=Path(state_dir).absolute(); flat._private(root)
    r=(bundle_source_receipt_from_json if bundle else equivalence_source_receipt_from_json)(
        _read_body(root/"source_receipt.json",flat._RECEIPT_LIMIT))
    _need(r==a.receipt and grants._verify_receipt(registry._intake,r)==r.receipt_sha256)
    b=_loader(bundle)(_read_body(root/"planning.json",flat._CONFIG_LIMIT),expected_binding_sha256=a.planning_binding_sha256,source=r.source)
    mode=flat._TEST if a.fixture_only else flat._ACTUAL
    ref=_llm_json.loads(_read_body(root/"admission_claim.json",2048))
    _need(ref["claim_id"]==publication.claim_id and a==_claim(registry,ref,b,r,mode))
    if bundle:
        from .declarative_bundle_actual_custody import verify_bundle_planning_lineage
        verify_bundle_planning_lineage(r,r.source,b)
    else:
        _need(r.binding==EquivalenceIntakeBinding.from_planning(r.source,b))
    return root,b,r,a,mode


def _load(state_dir,registry,*,project_id,bundle,expected_binding_sha256=None,expected_source_receipt_sha256=None):
    try:
        root,b,r,a,mode=_claim_context(state_dir,registry,project_id,bundle=bundle)
        _need((expected_binding_sha256 is None or b.binding_sha256==expected_binding_sha256) and
              (expected_source_receipt_sha256 is None or r.receipt_sha256==expected_source_receipt_sha256))
        blob=_read_body(root/"artifact.json",codec.MAX_ARTIFACT_BYTES)
        prev=None; result={}
        if bundle:
            from .declarative_bundle_actual_materialize import prediction_contract_for
            contract=prediction_contract_for(b,expected_binding_sha256=b.binding_sha256,members=r.members,archive_sha256=r.raw_sha256)
            _need(contract.contract_sha256==r.prediction_contract_sha256)
            result["prediction_contract"]=contract
        for phase,ledger in (("confirmation",registry._confirmation),("final",registry._final)):
            m=_parse(_read_body(root/(phase+".json"),flat._RECEIPT_LIMIT),bundle=bundle)
            g=flat._wire_grant({k:getattr(m,k) for k in flat._GRANT_KEYS},phase,r,prev)
            flat._verify_measured(m,r,g,a,mode)
            manifest=_check_manifest(blob,g,r,b,bundle=bundle)
            if phase=="final": flat._confirmed(manifest,prev)
            f=_frozen(phase,r,manifest,g,a,bundle=bundle)
            _need(ledger.state(f)==LedgerState("committed",m.receipt_sha256))
            result[phase]=prev=m
        return dict(**result,binding=b,source_receipt=r,model_bytes=blob,manifest=manifest,receipt_sha256=prev.receipt_sha256)
    except Exception:
        raise ValueError("native_loop_publication_unverified") from None


def load_committed_bundle_loop_evaluation(state_dir,registry,**kwargs):
    return _load(state_dir,registry,bundle=True,**kwargs)


def load_committed_equivalence_loop_evaluation(state_dir,registry,**kwargs):
    return _load(state_dir,registry,bundle=False,**kwargs)
