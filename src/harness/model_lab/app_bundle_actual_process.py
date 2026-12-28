"""App-owned native relational intake, Search-only release and one-use judges.

Only the child opens the exact authorized publisher ZIP, after irreversible
family/alias reservation. Held populations stay inside it until exit. Reuse of
the shared numeric phase protocol does not grant the flat-source codec access.
"""
from dataclasses import asdict, dataclass, replace
import os
from pathlib import Path
import secrets

from harness import _llm_json
from harness._artifact_io import json_bytes, sha256
from harness.contracts.common import canonical_sha256
from harness.evaluator_reservation import LedgerState
from harness.source_intake_reservation import ApprovedSource
from . import app_equivalence_actual_process as common
from . import declarative_bundle_actual_frozen as frozen
from .bundle_intake_diagnostics import intake_rejection_frame, intake_step
from .app_evaluator_process import _write_once, _harden_child, _open_registry
from .declarative_bundle_plan import validate_bundle_feature_selection
from .declarative_limits import MAX_DATA_BYTES
from .declarative_judge import _read_body
from .declarative_source_intake import _fetch_exact, _preflight_destination, _store_sealed
from .declarative_source_vault import seal_source, verify_vault_available


def _need(value, reason="scope"):
    if not value:
        raise ValueError("bundle_native_"+reason)


@dataclass(frozen=True, slots=True, repr=False)
class ActualBundleCommitment(common.ActualEquivalenceCommitment):
    source_receipt_sha256: str
    archive_sha256: str
    join_plan_sha256: str
    join_receipt_sha256: str
    prediction_contract_sha256: str


def _commit_for(r):
    return ActualBundleCommitment(**asdict(common._commit(r)),source_receipt_sha256=r.receipt_sha256,
        archive_sha256=r.raw_sha256,join_plan_sha256=r.binding.join_plan_sha256,
        join_receipt_sha256=r.join.receipt_sha256,prediction_contract_sha256=r.prediction_contract_sha256)


@dataclass(frozen=True, slots=True, repr=False)
class ActualBundleSearchRelease:
    search_view: object
    commitment: ActualBundleCommitment
    source_receipt: object   # exact type revalidated in custody/registry
    def __reduce_ex__(self,protocol):
        raise TypeError("nonportable_bundle_release")


@dataclass(frozen=True, slots=True, repr=False)
class ActualBundleMeasurement(common.ActualEquivalenceMeasurement):
    schema_version: str = "native-bundle-measurement.v1"
    def __post_init__(self):
        self._validate("native-bundle-measurement.v1")


def _parse_measurement(raw):
    result=ActualBundleMeasurement(**_llm_json.loads(raw))
    _need(raw==json_bytes(asdict(result)), "receipt")
    return result


def _claim(registry,ref,binding,receipt,mode):
    from .declarative_bundle_actual_registry import verify_bundle_claim
    _need(type(ref) is dict and set(ref)=={"handle","claim_id","authority_sha256"})
    a=verify_bundle_claim(registry,**ref)
    _need(a.receipt==receipt and a.planning_binding_sha256==binding.binding_sha256
          and a.fixture_only is (mode==common._TEST), "claim")
    return a


def _bundle_pins(b,r):
    """All native source/lookup identities used by BOTH inert components."""
    return dict(bundle_descriptor_sha256=b.bundle_descriptor.descriptor_sha256,
        join_plan_sha256=b.join_plan.plan_sha256,prebody_sha256=b.prebody_sha256,
        join_role_evidence_sha256=b.join_role_evidence_sha256,archive_sha256=r.raw_sha256,
        member_identities_sha256=canonical_sha256([asdict(m) for m in r.members]),
        join_receipt_sha256=r.join.receipt_sha256,prediction_contract_sha256=r.prediction_contract_sha256)


def _check_manifest(artifact,g,r,b):
    m=frozen.read_actual_frozen_manifest(artifact,g["artifact_sha256"])
    _need(all(m[k]==v for k,v in _bundle_pins(b,r).items()), "artifact_origin")
    validate_bundle_feature_selection(b.bundle_descriptor,b.join_plan,m["feature_cols"],
                                      expected_prebody_sha256=b.prebody_sha256)
    return common._check_numeric_manifest(m,g,r,b)


def _frozen(phase,r,m,g,a):
    fr=common._frozen(phase,r,m,g,a,version="native-bundle-phase-binding.v1")
    # Both separate score stores spend member/derived alias identities; the
    # contemporary population digest is already the primary ledger key.
    return replace(fr,holdout_alias_digests=tuple(sorted(r.content_digests-{fr.holdout_sha256})))


def _acquire(pipe,deadline,mode,source,relay_binding,low,ignored,reg,intake,root,*,extract_refs=False):
    from .declarative_bundle_actual_registry import reserve_bundle_source
    from . import declarative_bundle_actual_custody as custody
    from .declarative_bundle_actual_materialize import materialize_bundle_exact
    with intake_step("bundle_vault"):
        key=secrets.token_bytes(32)
        verify_vault_available(key)
        _preflight_destination(root)
    common._live(deadline)
    with intake_step("bundle_ledger_reserve"):
        attempt=reserve_bundle_source(reg,low)
    try:
        pipe.send_bytes(b"intake-reserved")
        _need(common._recv(pipe,32,deadline)==b"fetch")
        with intake_step("bundle_fetch"):
            if mode==common._TEST:
                raw,locator=common._recv(pipe,MAX_DATA_BYTES,deadline),source.locator
            else:
                _need(mode==common._ACTUAL and source.locator.startswith("https://"))
                raw,locator=_fetch_exact(source.locator,deadline_monotonic=deadline)
            _need(locator==source.locator,"source")
        common._live(deadline)
        def observe(hashes):
            common._live(deadline)
            custody.observe_bundle_content(intake,low,attempt,hashes)
        result=materialize_bundle_exact(raw,binding=relay_binding,expected_binding_sha256=relay_binding.binding_sha256,
                                        ignored_members=ignored,observe=observe)
        with intake_step("bundle_vault"):
            sealed=seal_source(raw_bytes=raw,normalized_bytes=result.joined_csv,key=key,
                               source_binding_sha256=source.binding_sha256,intake_attempt_id=attempt)
            _need(sealed.raw_sha256==result.archive_sha256 and sealed.normalized_sha256==result.join.output_sha256)
            _store_sealed(root/"source.sealed",sealed.artifact)
            del key
        common._live(deadline)
        with intake_step("bundle_ledger_commit"):
            r=custody.commit_bundle(intake,low,attempt,retrieved_locator=locator,raw_sha256=sealed.raw_sha256,
                normalized_sha256=sealed.normalized_sha256,custody_artifact_sha256=sealed.custody_artifact_sha256,
                outer=result.outer.derivation,nested=result.nested.receipt,members=result.members,join=result.join,
                population_lf_sha256=result.population_lf_sha256,
                prediction_contract_sha256=result.prediction_contract.contract_sha256)
            _need(custody.verify_bundle_receipt(intake,r)==r.receipt_sha256,"intake")
            _write_once(root/"source_receipt.json",custody.bundle_source_receipt_json(r))
        base = (r,result.nested.search_view,(result.nested.confirmation_csv,result.outer.holdout_csv))
        if extract_refs:
            # Retain only exact approved static lookup bytes in the original
            # child. Never return them over IPC or persist them before Final.
            from .bundle_reference_snapshot import extract_reference_snapshot
            try:
                references=extract_reference_snapshot(raw,binding=relay_binding,source_receipt=r,ignored_members=ignored)
            except (OSError,ValueError,TypeError):
                references=None  # explicit full ZIP prediction remains available
            return (*base,references)
        return base
    except BaseException:
        # Closing only our own still-reserved row; no retry/reinstatement if
        # commit, close or readback raced a process failure.
        try: custody.close_bundle(intake,low,attempt)
        except Exception: pass
        raise


def _child(pipe):
    try:
        from harness.broker.dot_bundle_native_transport import load_bundle_native_binding
        from .declarative_bundle_actual_custody import BundleIntakeBinding, bundle_source_receipt_json
        from .declarative_bundle_actual_registry import bundle_search_release_guard
        _harden_child()
        with open(os.devnull,"wb",buffering=0) as sink:
            for fd in (1,2): os.dup2(sink.fileno(),fd)
        pipe.send_bytes(b"native-ready")
        d=_llm_json.loads(pipe.recv_bytes(common._CONFIG_LIMIT))
        _need(d["schema"]=="native-bundle-evaluator.v1")
        root=Path(d["state_dir"]); common._private(root)
        deadline,mode=d["deadline"],d["mode"]
        common._live(deadline)
        reg,intake,conf,final=_open_registry(d["registry"])
        s=ApprovedSource(**(d["source"] | {"aliases":tuple(d["source"]["aliases"])}))
        common._source_mode(s,d["approved_host"],mode)
        b=load_bundle_native_binding(d["binding"].encode(),expected_binding_sha256=d["binding_sha256"],source=s)
        ignored=tuple(d["ignored_members"])
        low=BundleIntakeBinding.from_planning(s,b,member_aliases={k:tuple(v) for k,v in d["member_aliases"].items()},
                                               ignored_members=ignored)
        _write_once(root/"planning.json",b.to_bytes())
        r,view,held,lookup_snapshot=_acquire(pipe,deadline,mode,s,b,low,ignored,reg,intake,root,extract_refs=True)
        with intake_step("bundle_search_release"):
            pipe.send_bytes(bundle_source_receipt_json(r))
            _need(common._recv(pipe,32,deadline)==b"search")
            with bundle_search_release_guard(reg,r):
                pipe.send_bytes(json_bytes([asdict(fold) for fold in view.folds]))
                pipe.send_bytes(view.search_csv)
        del view
        ref=_llm_json.loads(common._recv(pipe,2048,deadline))
        a=_claim(reg,ref,b,r,mode)
        _write_once(root/"admission_claim.json",json_bytes(ref))
        pipe.send_bytes(b"claim-bound")
        artifact=prev=None
        def retain_lookup_after_final(measure):
            # Both scores already committed. A missing/disrupted cache never
            # grants another source fetch or changes a score/receipt.
            if lookup_snapshot is not None and measure.phase=="final":
                try:
                    from .bundle_reference_snapshot import store_reference_snapshot
                    store_reference_snapshot(root,lookup_snapshot,source_receipt=r)
                except (OSError,ValueError,TypeError):
                    pass
        for phase,ledger,data in zip(("confirmation","final"),(conf,final),held,strict=True):
            prev,artifact=common._run_numeric_phase(pipe,deadline,mode,phase,data,artifact,r,b,a,ledger,root,prev,
                          _check_manifest,_frozen,frozen.score_actual_frozen,ActualBundleMeasurement,_parse_measurement,
                          on_committed=retain_lookup_after_final if phase=="final" else None)
    except BaseException as exc:
        try: pipe.send_bytes(intake_rejection_frame(exc))
        except (EOFError,OSError): pass
    finally: pipe.close()


class ActualBundleEvaluator(common._NativeNumericEvaluator):
    _bundle_intake_diagnostics=True
    _planning_calls=3
    _commit_for=staticmethod(_commit_for)
    _child_entry=staticmethod(_child)
    _release_type=ActualBundleSearchRelease
    _claim_for=staticmethod(_claim)
    _measure_type=ActualBundleMeasurement
    _parse_measurement=staticmethod(_parse_measurement)

    @staticmethod
    def _claim_type():
        from .declarative_bundle_actual_registry import BundleClaimedHost
        return BundleClaimedHost

    @staticmethod
    def _permit_type():
        from harness.bundle_actual_controller import ActualBundleController
        return ActualBundleController

    def __init__(self,*,registry,state_dir,authority,approved_publisher_host,member_aliases,ignored_members=(),
                 enable_actual=False,test_transport=None):
        from harness.broker.dot_bundle_native_transport import DotBundleNativeTransport
        _need(type(self) is ActualBundleEvaluator and not hasattr(self,"_owner")
              and type(authority) is DotBundleNativeTransport and type(enable_actual) is bool, "configuration")
        _need((enable_actual and test_transport is None) or
              (not enable_actual and type(test_transport) is bytes and 0<len(test_transport)<=MAX_DATA_BYTES),"mode")
        _need(type(member_aliases) is dict and 2<=len(member_aliases)<=3 and all(
            type(k) is str and type(v) is tuple and len(v)>0 and all(type(a) is str for a in v)
            for k,v in member_aliases.items()) and type(ignored_members) is tuple, "roster")
        self._roster=dict(member_aliases)
        self._ignored=ignored_members
        self._init_state(registry,state_dir,authority,approved_publisher_host,enable_actual,test_transport)

    def _config_doc(self,binding):
        from .declarative_bundle_actual_custody import BundleIntakeBinding
        self._low=BundleIntakeBinding.from_planning(self._source,binding,member_aliases=self._roster,
                                                   ignored_members=self._ignored)
        return json_bytes(dict(schema="native-bundle-evaluator.v1",registry=self._config,
               source=asdict(self._source),state_dir=str(self.state_dir),mode=self._mode,deadline=self._deadline,
               approved_host=self._host,binding=binding.to_bytes().decode(),binding_sha256=self._binding_pin,
               member_aliases=self._roster,ignored_members=self._ignored))

    def _intake_readback(self,binding):
        from .declarative_bundle_actual_custody import bundle_source_receipt_from_json, verify_bundle_receipt
        r=bundle_source_receipt_from_json(self._receive(common._RECEIPT_LIMIT))
        _need(r.binding==self._low and verify_bundle_receipt(self._registry._intake,r)==r.receipt_sha256,"intake")
        return r


def load_committed_bundle_evaluation(state_dir,registry,*,project_id,expected_binding_sha256=None,
                                     expected_source_receipt_sha256=None):
    """Read-only publisher rebinds original archive, lookup, join and frozen pair.
    Does not touch the vault, source URL or any row population or perform a fit.
    """
    from harness.broker.dot_bundle_native_transport import load_bundle_native_binding
    from .declarative_bundle_actual_registry import bundle_claimed_for_publication
    from .declarative_bundle_actual_custody import bundle_source_receipt_from_json,verify_bundle_receipt
    from .declarative_bundle_actual_materialize import prediction_contract_for
    try:
        root=Path(state_dir).absolute(); common._private(root)
        publication=bundle_claimed_for_publication(registry,project_id)
        a=publication.authority
        mode=common._TEST if a.fixture_only else common._ACTUAL
        ref=_llm_json.loads(_read_body(root/"admission_claim.json",2048))
        r=bundle_source_receipt_from_json(_read_body(root/"source_receipt.json",common._RECEIPT_LIMIT))
        _need(r==a.receipt and verify_bundle_receipt(registry._intake,r)==r.receipt_sha256
              and (expected_source_receipt_sha256 is None or expected_source_receipt_sha256==r.receipt_sha256)
              and (expected_binding_sha256 is None or expected_binding_sha256==a.planning_binding_sha256))
        b=load_bundle_native_binding(_read_body(root/"planning.json",common._CONFIG_LIMIT),
                                    expected_binding_sha256=a.planning_binding_sha256,source=r.source)
        _need(a==_claim(registry,ref,b,r,mode) and ref["claim_id"]==publication.claim_id)
        contract=prediction_contract_for(b,expected_binding_sha256=b.binding_sha256,members=r.members,
                                         archive_sha256=r.raw_sha256)
        _need(contract.contract_sha256==r.prediction_contract_sha256,"lookup")
        artifact=_read_body(root/"artifact.json",frozen.MAX_ARTIFACT_BYTES)
        prev=None; values={}
        for phase,ledger in (("confirmation",registry._confirmation),("final",registry._final)):
            m=_parse_measurement(_read_body(root/(phase+".json"),common._RECEIPT_LIMIT))
            g=common._wire_grant({k:getattr(m,k) for k in common._GRANT_KEYS},phase,r,prev)
            common._verify_measured(m,r,g,a,mode)
            manifest=_check_manifest(artifact,g,r,b)
            if phase=="final": common._confirmed(manifest,prev)
            fr=_frozen(phase,r,manifest,g,a)
            _need(ledger.state(fr)==LedgerState("committed",m.receipt_sha256),"score_commit")
            values[phase]=prev=m
        return dict(**values,binding=b,source_receipt=r,prediction_contract=contract,model_bytes=artifact,
                    manifest=manifest,receipt_sha256=prev.receipt_sha256)
    except Exception:
        raise ValueError("bundle_actual_publication_unverified") from None
