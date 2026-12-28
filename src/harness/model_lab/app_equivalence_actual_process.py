"""Native, opt-in prospective exact-tuple evaluator.

Only a live application planning transport can start an intake. One hardened
child acquires a previously registered source, releases Search-relative folds
and Search data, and retains its Confirmation and Final slices. A registered
claim and explicit frozen choice are independently checked before each one-use
score. A crash never authorizes a re-fetch, re-partition, fit, or replay.
This is trusted same-account process isolation, not an independent operator.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import multiprocessing
import os
from pathlib import Path
import secrets
from threading import RLock
from time import monotonic
from urllib.parse import urlsplit

from harness import _llm_json
from harness._artifact_io import json_bytes, sha256
from harness.contracts.common import canonical_sha256
from harness.evaluator_reservation import FrozenEvaluation, LedgerState
from harness.source_intake_reservation import ApprovedSource
from .app_evaluator_process import _registry_config, _open_registry, _write_once, _harden_child
from .app_equivalence_fixture_process import _digest, _open_private_dir
from .declarative_equivalence_custody import (
    EquivalenceIntakeBinding, EquivalenceSourceReceipt, equivalence_source_receipt_from_json,
    equivalence_source_receipt_json,
)
from .declarative_equivalence_nested import (
    EquivalenceSearchFold, EquivalenceSearchView, build_nested_equivalence_partitions, validate_equivalence_search_view,
)
from .declarative_equivalence_partition import derive_equivalence_partitions
from .declarative_limits import MAX_DATA_BYTES, MAX_ROWS
from .bundle_intake_diagnostics import BundleIntakeRejected, receive_intake_frame, public_intake_reason
from .declarative_judge import _read_body
from .declarative_source_intake import (
    NormalizationPlan, normalization_plan_document, normalization_plan_from_document,
    _fetch_exact, _normalize, _preflight_destination, _store_sealed,
)
from .declarative_source_vault import seal_source, verify_vault_available

_CONFIG_LIMIT = 16 * 1024**2
_ARTIFACT_LIMIT = 16 * 1024**2
_FOLDS_LIMIT = 2 * 1024**2
_RECEIPT_LIMIT = 1024**2
_GRANT_LIMIT = 3072
_ACTUAL, _TEST = "approved_publisher_https", "invented_test_transport"
_GRANT_KEYS = frozenset(("phase", "metric", "artifact_sha256", "search_projection_sha256", "grant_sha256",
                         "previous_receipt_sha256", "selection_sha256", "measurement_sha256"))
_METRICS = frozenset(("mae", "rmse", "brier", "log_loss", "accuracy", "balanced_accuracy", "macro_f1"))


class ActualEquivalenceRejected(ValueError):
    """Fixed app-safe error, without source paths, row contents or driver diagnostics."""


def _need(condition, reason="protocol"):
    if not condition:
        raise ActualEquivalenceRejected("equivalence_actual_"+reason)


def _live(deadline):
    _need(type(deadline) in (float, int) and math.isfinite(deadline) and monotonic() < deadline, "deadline")


def _private(path):
    fd = _open_private_dir(str(path))
    os.close(fd)


def _source_mode(source, host, mode):
    _need(type(source) is ApprovedSource and type(host) is str and host == urlsplit(source.locator).hostname)
    source.__post_init__()
    markers = [s.startswith("synthetic:") for s in (source.family, source.edition, *source.aliases)]
    _need((mode == _TEST and all(markers) and host.endswith(".invalid"))
          or (mode == _ACTUAL and not any(markers) and not host.endswith(".invalid") and host != "invalid"),
          "source_mode")


def _authorized(source, host, normalization, mode, binding):
    _source_mode(source, host, mode)
    _need(type(normalization) is NormalizationPlan and normalization.digest == source.normalization_sha256
          and binding.source_binding_sha256 == source.binding_sha256
          and binding.publisher_descriptor.descriptor_sha256 == source.descriptor_sha256
          and normalization.columns == tuple(c.name for c in binding.publisher_descriptor.columns), "source_scope")
    if normalization.expected_rows is not None:
        # 20 train + 5 validation, 5 Confirmation, 5 Final are necessary, not sufficient.
        _need(normalization.expected_rows >= 35, "population_minimum")


@dataclass(frozen=True, slots=True, repr=False)
class ActualEquivalenceCommitment:
    body_sha256: str
    source_binding_sha256: str
    descriptor_sha256: str
    outer_plan_sha256: str
    inner_plan_sha256: str
    outer_role_evidence_sha256: str
    inner_role_evidence_sha256: str
    search_projection_sha256: str
    outer_derivation_sha256: str
    nested_receipt_sha256: str


def _commit(r):
    b = r.binding
    return ActualEquivalenceCommitment(r.normalized_sha256, r.source.binding_sha256, b.descriptor_sha256,
        b.outer_plan_sha256, b.inner_plan_sha256, b.outer_role_evidence_sha256, b.inner_role_evidence_sha256,
        r.nested.search_projection_sha256, r.outer.derivation_sha256, r.nested.receipt_sha256)


@dataclass(frozen=True, slots=True, repr=False)
class ActualEquivalenceSearchRelease:
    search_view: EquivalenceSearchView
    commitment: ActualEquivalenceCommitment
    source_receipt: EquivalenceSourceReceipt

    def __reduce_ex__(self, protocol):
        raise TypeError("nonportable_equivalence_admission")


@dataclass(frozen=True, slots=True, repr=False)
class ActualEquivalenceMeasurement:
    phase: str
    metric: str
    model_score: float
    baseline_score: float
    rows: int
    artifact_sha256: str
    search_projection_sha256: str
    grant_sha256: str
    previous_receipt_sha256: str | None
    source_receipt_sha256: str
    selection_sha256: str
    measurement_sha256: str
    transport_kind: str
    authority_sha256: str
    schema_version: str = "native-equivalence-measurement.v1"

    def __post_init__(self):
        self._validate("native-equivalence-measurement.v1")

    def _validate(self,schema):
        _need(self.schema_version == schema
              and self.transport_kind in (_TEST, _ACTUAL) and self.phase in ("confirmation", "final")
              and self.metric in _METRICS and type(self.rows) is int and 0 < self.rows <= MAX_ROWS
              and all(type(s) is float and math.isfinite(s) and s >= 0 for s in (self.model_score,self.baseline_score))
              and (self.metric not in ("brier","accuracy","balanced_accuracy","macro_f1")
                   or max(self.model_score,self.baseline_score) <= 1)
              and all(_digest(getattr(self,k)) for k in ("grant_sha256","source_receipt_sha256","selection_sha256",
                  "measurement_sha256","artifact_sha256","authority_sha256","search_projection_sha256"))
              and (self.previous_receipt_sha256 is None if self.phase == "confirmation"
                   else _digest(self.previous_receipt_sha256)), "receipt")

    @property
    def receipt_sha256(self):
        return canonical_sha256(asdict(self))


def _wire_grant(g, phase, r, prev):
    _need(type(g) is dict and set(g) == _GRANT_KEYS and g["phase"] == phase and g["metric"] in _METRICS
          and g["search_projection_sha256"] == r.nested.search_projection_sha256
          and all(_digest(g[k]) for k in _GRANT_KEYS - {"phase","metric","previous_receipt_sha256"})
          and g["previous_receipt_sha256"] == (None if prev is None else prev.receipt_sha256)
          and (prev is None or (g["grant_sha256"] != prev.grant_sha256 and all(g[k] == getattr(prev,k)
               for k in ("metric","artifact_sha256","selection_sha256","measurement_sha256")))), "score_scope")
    return g


def _check_manifest(artifact, g, receipt, binding):
    from .declarative_equivalence_actual_frozen import read_actual_frozen_manifest
    m = read_actual_frozen_manifest(artifact, g["artifact_sha256"])
    return _check_numeric_manifest(m,g,receipt,binding)

def _check_numeric_manifest(m,g,receipt,binding):
    c = _commit(receipt)
    _need(all(m[k] == getattr(c,k) for k in ("source_binding_sha256","descriptor_sha256","outer_plan_sha256",
               "inner_plan_sha256","outer_derivation_sha256","search_projection_sha256","nested_receipt_sha256",
               "outer_role_evidence_sha256","inner_role_evidence_sha256"))
          and m["normalized_body_sha256"] == c.body_sha256 and m["source_receipt_sha256"] == receipt.receipt_sha256
          and m["binding_sha256"] == binding.binding_sha256 and m["training_rows"] == receipt.nested.search_rows
          and m["search_sha256"] == receipt.nested.search_sha256 and m["metric_id"] == g["metric"]
          and m["task"] == binding.outer_plan.task and m["target_col"] == binding.outer_plan.target_col
          and tuple(m["tuple_cols"]) == binding.outer_plan.tuple_cols and all(m[k] == g[k] for k in (
              "selection_sha256","measurement_sha256")), "artifact_scope")
    return m


def _confirmed(manifest, prev):
    p = manifest["confirmation_policy"]
    gain = (prev.baseline_score - prev.model_score if p["direction"] == "minimize"
            else prev.model_score - prev.baseline_score)
    _need(math.isfinite(gain) and gain >= p["minimum_gain"], "confirmation_failed")


def _frozen(phase, receipt, m, g, authority, *, version="native-equivalence-phase-binding.v1"):
    s = receipt.source
    # Durable key binds the separately registered source+alias identity, frozen
    # candidate, goal/role claim and chained phase grant. Neither score in key.
    contract = canonical_sha256({"version":version,
            "authority_sha256":authority.authority_sha256,"source_receipt_sha256":receipt.receipt_sha256,"grant":g})
    return FrozenEvaluation(s.family, s.edition, s.aliases,
        receipt.nested.confirmation_sha256 if phase == "confirmation" else receipt.holdout_sha256,
        contract, m["choice_sha256"], m["candidate_sha256"], g["artifact_sha256"],
        () if phase == "confirmation" else receipt.holdout_alias_digests)


def _claim(registry, ref, binding, r, mode):
    from .declarative_equivalence_registry import verify_equivalence_claim
    _need(type(ref) is dict and set(ref) == {"handle","claim_id","authority_sha256"})
    a = verify_equivalence_claim(registry, **ref)
    _need(a.receipt == r and a.planning_binding_sha256 == binding.binding_sha256
          and a.fixture_only is (mode == _TEST), "claim")
    return a


def _parse_measurement(raw):
    m = ActualEquivalenceMeasurement(**_llm_json.loads(raw))
    _need(json_bytes(asdict(m)) == raw, "receipt")
    return m


def _verify_measured(m, r, g, a, mode):
    _need(m.rows == (r.nested.confirmation_rows if m.phase == "confirmation" else r.outer.holdout_rows)
          and m.source_receipt_sha256 == r.receipt_sha256 and m.transport_kind == mode
          and m.authority_sha256 == a.authority_sha256 and all(getattr(m,k) == v for k,v in g.items()), "receipt")


def _recv(pipe, limit, deadline):
    _live(deadline)
    _need(pipe.poll(max(0,deadline-monotonic())), "deadline")
    value = pipe.recv_bytes(limit)
    _live(deadline)
    return value


def _materialize(raw, norm, b, low, key, root, attempt):
    normalized = _normalize(raw, norm)
    outer = derive_equivalence_partitions(normalized,b.outer_plan,publisher_descriptor=b.publisher_descriptor,
        descriptor=b.descriptor,expected_source_sha256=sha256(normalized),expected_descriptor_sha256=low.descriptor_sha256,
        expected_plan_sha256=low.outer_plan_sha256,source_binding_sha256=low.source.binding_sha256,
        role_evidence_sha256=low.outer_role_evidence_sha256)
    nested = build_nested_equivalence_partitions(outer.development_csv,b.inner_plan,outer_derivation=outer.derivation,
        outer_sidecar=outer.sidecar,expected_outer_derivation_sha256=outer.derivation.derivation_sha256,
        expected_inner_plan_sha256=low.inner_plan_sha256,inner_role_evidence_sha256=low.inner_role_evidence_sha256)
    v = validate_equivalence_search_view(nested.search_view,expected_projection_sha256=nested.receipt.search_projection_sha256)
    sealed = seal_source(raw_bytes=raw,normalized_bytes=normalized,key=key,source_binding_sha256=low.source.binding_sha256,
                         intake_attempt_id=attempt)
    _store_sealed(root/"source.sealed",sealed.artifact)
    return (v, outer.derivation, nested.receipt, (nested.confirmation_csv,outer.holdout_csv), sealed.raw_sha256,
            sealed.normalized_sha256, sealed.custody_artifact_sha256)


def _acquire(pipe, deadline, mode, s, norm, binding, reg, intake, root):
    from .declarative_equivalence_registry import reserve_equivalence_source, assert_equivalence_search_fresh
    low = EquivalenceIntakeBinding.from_planning(s,binding)
    key = secrets.token_bytes(32)
    verify_vault_available(key)
    _preflight_destination(root)
    _live(deadline)
    attempt = reserve_equivalence_source(reg,low)
    try:
        pipe.send_bytes(b"intake-reserved")
        _need(_recv(pipe,32,deadline) == b"fetch")
        if mode == _TEST:
            raw, locator = _recv(pipe,MAX_DATA_BYTES,deadline), s.locator
        else:
            raw, locator = _fetch_exact(s.locator,deadline_monotonic=deadline)
        _need(locator == s.locator, "source_scope")
        _live(deadline)
        view, outer, nested, held, raw_pin, normalized_pin, artifact_pin = _materialize(raw,norm,binding,low,key,root,attempt)
        del key, raw
        _live(deadline)
        receipt = intake.commit_equivalence(low,attempt,retrieved_locator=locator,raw_sha256=raw_pin,
            normalized_sha256=normalized_pin,custody_artifact_sha256=artifact_pin,outer=outer,nested=nested)
        _need(intake.verify_equivalence_receipt(receipt) == receipt.receipt_sha256, "source_commit")
        _write_once(root/"source_receipt.json",equivalence_source_receipt_json(receipt))
        _need(assert_equivalence_search_fresh(reg,receipt) == receipt.receipt_sha256, "source_overlap")
        return receipt, view, held
    except BaseException:
        if intake.state_equivalence(low).status == "reserved":
            intake.close_equivalence_without_receipt(low,attempt)
        raise


def _phase(pipe, deadline, mode, phase, data, artifact, r, b, a, ledger, root, prev):
    from .declarative_equivalence_actual_frozen import score_actual_frozen
    return _run_numeric_phase(pipe,deadline,mode,phase,data,artifact,r,b,a,ledger,root,prev,
            _check_manifest, _frozen, score_actual_frozen, ActualEquivalenceMeasurement, _parse_measurement)

def _run_numeric_phase(pipe,deadline,mode,phase,data,artifact,r,b,a,ledger,root,prev,
                       check_manifest, frozen_for, score_frozen, receipt_type, parse_receipt, *, before_reserve=None, on_committed=None):
    """Ledger spend and score are inseparable; codec/record types set by trusted child."""
    g = _wire_grant(_llm_json.loads(_recv(pipe,_GRANT_LIMIT,deadline)),phase,r,prev)
    if phase == "confirmation":
        artifact = _recv(pipe,_ARTIFACT_LIMIT,deadline)
    m = check_manifest(artifact,g,r,b)
    if phase == "final": _confirmed(m,prev)
    if before_reserve is not None:
        before_reserve(phase,m,g,prev)  # v2 recovery: inspect operator readback, not scoring data
    if phase == "confirmation":
        _write_once(root/"artifact.json",artifact)
    frozen = frozen_for(phase,r,m,g,a)
    _live(deadline)
    attempt = ledger.reserve(frozen)
    try:
        pipe.send_bytes(b"score-reserved")
        _need(_recv(pipe,32,deadline) == b"score")
        # Only touch the selected scoring population AFTER persistent reservation.
        _need(sha256(data) == frozen.holdout_sha256, "population")
        result = score_frozen(artifact,g["artifact_sha256"],data)
        _need(type(result) is dict and set(result) == {"rows","candidate_score","baseline_score"}, "score")
        measure = receipt_type(**g,model_score=result["candidate_score"],baseline_score=result["baseline_score"],
            rows=result["rows"],source_receipt_sha256=r.receipt_sha256,transport_kind=mode,authority_sha256=a.authority_sha256)
        _verify_measured(measure,r,g,a,mode)
        raw = json_bytes(asdict(measure))
        _live(deadline)
        _write_once(root/(phase+".json"),raw)
        verified = parse_receipt(_read_body(root/(phase+".json"),_RECEIPT_LIMIT))
        _need(verified == measure and verified.receipt_sha256 == measure.receipt_sha256, "receipt")
        state = ledger.finish(frozen,attempt,result_sha256=verified.receipt_sha256)
        _need(state == LedgerState("committed",verified.receipt_sha256) and ledger.state(frozen) == state, "score_commit")
        if on_committed is not None:
            on_committed(verified)  # optional postcommit side artifact, never a new score
        pipe.send_bytes(raw)
        return verified, artifact
    except BaseException:
        # A failed/uncertain write/readback cannot be "retried" by scoring.
        if ledger.state(frozen).status == "reserved":
            ledger.finish(frozen,attempt)
        raise


def _child(pipe):
    try:
        from harness.broker.dot_equivalence_transport import load_equivalence_binding
        _harden_child()
        with open(os.devnull,"wb",buffering=0) as sink:
            for fd in (1,2): os.dup2(sink.fileno(),fd)
        pipe.send_bytes(b"native-ready")
        d = _llm_json.loads(pipe.recv_bytes(_CONFIG_LIMIT))
        _need(d["schema"] == "native-equivalence-evaluator.v1")
        deadline, mode, root = d["deadline"], d["mode"], Path(d["state_dir"])
        _private(root)
        _live(deadline)
        reg, intake, conf, final = _open_registry(d["registry"])
        s = ApprovedSource(**(d["source"] | {"aliases":tuple(d["source"]["aliases"])}))
        norm = normalization_plan_from_document(d["normalization"])
        b = load_equivalence_binding(d["binding"].encode(),expected_binding_sha256=d["binding_sha256"],source=s)
        _authorized(s,d["approved_host"],norm,mode,b)
        _write_once(root/"planning.json",b.to_bytes())
        receipt, view, held = _acquire(pipe,deadline,mode,s,norm,b,reg,intake,root)
        pipe.send_bytes(equivalence_source_receipt_json(receipt))
        _need(_recv(pipe,32,deadline) == b"search")
        from .declarative_equivalence_registry import equivalence_search_release_guard
        with equivalence_search_release_guard(reg,receipt):
            pipe.send_bytes(json_bytes([asdict(f) for f in view.folds]))
            pipe.send_bytes(view.search_csv)
        del view
        ref = _llm_json.loads(_recv(pipe,2048,deadline))
        a = _claim(reg,ref,b,receipt,mode)
        _write_once(root/"admission_claim.json",json_bytes(ref))
        pipe.send_bytes(b"claim-bound")
        artifact = prev = None
        for phase, ledger, data in zip(("confirmation","final"),(conf,final),held,strict=True):
            prev, artifact = _phase(pipe,deadline,mode,phase,data,artifact,receipt,b,a,ledger,root,prev)
    except BaseException:
        try: pipe.send_bytes(b"native-rejected")
        except (OSError,EOFError): pass
    finally:
        pipe.close()


def _search(r, raw_folds, data, *, release_type=ActualEquivalenceSearchRelease,commit_for=_commit):
    c = commit_for(r)
    d = _llm_json.loads(raw_folds)
    _need(type(d) is list and 2 <= len(d) <= 5)
    folds = []
    for f in d:
        _need(type(f) is dict and set(f) == {"fold_id","train_indices","validation_indices"}
              and all(type(f[k]) is list and len(f[k]) <= MAX_ROWS for k in ("train_indices","validation_indices")))
        folds.append(EquivalenceSearchFold(f["fold_id"],tuple(f["train_indices"]),tuple(f["validation_indices"])))
    v = EquivalenceSearchView("equivalence-search-projection.v1","unseen_full_predictor_tuples_only",
            c.source_binding_sha256,c.descriptor_sha256,c.outer_plan_sha256,c.inner_plan_sha256,c.outer_derivation_sha256,
            c.inner_role_evidence_sha256,data,tuple(folds))
    validate_equivalence_search_view(v,expected_projection_sha256=c.search_projection_sha256)
    _need(v.search_sha256 == r.nested.search_sha256
          and len(folds[0].train_indices)+len(folds[0].validation_indices) == r.nested.search_rows)
    return release_type(v,c,r)


class _NativeNumericEvaluator:
    """Shared nonportable process owner. Concrete subtypes wire native-only
    codecs, relay/permit types, child entrypoint, source intake and claim."""
    _bundle_intake_diagnostics = False

    def _init_state(self,registry,state_dir,authority,approved_publisher_host,enable_actual,test_transport):
        _need(not hasattr(self,"_owner"),"already_initialized")
        self._authority = authority
        self._registry = registry
        self._mode = _ACTUAL if enable_actual else _TEST
        self._test = test_transport
        self._source, self._host = authority.source, approved_publisher_host
        _source_mode(self._source,self._host,self._mode)
        self._config = _registry_config(registry)
        root = Path(state_dir).absolute()
        _private(root.parent)
        root.mkdir(mode=0o700,exist_ok=False)
        _private(root)
        self.state_dir = root
        self._owner, self._pid, self._lock = self, os.getpid(), RLock()
        self._deadline = authority.deadline_monotonic
        self._binding = self._binding_pin = self._release = self._release_pin = None
        self._claim = self._pipe = self._proc = self._controller = None
        self._receipts = {}
        self._state = "new"

    def __reduce_ex__(self, protocol):
        raise TypeError("nonportable_equivalence_evaluator")

    binding = property(lambda self: self._binding)
    binding_sha256 = property(lambda self: self._binding_pin)
    deadline_monotonic = property(lambda self: self._deadline)
    authority = property(lambda self: self._authority)

    def _own(self):
        _need(self._owner is self and self._pid == os.getpid(), "owner")

    def _check(self):
        self._own()
        self._authority.check_live()
        _need(self._authority.deadline_monotonic == self._deadline and self._authority.source == self._source)
        _live(self._deadline)

    def _receive(self, limit):
        while True:
            self._check()
            if self._pipe.poll(min(.05,max(0,self._deadline-monotonic()))):
                raw = self._pipe.recv_bytes(limit)
                if self._bundle_intake_diagnostics and self._state == "acquiring":
                    receive_intake_frame(raw)
                _need(raw != b"native-rejected", "child_rejected")
                self._check()
                return raw

    def _shutdown(self):
        if self._pipe is not None:
            self._pipe.close()
            self._pipe = None
        p, self._proc = self._proc, None
        if p is not None and p.pid is not None:
            p.join(.15)
            if p.is_alive():
                p.kill()
                p.join()
            p.close()
        self._test = None

    def close(self):
        self._own()
        with self._lock:
            self._shutdown()
            self._state = "closed"

    def _before_source(self, binding):
        # Legacy wire formats never acquire a source on a marked recovery store.
        # v2 overrides this hook; do not reinterpret old receipts or decisions.
        from harness.recovery_runtime_gate import require_gate_context
        require_gate_context(self._registry, None, source=self._source)

    def _before_search_release(self, receipt):
        pass

    def _before_score_reservation(self, phase, grant, artifact, prev):
        pass

    def _after_score_commit(self, result, frozen):
        pass

    def acquire(self, *, binding):
        self._own()
        with self._lock:
            _need(self._state == "new", "source_spent")
            self._state = "acquiring"
            try:
                self._check()
                self._binding_pin = binding.binding_sha256
                _need(self._authority.require_verified_binding(self._binding_pin) is binding
                      and self._authority.calls_consumed == self._planning_calls and self._authority.remaining_calls >= 5, "planning")
                self._binding = binding
                doc = self._config_doc(binding)
                _need(len(doc) <= _CONFIG_LIMIT)
                self._before_source(binding)
                self._check()
                ctx = multiprocessing.get_context("spawn")
                self._pipe, remote = ctx.Pipe(duplex=True)
                try:
                    self._proc = ctx.Process(target=self._child_entry,args=(remote,),daemon=True)
                    self._proc.start()
                finally:
                    remote.close()
                _need(self._receive(32) == b"native-ready")
                self._pipe.send_bytes(doc)
                _need(self._receive(32) == b"intake-reserved")
                self._check()
                self._pipe.send_bytes(b"fetch")
                if self._mode == _TEST:
                    self._pipe.send_bytes(self._test)
                    self._test = None
                receipt = self._intake_readback(binding)
                self._before_search_release(receipt)
                self._check()
                self._pipe.send_bytes(b"search")
                result = _search(receipt,self._receive(_FOLDS_LIMIT),self._receive(MAX_DATA_BYTES),
                                 release_type=self._release_type,commit_for=self._commit_for)
                self._check()
                self._release = result
                self._release_pin = receipt.receipt_sha256
                self._state = "awaiting_claim"
                return result
            except Exception as exc:
                self.close()
                if self._bundle_intake_diagnostics:
                    raise BundleIntakeRejected(public_intake_reason(exc)) from None
                raise ActualEquivalenceRejected("equivalence_actual_acquisition_failed") from None

    def verify_returned_release(self, release):
        self._own()
        _need(type(release) is self._release_type and release is self._release
              and release.source_receipt.receipt_sha256 == self._release_pin
              and release.commitment == self._commit_for(release.source_receipt), "unverified_release")
        validate_equivalence_search_view(release.search_view,expected_projection_sha256=release.commitment.search_projection_sha256)
        return release.commitment

    def bind_claim(self, claim):
        self._own()
        with self._lock:
            _need(self._state == "awaiting_claim", "claim_spent")
            self._state = "binding_claim"
            try:
                self._check()
                _need(type(claim) is self._claim_type())
                ref = {"claim_id":claim.claim_id,"handle":claim.handle,"authority_sha256":claim.authority_sha256}
                self._claim = self._claim_for(self._registry,ref,self._binding,self._release.source_receipt,self._mode)
                self._pipe.send_bytes(json_bytes(ref))
                _need(self._receive(32) == b"claim-bound")
                self._state = "confirmation"
            except Exception:
                self.close()
                raise ActualEquivalenceRejected("equivalence_actual_claim_failed") from None

    def _score(self, phase, artifact, permit):
        self._own()
        with self._lock:
            _need(self._state == phase, "phase_spent")
            self._state = "scoring"
            try:
                self._check()
                _need(type(permit) is self._permit_type() and permit.relay is self._authority
                      and (self._controller is None or permit is self._controller)
                      and type(artifact) is bytes and 0 < len(artifact) <= _ARTIFACT_LIMIT, "permit")
                self._controller = permit
                self.verify_returned_release(self._release)
                r = self._release.source_receipt
                prev = None if phase == "confirmation" else self.verify_measurement(self._receipts["confirmation"][0])
                g = _wire_grant(permit.verify_live(phase,evaluator_session=self,release=self._release),phase,r,prev)
                _need(g["artifact_sha256"] == sha256(artifact), "artifact_scope")
                frozen = self._before_score_reservation(phase,g,artifact,prev)
                self._check()
                self._pipe.send_bytes(json_bytes(g))
                if phase == "confirmation":
                    self._pipe.send_bytes(artifact)
                _need(self._receive(32) == b"score-reserved")
                self._check()
                self._pipe.send_bytes(b"score")
                result = self._parse_measurement(self._receive(_RECEIPT_LIMIT))
                _verify_measured(result,r,g,self._claim,self._mode)
                self._after_score_commit(result,frozen)
                self._check()
                self._receipts[phase] = (result,result.receipt_sha256)
                self._state = "final" if phase == "confirmation" else "done"
                if phase == "final": self._shutdown()
                return result
            except Exception:
                self.close()
                raise ActualEquivalenceRejected("equivalence_actual_"+phase+"_failed") from None

    def confirm(self, *, artifact, permit):
        return self._score("confirmation",artifact,permit)

    def finalize(self, *, artifact, permit):
        return self._score("final",artifact,permit)

    def verify_measurement(self, receipt):
        self._own()
        _need(type(receipt) is self._measure_type and receipt.phase in self._receipts
              and self._receipts[receipt.phase][0] is receipt
              and self._receipts[receipt.phase][1] == receipt.receipt_sha256, "unverified_measurement")
        return receipt


class ActualEquivalenceEvaluator(_NativeNumericEvaluator):
    _planning_calls=2
    _commit_for=staticmethod(_commit)
    _child_entry=staticmethod(_child)
    _release_type=ActualEquivalenceSearchRelease
    _claim_for=staticmethod(_claim)
    _measure_type=ActualEquivalenceMeasurement
    _parse_measurement=staticmethod(_parse_measurement)
    @staticmethod
    def _claim_type():
        from .declarative_equivalence_registry import EquivalenceClaimedHost
        return EquivalenceClaimedHost
    @staticmethod
    def _permit_type():
        from harness.equivalence_actual_controller import ActualEquivalenceController
        return ActualEquivalenceController
    def __init__(self, *, registry, state_dir, authority, approved_publisher_host, normalization,
                 enable_actual=False, test_transport=None):
        from harness.broker.dot_equivalence_transport import DotEquivalenceTransport
        _need(type(self) is ActualEquivalenceEvaluator and not hasattr(self,"_owner")
              and type(authority) is DotEquivalenceTransport and type(enable_actual) is bool
              and type(normalization) is NormalizationPlan, "configuration")
        _need((enable_actual and test_transport is None) or
              (not enable_actual and type(test_transport) is bytes and 0 < len(test_transport) <= MAX_DATA_BYTES),
              "source_mode")
        self._norm=normalization
        _need(authority.source.normalization_sha256 == normalization.digest, "source_scope")
        self._init_state(registry,state_dir,authority,approved_publisher_host,enable_actual,test_transport)

    def _config_doc(self,binding):
        _authorized(self._source,self._host,self._norm,self._mode,binding)
        doc = json_bytes({"schema":"native-equivalence-evaluator.v1","registry":self._config,
                "source":asdict(self._source),"normalization":normalization_plan_document(self._norm),
                "state_dir":str(self.state_dir),"mode":self._mode,"deadline":self._deadline,
                "approved_host":self._host,"binding":binding.to_bytes().decode(),"binding_sha256":self._binding_pin})
        return doc

    def _intake_readback(self,binding):
        receipt = equivalence_source_receipt_from_json(self._receive(_RECEIPT_LIMIT))
        _need(receipt.binding == EquivalenceIntakeBinding.from_planning(self._source,binding)
              and self._registry._intake.verify_equivalence_receipt(receipt) == receipt.receipt_sha256,
              "source_commit")
        return receipt


def load_committed_equivalence_evaluation(state_dir, registry, *, project_id, expected_binding_sha256=None,
                                          expected_source_receipt_sha256=None):
    """Read-only aggregate/model publication under the original claimed project's ledgers.

    Never opens the sealed source, never creates an evaluator, never reserves,
    completes an uncertain transaction, opens a scoring population, or predicts.
    """
    from harness.broker.dot_equivalence_transport import load_equivalence_binding
    from .declarative_equivalence_registry import equivalence_claimed_for_publication
    try:
        root = Path(state_dir).absolute(); _private(root)
        publication = equivalence_claimed_for_publication(registry,project_id)
        a = publication.authority
        mode = _TEST if a.fixture_only else _ACTUAL
        ref = _llm_json.loads(_read_body(root/"admission_claim.json",2048))
        r = equivalence_source_receipt_from_json(_read_body(root/"source_receipt.json",_RECEIPT_LIMIT))
        _need(r == a.receipt and registry._intake.verify_equivalence_receipt(r) == r.receipt_sha256
              and (expected_source_receipt_sha256 is None or expected_source_receipt_sha256 == r.receipt_sha256)
              and (expected_binding_sha256 is None or expected_binding_sha256 == a.planning_binding_sha256))
        b = load_equivalence_binding(_read_body(root/"planning.json",_CONFIG_LIMIT),
                                    expected_binding_sha256=a.planning_binding_sha256,source=r.source)
        _need(a == _claim(registry,ref,b,r,mode) and ref["claim_id"] == publication.claim_id)
        artifact = _read_body(root/"artifact.json",_ARTIFACT_LIMIT)
        prev = None
        values = {}
        for phase,ledger in (("confirmation",registry._confirmation),("final",registry._final)):
            m = _parse_measurement(_read_body(root/(phase+".json"),_RECEIPT_LIMIT))
            g = _wire_grant({k:getattr(m,k) for k in _GRANT_KEYS},phase,r,prev)
            _verify_measured(m,r,g,a,mode)
            manifest = _check_manifest(artifact,g,r,b)
            if phase == "final": _confirmed(manifest,prev)
            frozen = _frozen(phase,r,manifest,g,a)
            _need(ledger.state(frozen) == LedgerState("committed",m.receipt_sha256), "score_commit")
            values[phase] = prev = m
        return dict(**values,binding=b,source_receipt=r,model_bytes=artifact,manifest=manifest,receipt_sha256=prev.receipt_sha256)
    except Exception:
        raise ActualEquivalenceRejected("equivalence_actual_publication_unverified") from None
