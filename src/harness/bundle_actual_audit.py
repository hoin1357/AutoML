"""Read-only original eight native role wires; confirms the measured and accepted pair.
No source access, transport, enrollment, model fit or score permission is available.
"""
from . import _llm_json
from . import equivalence_actual_controller as ctrl
from .equivalence_actual_audit import _turns, _review_numeric_decisions
from .model_lab.declarative_bundle_actual_frozen import PINS


def verify_committed_bundle_decisions(mailbox,saved,binding):
    from .broker import dot_bundle_native_transport as relay
    from .model_lab.app_bundle_actual_process import _bundle_pins
    try:
        ctrl._need(type(binding) is relay.BundleNativeBinding and saved["binding"] is binding,"source")
        turns=_turns(mailbox,binding,protocol=relay,turn_type=relay.NativeBundleTurn)
        # load_committed_bundle_evaluation replayed the authoritative three
        # metadata-only boxes. Bind the on-disk originals byte-for-byte.
        for name in ("join","outer","inner"):
            ctrl._need(turns[name]==getattr(binding,name+"_wire"),"planning")
        m,r=saved["manifest"],saved["source_receipt"]
        ctrl._need(m["binding_sha256"]==binding.binding_sha256 and m["source_receipt_sha256"]==r.receipt_sha256
                   and all(m[k]==v for k,v in _bundle_pins(binding,r).items())
                   and m["consultation_sha256"]==turns["consultation"].evidence_sha256
                   and m["ontology_sha256"]==turns["ontology"].evidence_sha256,"source")
        parent=turns["inner"].evidence_sha256
        answers,inputs={},{}
        for stage in ("consultation","ontology","search","freeze","prefinal"):
            t=turns[stage]
            if stage in ("consultation","ontology"):
                context=relay._locked_context(binding._doc,binding,stage)
            else:
                payload=_llm_json.loads(_llm_json.loads(t.request_json)["messages"][-1][1])
                schema=(ctrl._search_schema(binding.outer_plan.task) if stage=="search"
                        else ctrl._decision_schema(stage,payload["candidate_id"]))
                ctrl.verify_equivalence_research_packet(stage,payload,schema,binding)
                inputs[stage]=payload
                context=relay._context(stage,payload,schema)
            answers[stage]=relay._replay(t,binding.scope,context,stage,parent)
            parent=t.evidence_sha256
        ctrl._need(all(answers[k]["action"]=="confirm" for k in ("consultation","ontology")),"scope")
        return _review_numeric_decisions(saved,binding,turns,answers,inputs,PINS,"bundle")
    except (OSError,ValueError,TypeError,KeyError,AttributeError,OverflowError,RecursionError):
        raise ValueError("bundle_actual_original_decisions_unverified") from None


# DEV-only publication is a separate append-only terminal commitment, not a
# synthetic Final score or an inference artifact. Only the live controller can
# create it; the reader reconstructs original roles without touching rows.
from dataclasses import asdict, dataclass
from pathlib import Path
import math
import re

from ._artifact_io import json_bytes, sha256
from .equivalence_actual_audit import _fd, _read, _open_private_dir
from .model_lab import app_bundle_actual_process as native
from .model_lab import app_equivalence_actual_process as common
from .model_lab.app_evaluator_process import _write_once
from .model_lab import declarative_bundle_actual_frozen as frozen
from .model_lab.declarative_bundle_actual_custody import (
    bundle_source_receipt_from_json, verify_bundle_receipt, verify_bundle_planning_lineage,
)
from .model_lab.declarative_bundle_actual_registry import bundle_claimed_for_publication
from .model_lab.declarative_bundle_plan import validate_bundle_feature_selection

_DEV_VERSION="native-bundle-development-report.v1"
_NAMES=("metric_id","rule_id","estimator_id","training_objective")
_PIN=re.compile(r"^[a-f0-9]{64}$")


@dataclass(frozen=True,slots=True)
class BundleDevelopmentReportReceipt:
    stage: str
    authority_sha256: str
    source_receipt_sha256: str
    binding_sha256: str
    engine_sha256: str
    measurement_sha256: str
    terminal_role_sha256: str
    confirmation_receipt_sha256: str | None
    action: str="report_dev_results"
    schema_version: str=_DEV_VERSION

    def __post_init__(self):
        ctrl._need(self.schema_version==_DEV_VERSION and self.stage in ("freeze","prefinal")
                   and self.action=="report_dev_results"
                   and all(type(v) is str and _PIN.fullmatch(v) for v in (
                       self.authority_sha256,self.source_receipt_sha256,self.binding_sha256,
                       self.engine_sha256,self.measurement_sha256,self.terminal_role_sha256))
                   and (self.confirmation_receipt_sha256 is None if self.stage=="freeze" else
                        type(self.confirmation_receipt_sha256) is str and _PIN.fullmatch(self.confirmation_receipt_sha256)),
                   "development_receipt")

    @property
    def receipt_sha256(self):
        return sha256(json_bytes(asdict(self)))


def _read_private(root,name,limit):
    with _fd(_open_private_dir(str(root))) as fd:
        return _read(fd,name,limit)


def _read_receipt(root):
    raw=_read_private(root,"development.json",4096)
    receipt=BundleDevelopmentReportReceipt(**_llm_json.loads(raw))
    ctrl._need(json_bytes(asdict(receipt))==raw,"development_receipt")
    return receipt


def _claim_context(root,registry,project_id):
    from .broker.dot_bundle_native_transport import load_bundle_native_binding
    root=Path(root).absolute()
    common._private(root)
    publication=bundle_claimed_for_publication(registry,project_id)
    authority=publication.authority
    mode=common._TEST if authority.fixture_only else common._ACTUAL
    r=bundle_source_receipt_from_json(_read_private(root,"source_receipt.json",common._RECEIPT_LIMIT))
    ctrl._need(r==authority.receipt and verify_bundle_receipt(registry._intake,r)==r.receipt_sha256,"source")
    b=load_bundle_native_binding(_read_private(root,"planning.json",common._CONFIG_LIMIT),
                                expected_binding_sha256=authority.planning_binding_sha256,source=r.source)
    verify_bundle_planning_lineage(r,r.source,b)
    ref=_llm_json.loads(_read_private(root,"admission_claim.json",2048))
    ctrl._need(native._claim(registry,ref,b,r,mode)==authority and ref["claim_id"]==publication.claim_id,"claim")
    return root,b,r,authority,mode


def _source_pins(b,r,turns):
    c=common._commit(r)
    return dict(binding_sha256=b.binding_sha256,source_receipt_sha256=r.receipt_sha256,
        normalized_body_sha256=c.body_sha256,nested_receipt_sha256=c.nested_receipt_sha256,
        source_binding_sha256=b.source_binding_sha256,descriptor_sha256=c.descriptor_sha256,
        outer_plan_sha256=c.outer_plan_sha256,inner_plan_sha256=c.inner_plan_sha256,
        outer_role_evidence_sha256=c.outer_role_evidence_sha256,inner_role_evidence_sha256=c.inner_role_evidence_sha256,
        outer_derivation_sha256=c.outer_derivation_sha256,search_sha256=r.search_sha256,
        search_projection_sha256=c.search_projection_sha256,
        consultation_sha256=turns["consultation"].evidence_sha256,
        ontology_sha256=turns["ontology"].evidence_sha256) | native._bundle_pins(b,r)


def _development_wires(mailbox,b,stage):
    from .broker import dot_bundle_native_transport as relay
    stages=tuple(relay._ROLES)[:7 if stage=="freeze" else 8]
    turns=_turns(mailbox,b,protocol=relay,turn_type=relay.NativeBundleTurn,stages=stages)
    for name in ("join","outer","inner"):
        ctrl._need(turns[name]==getattr(b,name+"_wire"),"planning")
    parent=turns["inner"].evidence_sha256
    answers,inputs={},{}
    for k in stages[3:]:
        t=turns[k]
        if k in ("consultation","ontology"):
            context=relay._locked_context(b._doc,b,k)
        else:
            p=_llm_json.loads(_llm_json.loads(t.request_json)["messages"][-1][1])
            schema=(ctrl._search_schema(b.outer_plan.task) if k=="search" else ctrl._decision_schema(k,p["candidate_id"]))
            ctrl.verify_equivalence_research_packet(k,p,schema,b)
            inputs[k]=p
            context=relay._context(k,p,schema)
        answers[k]=relay._replay(t,b.scope,context,k,parent)
        parent=t.evidence_sha256
    ctrl._need(all(answers[k]["action"]=="confirm" for k in ("consultation","ontology")),"scope")
    return turns,answers,inputs


def _no_score(ledger,db,r):
    # Entire original alias/content inventory, not just one chosen filename.
    keys=tuple(sorted({"id:"+x for x in (r.source.family,*r.source.aliases)}
                     | {"content:"+d for d in r.content_digests}))
    ctrl._need(db.execute("SELECT 1 FROM attempts WHERE family=?",(r.source.family,)).fetchone() is None
               and db.execute(f"SELECT 1 FROM aliases WHERE key IN ({','.join('?' for _ in keys)})",
                              keys).fetchone() is None,"development_already_scored")


def _reconstruct_development(mailbox,root,b,r,authority,mode,record,cdb,fdb,registry):
    """Pure readback of original roles and permitted stage evidence, under ledger locks."""
    ctrl._need(record.authority_sha256==authority.authority_sha256
               and record.binding_sha256==b.binding_sha256 and record.source_receipt_sha256==r.receipt_sha256
               and record.engine_sha256==frozen.engine_sha256(),"development_scope")
    _no_score(registry._final,fdb,r)
    turns,answers,inputs=_development_wires(mailbox,b,record.stage)
    ctrl._need(turns[record.stage].evidence_sha256==record.terminal_role_sha256,"development_decision")
    answer=answers["search"].copy()
    policy=answer.pop("confirmation_policy")
    profile=inputs["search"]["search_profile"]
    scope,spec,objective,rule=frozen.require_numeric(answer,profile)
    frozen.check_policy(policy,objective.metric_id)
    validate_bundle_feature_selection(b.bundle_descriptor,b.join_plan,spec.features,expected_prebody_sha256=b.prebody_sha256)
    ctrl._need(set(spec.features)<=set(b.outer_plan.tuple_cols),"development_features")
    names=dict(metric_id=objective.metric_id,rule_id=rule,estimator_id=spec.estimator_id,training_objective=spec.objective)
    measured=inputs["freeze"]["search"]
    cid=inputs["freeze"]["candidate_id"]
    ctrl._need(profile["row_count"]==measured["search_rows"]==r.nested.search_rows
               and measured["fold_count"]==b.inner_plan.n_splits
               and all(type(measured[k]) is float and math.isfinite(measured[k]) and measured[k]>=0
                       for k in ("candidate_mean_score","baseline_mean_score"))
               and inputs["freeze"]==ctrl._decision_payload("freeze",cid,names,measured,policy),"development_measurement")
    source=_source_pins(b,r,turns)
    choice_pin=sha256(json_bytes(answer))
    measured_pin=sha256(json_bytes(dict(kind="bundle-paired-search-measurement.v1",source=source,
        engine=record.engine_sha256,turn=turns["search"].evidence_sha256,comparison=sha256(json_bytes(measured)),
        choice=choice_pin,policy=sha256(json_bytes(policy)),candidate_id=cid)))
    ctrl._need(measured_pin==record.measurement_sha256,"development_measurement")
    if record.stage=="freeze":
        _no_score(registry._confirmation,cdb,r)
        ctrl._need(ctrl._accept(answers["freeze"],"freeze",cid)=="report"
                   and not any((root/n).exists() for n in ("artifact.json","confirmation.json","final.json")),
                   "development_decision")
    else:
        ctrl._need(ctrl._accept(answers["freeze"],"freeze",cid)=="freeze"
                   and ctrl._accept(answers["prefinal"],"prefinal",cid)=="report"
                   and not (root/"final.json").exists(),"development_decision")
        # Readback existing Confirmation only. Never run it, never expose its
        # scores/model bytes in the DEV-only publication.
        c=native._parse_measurement(_read_private(root,"confirmation.json",common._RECEIPT_LIMIT))
        g=common._wire_grant({k:getattr(c,k) for k in common._GRANT_KEYS},"confirmation",r,None)
        common._verify_measured(c,r,g,authority,mode)
        artifact=_read_private(root,"artifact.json",frozen.MAX_ARTIFACT_BYTES)
        m=native._check_manifest(artifact,g,r,b)
        d=sha256(json_bytes(dict(kind="bundle-decision.v1",stage="freeze",measurement=measured_pin,
                           candidate_id=cid,turn=turns["freeze"].evidence_sha256,action="freeze")))
        ctrl._need(all(m[k]==v for k,v in source.items())
                   and m["choice_sha256"]==choice_pin and m["confirmation_policy"]==policy
                   and m["selection_sha256"]==d and m["measurement_sha256"]==measured_pin
                   and c.receipt_sha256==record.confirmation_receipt_sha256,"development_confirmation")
        permit={k:v for k,v in g.items() if k!="grant_sha256"}
        ctrl._need(c.grant_sha256==sha256(json_bytes(dict(kind="bundle-native-score-permit.v1",grant=permit,decision=d)))
                   and inputs["prefinal"]==ctrl._decision_payload("prefinal",cid,names,ctrl._held(c,"confirmation",m["metric_id"]),policy),
                   "development_confirmation")
        fr=native._frozen("confirmation",r,m,g,authority)
        state=registry._confirmation._read(cdb,fr)
        ctrl._need(state is not None and state[2:]==("committed",c.receipt_sha256),"development_confirmation")
    return dict(status="reported",action="report_dev_results",role_action="report",stage=record.stage,
                source_binding_sha256=b.source_binding_sha256,planning_sha256=b.scope.planning_sha256,
                receipt_sha256=record.receipt_sha256,fixture_only=authority.fixture_only,
                binding=b,feature_cols=list(spec.features),search=measured,**measured,**names)


def commit_bundle_development_report(controller,stage):
    """One original live report action. Commit immutable receipt and registry pin.

    No new model fit, holdout read, score reservation or capability. A lost
    publication remains recoverable only if both receipt and original pin exist.
    """
    from .bundle_actual_controller import ActualBundleController
    ctrl._need(type(controller) is ActualBundleController and stage in ("freeze","prefinal"),"development_writer")
    c=controller; c._guard()
    e,b=c._evaluator,c._binding
    # The report answer deliberately TERMINATES the relay; requesting its
    # live source/scoring binding again is forbidden. Verify the settled
    # prefix and previously computed measurement, not a new grant.
    ctrl._need(c._spent and c._armed is None and c._relay._terminal
               and c._relay._binding is b and c._relay.calls_consumed==(7 if stage=="freeze" else 8)
               and e.verify_returned_release(c._release)==c._commit
               and e._state==("confirmation" if stage=="freeze" else "final")
               and stage in c._turns and c._engine==frozen.engine_sha256(),"development_writer")
    turn=c._turns[stage]
    for name,t in c._turns.items():
        ctrl._need(c._relay.turn_evidence(t,name) is t,"development_writer")
    ctrl._need(c._relay.turn_evidence(turn,stage) is turn and ctrl._accept(turn.answer,stage,c._cid)=="report",
               "development_decision")
    previous=None if stage=="freeze" else e.verify_measurement(c._confirmation).receipt_sha256
    record=BundleDevelopmentReportReceipt(stage,e._claim.authority_sha256,c._release.source_receipt.receipt_sha256,
            b.binding_sha256,c._engine,c._measurement_pin,turn.evidence_sha256,previous)
    registry,project_id=e._registry,e._claim.project_id
    root,b,r,a,mode=_claim_context(e.state_dir,registry,project_id)
    mailbox=c._relay._mailbox
    ctrl._need(a==e._claim and r==c._release.source_receipt and b==c._binding,"development_writer")
    with registry._transaction(True) as db,registry._confirmation._transaction(False) as cdb,registry._final._transaction(False) as fdb:
        verified=_reconstruct_development(mailbox,root,b,r,a,mode,record,cdb,fdb,registry)
        original_choice=c._turns["search"].answer.copy()
        original_policy=original_choice.pop("confirmation_policy")
        ctrl._need(json_bytes(verified["search"])==c._scores and json_bytes(original_choice)==c._choice
                   and json_bytes(original_policy)==c._policy and all(verified[k]==c._names[k] for k in _NAMES),
                   "development_measurement")
        ctrl._need(db.execute("SELECT 1 FROM bundle15_development WHERE project_id=?",(project_id,)).fetchone() is None,
                   "development_spent")
        c._guard()
        _write_once(root/"development.json",json_bytes(asdict(record)))
        db.execute("INSERT INTO bundle15_development(project_id,receipt_sha256) VALUES (?,?)",(project_id,record.receipt_sha256))
    return load_bundle_development_report(mailbox,root,registry,project_id=project_id)


def load_bundle_development_report(mailbox,evaluator_dir,registry,*,project_id):
    """Verify a pinned terminal DEV report; never reopen source, fit, predict or score."""
    import sqlite3
    try:
        root,b,r,a,mode=_claim_context(evaluator_dir,registry,project_id)
        record=_read_receipt(root)
        with registry._transaction(False) as db,registry._confirmation._transaction(False) as cdb,registry._final._transaction(False) as fdb:
            ctrl._need(db.execute("SELECT receipt_sha256 FROM bundle15_development WHERE project_id=?",(project_id,)).fetchone()
                       ==(record.receipt_sha256,),"development_receipt")
            return _reconstruct_development(mailbox,root,b,r,a,mode,record,cdb,fdb,registry)
    except (OSError,ValueError,TypeError,KeyError,AttributeError,OverflowError,RecursionError,sqlite3.Error):
        raise ValueError("bundle_actual_development_report_unverified") from None
