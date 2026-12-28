"""Invented archive source-only custody and independent chronological boundaries.

No publisher GET, real artifacts, credentials, or existing durable stores are
used. Actual-mode fetch ordering is checked with a bounded local fake fetch
inside the private evaluator intake function.
"""
from dataclasses import replace, asdict
from datetime import date,timedelta
import csv
import io
import json
from threading import Thread
from time import monotonic,sleep

import pytest

from harness._artifact_io import sha256,json_bytes,write_atomic_bytes
from harness.contracts.common import canonical_sha256
from harness.evaluator_failure import EvaluatorProcessFailure
from harness.model_lab import app_archive_evaluator_process as process
from harness.model_lab.declarative_archive_plan import ArchiveChronologyPlan,ArchivePublisherDescriptor
from harness.model_lab.declarative_archive_contracts import ArchivePlanningAuthority
from harness.model_lab.declarative_archive_source import ArchivePartitionRejected,materialize_archive_partitions,validate_archive_judge_population
from harness.model_lab.declarative_source_intake import NormalizationPlan,normalize_development_csv
from harness.source_intake_reservation import ApprovedSource
from test_app_evaluator_process import provision

GOAL="Retrospective regression of an archived same-period measured outcome, not a future forecast."
MODEL="gpt-6.2-astra"
EFFORT="ultra"

def day(i):
    return (date(2031,1,1)+timedelta(days=i)).isoformat()

def descriptor_plan(clock_format="iso-day"):
    period_type="timestamp" if clock_format=="local-timestamp-calendar-day" else "date"
    grain=["period"] if period_type=="timestamp" else ["period","hour"]
    cols=[("period",period_type,"clock"),("hour","integer","key"),("a","number","input"),
          ("b","number","input"),("observed","number","outcome")]
    descriptor=ArchivePublisherDescriptor.model_validate({
        "schema_version":"archive-publisher-descriptor.v1","table_id":"input",
        "columns":[dict(name=n,data_type=t,role=r,unit=None) for n,t,r in cols],
        "clock_format":clock_format,"observation_coverage":{"start":day(0),"end":day(60)},
        "documented_observation_dates":[{"observation_date_col":"period","description":"Invented day of archived measurement."}],
        "documented_grain_keys":[grain],
        "observation_description":"Invented twice-daily observations.",
        "documented_row_grain":{"kind":"separate_observation_rows_documented","description":"Invented distinct observations within each day."},
        "documented_feature_semantics":[{"feature_col":name,"relationship":"same_period_measured",
            "description":"Invented same period independent measurement."} for name in ("a","b")]})
    plan=ArchiveChronologyPlan.model_validate({
        "schema_version":"archive-chronology-plan.v1","task":"regression","target_col":"observed",
        "feature_cols":["a","b"],"grain_columns":grain,"row_grain_table":None,
        "observation_date_col":"period","clock_format":clock_format,
        "search_windows":[dict(fold_id="fold-1",train_cutoff=day(15),validation_start=day(17),validation_end=day(21)),
            dict(fold_id="fold-2",train_cutoff=day(25),validation_start=day(27),validation_end=day(31))],
        "freeze_cutoff":day(35),"confirmation_start":day(38),"confirmation_end":day(44),
        "final_start":day(50),"final_end":day(60),"claim_scope":"retrospective_same_period_archive",
        "method":{"schema_version":"temporal-research-method.v1","metric_id":"mae","comparison_rule_id":None,
                  "criterion_mode":"absolute","max_score":100.0,"min_gain":None,"seed":42},
        "rationale":"Use expanding earlier observation dates and later disjoint retrospective assessment."})
    return descriptor,plan


def _printed(i,h,clock_format):
    iso=day(i)
    if clock_format=="dmy-slash-day":
        return date.fromisoformat(iso).strftime("%d/%m/%Y")
    if clock_format=="local-timestamp-calendar-day":
        return f"{iso} {h:02d}:00:00"
    return iso


def fixture(*,change=None,actual=False,clock_format="iso-day",interleaved=False):
    descriptor,plan=descriptor_plan(clock_format)
    rows=[]
    # Deliberately unsorted; optional global interleave places observations
    # of each shared day far apart, across original source ordinals.
    order=((i,h) for h in (0,12) for i in reversed(range(60))) if interleaved else (
        (i,h) for i in reversed(range(60)) for h in (0,12))
    for i,h in order:
        row=[_printed(i,h,clock_format),str(h),str(i),str(h),str(2*i+h)]
        if change:
            row=change(i,h,row)
        rows.append(row)
    stream=io.StringIO(newline="")
    writer=csv.writer(stream,lineterminator="\n")
    cols=tuple(c.name for c in descriptor.columns)
    writer.writerow(cols);writer.writerows(rows)
    raw=stream.getvalue().encode()
    # Publisher metadata with no precise count still permits mechanically
    # bounded complete body; actual count is committed, not guessed.
    normalization=NormalizationPlan("csv_header",cols,expected_rows=None)
    prefix="" if actual else "synthetic:"
    source=ApprovedSource(prefix+"invented-archive",prefix+"edition",(prefix+"alias",),
        "https://example.invalid/one-invented-archive.csv",descriptor.descriptor_sha256,normalization.digest)
    return source,normalization,descriptor,plan,raw


def population_dates(raw):
    return {r["period"] for r in csv.DictReader(io.StringIO(raw.decode()))}


def parts_for(change=None,**fixture_options):
    _,norm,descriptor,plan,raw=fixture(change=change,**fixture_options)
    normalized=normalize_development_csv(raw,norm)
    return descriptor,plan,materialize_archive_partitions(normalized,plan,descriptor,
        expected_source_sha256=sha256(normalized),expected_plan_sha256=plan.plan_sha256,
        descriptor_sha256=descriptor.descriptor_sha256,role_evidence_sha256=sha256(b"invented-role"))


@pytest.mark.parametrize("fmt",["iso-day","dmy-slash-day","local-timestamp-calendar-day"])
@pytest.mark.parametrize("fault,expected",[
    ("wrong_grammar","date_format_invalid"),("before_start","date_coverage_invalid"),
    ("exclusive_end","date_coverage_invalid")])
def test_invented_archive_date_failure_distinguishes_grammar_from_coverage(fmt,fault,expected):
    # Another supported grammar is not permission to reinterpret the row.
    # Coverage means publisher-declared coverage, not a gap between folds.
    physical=(_printed(55,12,"iso-day" if fmt!="iso-day" else "dmy-slash-day")
              if fault=="wrong_grammar" else _printed(-1 if fault=="before_start" else 60,12,fmt))
    def change(i,h,row):
        if i==55 and h==12:row[0]=physical
        return row
    with pytest.raises(ArchivePartitionRejected) as caught:
        parts_for(change,clock_format=fmt)
    assert caught.value.category==expected and physical not in str(caught.value)


def test_archive_partition_tied_dates_unsorted_global_ordinals_exact_union():
    descriptor,plan,p=parts_for()
    expected_search={day(i) for i in (*range(25),*range(27,31))}
    assert population_dates(p.frozen_search_csv)==expected_search
    assert all(sum(1 for r in csv.DictReader(io.StringIO(p.frozen_search_csv.decode())) if r["period"]==d)==2
               for d in expected_search)
    assert population_dates(p.confirmation_csv)=={day(i) for i in range(38,44)}
    assert population_dates(p.holdout_csv)=={day(i) for i in range(50,60)}
    assert p.receipt.full_source.rows==120 and p.receipt.full_development.rows==100
    assert p.receipt.frozen_search.rows==58 and p.receipt.confirmation.rows==12 and p.receipt.excluded.rows==30
    assert p.receipt.final.rows==20
    assert p.frozen_search_indices[0]>=58 # original full source ordinals, not local, not date sorting
    assert p.derivation.full_normalized_sha256==p.receipt.full_source.csv_sha256
    validate_archive_judge_population(p.holdout_csv,plan,descriptor,p.receipt.final,phase="final")
    validate_archive_judge_population(p.confirmation_csv,plan,descriptor,p.receipt.confirmation,phase="confirmation")


@pytest.mark.parametrize("change",[
    lambda i,h,row: [row[0],"00",*row[2:]] if i==58 and h==12 else row,
    lambda i,h,row: ["2031-1-2",*row[1:]] if i==58 else row,
    lambda i,h,row: [day(60),*row[1:]] if i==58 else row,
    lambda i,h,row: [*row[:2],"nan",*row[3:]] if i==12 else row,
])
def test_archive_invalid_date_duplicate_semantic_numeric_grain_or_search_value(change):
    with pytest.raises(ValueError):
        parts_for(change)


def test_archive_excluded_numeric_uninspected_and_late_held_numeric_only_judge():
    descriptor,plan,p=parts_for(lambda i,h,row: [*row[:-1],"unavailable"] if i in (35,55) else row)
    assert b"unavailable" not in p.frozen_search_csv
    assert b"unavailable" in p.holdout_csv
    with pytest.raises(ValueError):
        validate_archive_judge_population(p.holdout_csv,plan,descriptor,p.receipt.final,phase="final")


def _case(tmp_path,*,actual=False,change=None,named_baseline=False,max_calls=12,
          clock_format="iso-day",interleaved=False):
    from harness.broker.dot_archive_planning_transport import DotArchivePlanningTransport
    source,normalization,descriptor,plan,raw=fixture(actual=actual,change=change,clock_format=clock_format,interleaved=interleaved)
    if named_baseline:
        method={**plan.method.model_dump(mode="json"),"comparison_rule_id":"constant_mean"}
        plan=ArchiveChronologyPlan.model_validate({**plan.model_dump(mode="json"),"method":method})
    planning=ArchivePlanningAuthority(source.binding_sha256,descriptor.descriptor_sha256,
        canonical_sha256(GOAL),sha256(b"invented approved archive scope"),MODEL,EFFORT,max_calls,120,32768,not actual)
    mailbox=tmp_path/"planning"
    relay=DotArchivePlanningTransport(mailbox,descriptor=descriptor,accepted_goal=GOAL,
        archive_planning_authority_sha256=planning.planning_authority_sha256,model=MODEL,reasoning_effort=EFFORT,
        max_calls=planning.max_calls,max_seconds=planning.max_seconds,max_response_bytes=planning.max_response_bytes,
        reserve_calls=6)
    results,errors,seen=[],[],[]
    def run():
        try:results.append(relay.run())
        except BaseException as error:errors.append(error)
    thread=Thread(target=run,daemon=True);thread.start()
    deadline=monotonic()+12
    while thread.is_alive() and monotonic()<deadline:
        for path in mailbox.glob("*/request.json"):
            if path in seen:continue
            request=json.loads(path.read_bytes())
            assert request["schema_name"]=="ArchiveAdmissionProposal"
            assert "example.invalid" not in request["agent_message"]
            answer={"action":"propose","plan":plan.model_dump(mode="json"),"reason":"Invented documentary retrospective plan."}
            write_atomic_bytes(path.parent/"response.json",json_bytes({"request_id":request["request_id"],
                "request_sha256":request["request_sha256"],"raw_response":json.dumps(answer)}))
            seen.append(path)
        sleep(.01)
    thread.join(2)
    assert not thread.is_alive()
    if errors:raise errors[0]
    result=results[0]
    assert len(seen)==1
    deadline=relay.deadline_monotonic
    path=seen[0].parent
    if result.ready_for_admission_review:
        evidence=result.evidence
    else:
        # Planning now also rejects a named-comparator call-budget deficit.
        # Deliberately bypass that one host gate in this *invented* test
        # to independently prove the child rejects the exact settled wire
        # before any source reservation.
        assert named_baseline and max_calls==7 and result.status=="research_budget_exhausted"
        from harness.model_lab.declarative_archive_plan import verify_archive_admission_evidence
        evidence=verify_archive_admission_evidence(descriptor=descriptor,accepted_goal=GOAL,
            attempt_ordinal=1,previous_validation_error=None,expected_planning_authority_sha256=planning.planning_authority_sha256,
            expected_model=MODEL,expected_effort=EFFORT,**{name:(path/file).read_bytes() for name,file in (
                ("request_json","request.json"),("response_json","response.json"),("diagnostic_json","diagnostic.json"))})
    return dict(source=source,normalization=normalization,descriptor=descriptor,planning=planning,
        expected_planning_authority_sha256=planning.planning_authority_sha256,expected_plan_sha256=plan.plan_sha256,
        expected_role_evidence_sha256=evidence.role_evidence_sha256,accepted_goal=GOAL,previous_validation_error=None,
        request_json=(path/"request.json").read_bytes(),response_json=(path/"response.json").read_bytes(),
        diagnostic_json=(path/"diagnostic.json").read_bytes(),observed_admission_calls=result.calls_consumed,
        observed_admission_elapsed_seconds=planning.max_seconds-(deadline-monotonic()),
        planning_deadline_monotonic=deadline,approved_publisher_host="example.invalid"),plan,raw


def pins(case):
    return {"plan_sha256":case["expected_plan_sha256"],"role_evidence_sha256":case["expected_role_evidence_sha256"]}


def test_archive_child_fixture_reserve_before_body_search_only_and_no_retry(tmp_path,monkeypatch):
    pytest.importorskip("cryptography")
    root,registry,intake,_,_=provision(tmp_path)
    case,plan,raw=_case(tmp_path)
    original=process._send
    observed=[]
    def guarded(pipe,message):
        if message.get("kind")=="archive_fixture":
            assert intake.state_combined(case["source"],**pins(case)).status=="reserved"
            observed.append(message["kind"])
        return original(pipe,message)
    monkeypatch.setattr(process,"_send",guarded)
    with process.ArchiveAppEvaluatorProcess(root/"fixture",registry) as child:
        result=child.acquire_fixture(fixture_bytes=raw,**case)
        assert observed==["archive_fixture"]
        assert result.source_receipt.intake_receipt==intake.state_combined(case["source"],**pins(case)).receipt
        assert result.source_receipt.raw_sha256==sha256(raw)
        assert result.dev_receipt.full_source.rows==120
        assert set(vars(result))=={"metadata","source_receipt","folds","frozen_search_indices","frozen_search_csv"}
        assert not any(d>=day(38) for d in population_dates(result.frozen_search_csv))
        assert result.search_release.dev_receipt==result.dev_receipt
        assert not hasattr(process.ArchiveEvaluatorWorkerClient,"acquire")
        assert not (root/"fixture"/"confirmation.csv").exists()
        assert not (root/"fixture"/"final.json").exists()
        with pytest.raises(ValueError):
            child.acquire_fixture(fixture_bytes=raw,**case)
    with process.ArchiveAppEvaluatorProcess(root/"replacement",registry) as child:
        with pytest.raises(EvaluatorProcessFailure):
            child.acquire_fixture(fixture_bytes=raw,**case)
    assert observed==["archive_fixture"]


def test_archive_prebody_invalid_wire_and_mode_never_consume(tmp_path,monkeypatch):
    pytest.importorskip("cryptography")
    root,registry,intake,_,_=provision(tmp_path)
    case,plan,raw=_case(tmp_path)
    doc=json.loads(case["diagnostic_json"]);doc["provider_verified"]=True
    case["diagnostic_json"]=json_bytes(doc)
    original=process._send
    def guarded(pipe,message):
        assert message.get("kind")!="archive_fixture"
        return original(pipe,message)
    monkeypatch.setattr(process,"_send",guarded)
    with process.ArchiveAppEvaluatorProcess(root/"fixture",registry) as child:
        with pytest.raises(ValueError):child.acquire(**case)
        with pytest.raises(EvaluatorProcessFailure) as failure:child.acquire_fixture(fixture_bytes=raw,**case)
        assert failure.value.error_code=="archive_acquire_metadata_rejected"
        assert failure.value.ledger_status=="unattempted"
        assert failure.value.failure_receipt_recorded
        record=json.loads((root/"fixture"/"acquisition.failure.json").read_bytes())
        assert record["reserve_call_invoked"] is False and record["retry_permitted"] is False
    with process.ArchiveAppEvaluatorProcess(root/"actual",registry,fixture_only=False) as child:
        with pytest.raises(ValueError):child.acquire_fixture(fixture_bytes=raw,**case)
        with pytest.raises(ValueError):child.acquire(**case) # synthetic identity in actual mode
    assert intake.state_combined(case["source"],**pins(case)).status=="unattempted"


@pytest.mark.parametrize("clock_format",["iso-day","dmy-slash-day","local-timestamp-calendar-day"])
def test_archive_actual_reserved_fetch_order_invented_fake_no_network(tmp_path,monkeypatch,clock_format):
    pytest.importorskip("cryptography")
    root,registry,intake,_,_=provision(tmp_path)
    case,plan,raw=_case(tmp_path,actual=True,clock_format=clock_format,interleaved=True)
    destination=root/"actual-fake";destination.mkdir(mode=0o700)
    command={**case,"source":asdict(case["source"]),"normalization":asdict(case["normalization"]),
        "descriptor":case["descriptor"].model_dump(mode="json"),"planning":asdict(case["planning"]),
        **{name:process._encode(case[name]) for name in ("request_json","response_json","diagnostic_json")}}
    command=json.loads(json_bytes(command)) # same canonical RPC JSON shape
    # Call the real acquire function with invented fake publisher transport.
    # No actual GET, source access, or live executor activation.
    observed=[]
    def fake(locator,*,deadline_monotonic):
        assert locator==case["source"].locator
        assert intake.state_combined(case["source"],**pins(case)).status=="reserved"
        observed.append(locator)
        return raw,locator
    monkeypatch.setattr(process,"_fetch_exact",fake)
    def send(pipe,value):
        assert value.get("status")=="ok"
        assert intake.state_combined(case["source"],**pins(case)).status=="committed"
    monkeypatch.setattr(process,"_send",send)
    result=process._acquire_in_child(None,destination,intake,b"x"*32,command,False)
    assert len(observed)==1 and result[5].receipt_sha256
    with pytest.raises(EvaluatorProcessFailure) as failure:
        process._acquire_in_child(None,destination,intake,b"x"*32,command,False)
    assert failure.value.error_code=="archive_acquire_reservation_failed"
    assert failure.value.ledger_status=="committed"
    assert len(observed)==1


def test_archive_bad_body_after_reserve_spent_no_search_release(tmp_path,monkeypatch):
    pytest.importorskip("cryptography")
    root,registry,intake,_,_=provision(tmp_path)
    case,_,raw=_case(tmp_path,change=lambda i,h,row:[row[0],"0.0",*row[2:]] if i==58 and h==12 else row)
    with process.ArchiveAppEvaluatorProcess(root/"duplicate",registry) as child:
        with pytest.raises(EvaluatorProcessFailure):
            child.acquire_fixture(fixture_bytes=raw,**case)
    assert intake.state_combined(case["source"],**pins(case)).status=="closed_without_receipt"
    assert not (root/"duplicate"/"source_receipt.json").exists()
    assert not (root/"duplicate"/"source.sealed").exists()
    original=process._send
    def guarded(pipe,value):
        assert value.get("kind")!="archive_fixture"
        return original(pipe,value)
    monkeypatch.setattr(process,"_send",guarded)
    with process.ArchiveAppEvaluatorProcess(root/"duplicate-replay",registry) as child:
        with pytest.raises(EvaluatorProcessFailure):
            child.acquire_fixture(fixture_bytes=raw,**case)
    assert intake.state_combined(case["source"],**pins(case)).status=="closed_without_receipt"


def test_archive_frozen_binding_uses_whole_normalized_source_not_early_slice():
    from types import SimpleNamespace
    from harness.model_lab.declarative_archive_contracts import ArchiveFrozenTrainingBinding, verify_archive_training_binding
    _,plan,p=parts_for()
    r=p.receipt
    authority=SimpleNamespace(dev_receipt=r,authority_sha256=sha256(b"invented authority"))
    experiment=sha256(b"invented exact experiment")
    candidate="archive-candidate-"+canonical_sha256({
        "measurement_kind":"model","plan_sha256":plan.plan_sha256,"method_sha256":plan.method.method_sha256,
        "dev_receipt_sha256":r.receipt_sha256,"experiment_sha256":experiment})[:24]
    binding=ArchiveFrozenTrainingBinding(source_sha256=r.full_source.csv_sha256,
        training_sha256=r.frozen_search.csv_sha256,training_membership_sha256=r.frozen_search.membership_sha256,
        training_rows=r.frozen_search.rows,plan_sha256=r.plan_sha256,descriptor_sha256=r.descriptor_sha256,
        role_evidence_sha256=r.role_evidence_sha256,dev_receipt_sha256=r.receipt_sha256,
        authority_sha256=authority.authority_sha256,method_sha256=plan.method.method_sha256,
        search_evidence_sha256=sha256(b"search"),engine_sha256=sha256(b"engine"),experiment_sha256=experiment,
        measurement_sha256=sha256(b"measurement"),freeze_choice_sha256=sha256(b"choice"),candidate_id=candidate,
        baseline_id=None,artifact_kind="candidate")
    kwargs=dict(dev_receipt=r,plan=plan,expected_authority_sha256=authority.authority_sha256,
        expected_method_sha256=plan.method.method_sha256,expected_search_evidence_sha256=binding.search_evidence_sha256,
        expected_experiment_sha256=experiment,expected_measurement_sha256=binding.measurement_sha256,
        expected_freeze_choice_sha256=binding.freeze_choice_sha256,expected_engine_sha256=binding.engine_sha256,
        candidate_id=candidate,baseline_id=None,artifact_kind="candidate")
    assert verify_archive_training_binding(binding,**kwargs)==binding.binding_sha256
    process._validate_training_binding(binding,authority,plan.method,kind="candidate")
    wrong=replace(binding,source_sha256=r.development_sha256)
    with pytest.raises(ValueError):
        verify_archive_training_binding(wrong,**kwargs)
    with pytest.raises(ValueError):
        process._validate_training_binding(wrong,authority,plan.method,kind="candidate")


@pytest.mark.parametrize("named_baseline,max_calls,reserved",[(False,7,True),(True,7,False),(True,8,True)])
def test_archive_prebody_call_budget_matches_explicit_comparator(tmp_path,monkeypatch,named_baseline,max_calls,reserved):
    pytest.importorskip("cryptography")
    root,registry,intake,_,_=provision(tmp_path)
    case,_,raw=_case(tmp_path,named_baseline=named_baseline,max_calls=max_calls)
    original=process._send
    sent=[]
    def guarded(pipe,value):
        if value.get("kind")=="archive_fixture":
            assert reserved and intake.state_combined(case["source"],**pins(case)).status=="reserved"
            sent.append(True)
        return original(pipe,value)
    monkeypatch.setattr(process,"_send",guarded)
    with process.ArchiveAppEvaluatorProcess(root/"budget",registry) as child:
        if reserved:
            assert child.acquire_fixture(fixture_bytes=raw,**case).dev_receipt
        else:
            with pytest.raises(EvaluatorProcessFailure):
                child.acquire_fixture(fixture_bytes=raw,**case)
    assert bool(sent) is reserved
    assert intake.state_combined(case["source"],**pins(case)).status==("committed" if reserved else "unattempted")


def test_archive_scope_evidence_commitment_binds_exact_phase_receipts():
    from types import SimpleNamespace
    consultation=SimpleNamespace(role_evidence_sha256=sha256(b"invented consultation receipt"))
    ontology=SimpleNamespace(role_evidence_sha256=sha256(b"invented ontology receipt"))
    evidence={"consultation":consultation,"ontology":ontology}
    expected=canonical_sha256({"schema_version":"archive-scope-evidence.v1",
        "consultation_evidence_sha256":consultation.role_evidence_sha256,
        "ontology_evidence_sha256":ontology.role_evidence_sha256})
    assert process._scope_evidence_sha256(evidence)==expected
    assert process._scope_evidence_sha256({"consultation":ontology,"ontology":consultation})!=expected
    assert process._scope_evidence_sha256({**evidence,"ontology":SimpleNamespace(
        role_evidence_sha256=sha256(b"different ontology receipt"))})!=expected



def _assert_exact_ordered_groups(raw,indices,snapshot,expected_dates,clock_format):
    from harness.model_lab.declarative_archive_plan import parse_archive_observation_day
    whole=list(csv.DictReader(io.StringIO(raw.decode())))
    rows=list(csv.DictReader(io.StringIO(snapshot.decode())))
    assert rows==[whole[i] for i in indices]
    dates=[parse_archive_observation_day(r["period"],clock_format).isoformat() for r in rows]
    assert set(dates)==expected_dates
    assert all(dates.count(d)==2 for d in expected_dates)


@pytest.mark.parametrize("clock_format",["iso-day","dmy-slash-day","local-timestamp-calendar-day"])
def test_archive_declared_date_formats_atomic_interleaved_groups_exact_values(clock_format):
    _,_,_,_,raw=fixture(clock_format=clock_format,interleaved=True)
    descriptor,plan,p=parts_for(clock_format=clock_format,interleaved=True)
    assert p.receipt.clock_format==clock_format
    assert p.receipt.final_start==day(50) and p.receipt.final_end==day(60)
    assert p.receipt.full_source.rows==120 and p.receipt.full_development.rows==100
    assert p.receipt.frozen_search.rows==58 and p.receipt.confirmation.rows==12 and p.receipt.final.rows==20
    expected={day(i) for i in (*range(25),*range(27,31))}
    _assert_exact_ordered_groups(raw,p.frozen_search_indices,p.frozen_search_csv,expected,clock_format)
    for f,w in zip(p.folds,plan.search_windows,strict=True):
        exact_train={day(i) for i in range(60) if day(i)<w.train_cutoff}
        exact_val={day(i) for i in range(60) if w.validation_start<=day(i)<w.validation_end}
        _assert_exact_ordered_groups(raw,f.training_indices,f.training_csv,exact_train,clock_format)
        _assert_exact_ordered_groups(raw,f.validation_indices,f.validation_csv,exact_val,clock_format)
    validate_archive_judge_population(p.confirmation_csv,plan,descriptor,p.receipt.confirmation,phase="confirmation")
    validate_archive_judge_population(p.holdout_csv,plan,descriptor,p.receipt.final,phase="final")
    assert p.receipt.frozen_search.membership_sha256==canonical_sha256(list(p.frozen_search_indices))
    if clock_format=="local-timestamp-calendar-day":
        assert b"2031-01-01 00:00:00" in p.frozen_search_csv and b"2031-01-01 12:00:00" in p.frozen_search_csv
    elif clock_format=="dmy-slash-day":
        assert b"02/01/2031" in p.frozen_search_csv


@pytest.mark.parametrize("clock_format,bad_value",[
    ("dmy-slash-day","2031-02-01"),
    ("dmy-slash-day","1/02/2031"),
    ("dmy-slash-day","02/30/2031"),
    ("dmy-slash-day"," 01/02/2031"),
    ("local-timestamp-calendar-day","2031-02-01T00:00:00"),
    ("local-timestamp-calendar-day","2031-02-01 00:00:00Z"),
    ("local-timestamp-calendar-day","2031-02-01 00:00:00+00:00"),
    ("local-timestamp-calendar-day","2031-02-01 00:00:00.1"),
    ("local-timestamp-calendar-day","2031-02-01 24:00:00"),
    ("local-timestamp-calendar-day","2031-02-30 00:00:00"),
])
def test_archive_declared_date_format_rejects_malformed_or_other_format(clock_format,bad_value):
    # Deliberately a held observation to confirm the mechanical intake
    # cannot unknowingly partition a malformed date.
    with pytest.raises(ValueError):
        parts_for(lambda i,h,row:[bad_value,*row[1:]] if i==58 and h==12 else row,
            clock_format=clock_format,interleaved=True)


def test_archive_duplicate_timestamp_not_same_day_is_grain_overlap():
    fmt="local-timestamp-calendar-day"
    # Two rows on same day are allowed; exact duplicate physical timestamp
    # fails even with different other numeric fields, across interleaved rows.
    with pytest.raises(ValueError,match="grain overlaps"):
        parts_for(lambda i,h,row:[_printed(i,0,fmt),*row[1:]] if i==58 and h==12 else row,
            clock_format=fmt,interleaved=True)


@pytest.mark.parametrize("clock_format",["dmy-slash-day","local-timestamp-calendar-day"])
def test_archive_new_date_format_child_reserves_before_body_and_never_releases_later_rows(tmp_path,monkeypatch,clock_format):
    from harness.model_lab.declarative_archive_plan import parse_archive_observation_day
    root,registry,intake,_,_=provision(tmp_path)
    case,plan,raw=_case(tmp_path,clock_format=clock_format,interleaved=True)
    original=process._send
    sends=[]
    def guarded(pipe,message):
        if message.get("kind")=="archive_fixture":
            assert intake.state_combined(case["source"],**pins(case)).status=="reserved"
            sends.append(True)
        return original(pipe,message)
    monkeypatch.setattr(process,"_send",guarded)
    with process.ArchiveAppEvaluatorProcess(root/"format",registry) as child:
        admitted=child.acquire_fixture(fixture_bytes=raw,**case)
        assert sends==[True]
        low=admitted.dev_receipt
        assert low.clock_format==clock_format and low.full_source.rows==120
        expected={day(i) for i in (*range(25),*range(27,31))}
        _assert_exact_ordered_groups(raw,admitted.frozen_search_indices,admitted.frozen_search_csv,expected,clock_format)
        assert all(parse_archive_observation_day(r["period"],clock_format).isoformat()<day(38)
            for r in csv.DictReader(io.StringIO(admitted.frozen_search_csv.decode())))
        assert intake.state_combined(case["source"],**pins(case)).status=="committed"
        assert admitted.source_receipt.raw_sha256==sha256(raw)
        assert not (root/"format"/"confirmation.json").exists()
    with process.ArchiveAppEvaluatorProcess(root/"format-replay",registry) as child:
        with pytest.raises(EvaluatorProcessFailure):
            child.acquire_fixture(fixture_bytes=raw,**case)
    assert sends==[True]


def test_archive_duplicate_timestamp_after_acquisition_reservation_is_spent(tmp_path,monkeypatch):
    root,registry,intake,_,_=provision(tmp_path)
    fmt="local-timestamp-calendar-day"
    case,plan,raw=_case(tmp_path,clock_format=fmt,interleaved=True,
        change=lambda i,h,row:[_printed(i,0,fmt),*row[1:]] if i==58 and h==12 else row)
    with process.ArchiveAppEvaluatorProcess(root/"duplicate-ts",registry) as child:
        with pytest.raises(EvaluatorProcessFailure):
            child.acquire_fixture(fixture_bytes=raw,**case)
    assert intake.state_combined(case["source"],**pins(case)).status=="closed_without_receipt"
    assert not (root/"duplicate-ts"/"source.sealed").exists()
    original=process._send
    def guarded(pipe,message):
        assert message.get("kind")!="archive_fixture"
        return original(pipe,message)
    monkeypatch.setattr(process,"_send",guarded)
    with process.ArchiveAppEvaluatorProcess(root/"duplicate-ts-replay",registry) as child:
        with pytest.raises(EvaluatorProcessFailure):
            child.acquire_fixture(fixture_bytes=raw,**case)


def _invented_command(case):
    from harness.model_lab.declarative_source_intake import normalization_plan_document
    return json.loads(json_bytes({**case,"source":asdict(case["source"]),
        "normalization":normalization_plan_document(case["normalization"]),
        "descriptor":case["descriptor"].model_dump(mode="json"),"planning":asdict(case["planning"]),
        **{name:process._encode(case[name]) for name in ("request_json","response_json","diagnostic_json")}}))


def _assert_acquisition_failure(error,destination,code,status,*,fixture_only,canary="PRIVATE-INVENTED-CANARY"):
    assert type(error) is EvaluatorProcessFailure
    assert (error.stage,error.error_code,error.ledger_status,error.failure_receipt_recorded)==("acquire",code,status,True)
    assert error.envelope()["retry_permitted"] is False
    assert canary not in str(error) and canary not in json.dumps(error.envelope())
    raw=(destination/"acquisition.failure.json").read_bytes()
    assert len(raw)<4096 and canary.encode() not in raw and b"example.invalid" not in raw
    record=json.loads(raw)
    assert record["phase"]=="acquire" and record["error_code"]==code
    assert record["fixture_only"] is fixture_only and record["retry_permitted"] is False
    return record


def test_legacy_ambiguous_date_failure_stays_ambiguous_without_reacquisition(tmp_path):
    # Simulate an old, already-spent failure receipt. No source, plan, or
    # original row is available or necessary for read-only recovery.
    legacy={"schema_version":"archive-source-acquisition-failure.v1","phase":"acquire",
        "error_code":"archive_acquire_date_invalid","ledger_status":"closed_without_receipt",
        "fixture_only":True,"reserve_call_invoked":True,"retry_permitted":False}
    path=tmp_path/"acquisition.failure.json"
    process._write_once(path,json_bytes(legacy))
    assert process._read_acquisition_failure(tmp_path,True)==legacy
    assert path.read_bytes()==json_bytes(legacy)


@pytest.mark.parametrize("kind,code",[
    ("http","archive_acquire_fetch_http"),("timeout","archive_acquire_fetch_timeout"),
    ("transport","archive_acquire_fetch_transport"),("contract","archive_acquire_fetch_contract"),
    ("other","archive_acquire_fetch_failed")])
def test_archive_fake_fetch_typed_failure_consumes_one_attempt(tmp_path,monkeypatch,kind,code):
    from urllib.error import HTTPError, URLError
    pytest.importorskip("cryptography")
    root,registry,intake,_,_=provision(tmp_path)
    case,_,raw=_case(tmp_path,actual=True)
    destination=root/"fake-fetch";destination.mkdir(mode=0o700)
    command=_invented_command(case)
    canary="PRIVATE-INVENTED-CANARY"
    errors={"http":HTTPError("https://example.invalid/"+canary,403,canary,None,None),
        "timeout":TimeoutError(canary),"transport":URLError(canary),"contract":ValueError(canary),"other":TypeError(canary)}
    calls=[]
    def fail(locator,*,deadline_monotonic):
        assert intake.state_combined(case["source"],**pins(case)).status=="reserved"
        calls.append(True)
        raise errors[kind]
    monkeypatch.setattr(process,"_fetch_exact",fail)
    with pytest.raises(EvaluatorProcessFailure) as caught:
        process._acquire_in_child(None,destination,intake,b"x"*32,command,False)
    record=_assert_acquisition_failure(caught.value,destination,code,"closed_without_receipt",fixture_only=False)
    assert record["reserve_call_invoked"] is True and record["ledger_status"]=="closed_without_receipt"
    assert not (destination/"source.sealed").exists() and not (destination/"source_receipt.json").exists()
    replay=root/"replay";replay.mkdir(mode=0o700)
    with pytest.raises(EvaluatorProcessFailure) as rejected:
        process._acquire_in_child(None,replay,intake,b"x"*32,command,False)
    assert rejected.value.error_code=="archive_acquire_reservation_failed"
    assert rejected.value.ledger_status=="closed_without_receipt" and calls==[True]


@pytest.mark.parametrize("kind,code",[
    ("header","archive_acquire_normalization_header"),
    ("encoding","archive_acquire_normalization_encoding"),
    ("shape","archive_acquire_normalization_shape"),
    ("format","archive_acquire_normalization_format"),
    ("date","archive_acquire_date_format_invalid"),
    ("coverage","archive_acquire_date_coverage_invalid"),
    ("identity","archive_acquire_identity_invalid"),
    ("numeric","archive_acquire_search_numeric_invalid"),
    ("partition","archive_acquire_partition_invalid"),
])
def test_archive_fixture_bad_body_safe_specific_reason_spent(tmp_path,kind,code):
    pytest.importorskip("cryptography")
    root,registry,intake,_,_=provision(tmp_path)
    canary=b"PRIVATE-INVENTED-CANARY"
    case,_,raw=_case(tmp_path)
    if kind=="header":
        raw=raw.replace(b"period,hour,a,b,observed",canary+b",hour,a,b,observed",1)
    elif kind=="encoding":
        raw=raw+b"\xff"+canary
    elif kind=="shape":
        raw=raw+canary+b",1\n"
    elif kind=="format":
        raw=raw+b'"'+canary
    elif kind=="date":
        raw=raw.replace(day(58).encode(),canary,1)
    elif kind=="coverage":
        raw=raw.replace(day(58).encode(),day(60).encode(),1)
    elif kind=="identity":
        raw=raw.replace(day(58).encode()+b",12,",day(58).encode()+b",0.0,",1)
    elif kind=="numeric":
        raw=raw.replace(day(10).encode()+b",0,10,",day(10).encode()+b",0,"+canary+b",",1)
    elif kind=="partition":
        raw=b"\n".join(line for line in raw.splitlines() if not day(0)<=line.split(b",")[0].decode()<=day(20))+b"\n"
    target=root/"bad"
    with process.ArchiveAppEvaluatorProcess(target,registry) as child:
        with pytest.raises(EvaluatorProcessFailure) as caught:
            child.acquire_fixture(fixture_bytes=raw,**case)
    record=_assert_acquisition_failure(caught.value,target,code,"closed_without_receipt",fixture_only=True)
    if kind=="coverage":
        assert day(60) not in (json.dumps(record)+str(caught.value)+json.dumps(caught.value.envelope()))
    assert record["reserve_call_invoked"] is True
    assert intake.state_combined(case["source"],**pins(case)).status=="closed_without_receipt"
    assert not (target/"source.sealed").exists()


@pytest.mark.parametrize("stage,code,status",[
    ("reservation_readback","archive_acquire_reservation_failed","reserved"),
    ("seal","archive_acquire_seal_failed","closed_without_receipt"),
    ("storage","archive_acquire_storage_failed","closed_without_receipt"),
    ("commit_readback","archive_acquire_commit_unconfirmed","committed"),
    ("release","archive_acquire_release_failed","committed"),
])
def test_archive_invented_failure_stages_do_not_reset_or_reacquire(tmp_path,monkeypatch,stage,code,status):
    pytest.importorskip("cryptography")
    root,registry,intake,_,_=provision(tmp_path)
    case,_,raw=_case(tmp_path,actual=True)
    command=_invented_command(case);target=root/"stage";target.mkdir(mode=0o700)
    calls=[]
    def fetch(locator,*,deadline_monotonic):
        assert intake.state_combined(case["source"],**pins(case)).status=="reserved"
        calls.append(True);return raw,locator
    monkeypatch.setattr(process,"_fetch_exact",fetch)
    def fail(*args,**kwargs):
        raise OSError("PRIVATE-INVENTED-CANARY")
    if stage=="reservation_readback":
        original=type(intake).reserve_combined
        def lost(self,*args,**kwargs):
            original(self,*args,**kwargs)
            fail()
        monkeypatch.setattr(type(intake),"reserve_combined",lost)
    elif stage=="seal":
        monkeypatch.setattr(process,"seal_combined_source",fail)
    elif stage=="storage":
        monkeypatch.setattr(process,"_store_sealed",fail)
    elif stage=="commit_readback":
        original=type(intake).commit_combined
        def lost(self,*args,**kwargs):
            original(self,*args,**kwargs)
            fail()
        monkeypatch.setattr(type(intake),"commit_combined",lost)
    elif stage=="release":
        monkeypatch.setattr(process,"_send_search",fail)
    with pytest.raises(EvaluatorProcessFailure) as caught:
        process._acquire_in_child(None,target,intake,b"x"*32,command,False)
    record=_assert_acquisition_failure(caught.value,target,code,status,fixture_only=False)
    assert record["reserve_call_invoked"] is True
    assert intake.state_combined(case["source"],**pins(case)).status==status
    assert calls==([] if stage=="reservation_readback" else [True])


def test_archive_parent_ipc_failure_after_child_commit_is_not_unattempted(tmp_path,monkeypatch):
    root,registry,intake,_,_=provision(tmp_path)
    case,_,raw=_case(tmp_path)
    target=root/"lost"
    original=process._await_response
    def lost(pipe,phase,**kwargs):
        item=original(pipe,phase,**kwargs)
        if item.get("kind")=="admission":
            # Child commits the source before any Search delivery.
            assert intake.state_combined(case["source"],**pins(case)).status=="committed"
            raise EOFError("PRIVATE-INVENTED-CANARY")
        return item
    monkeypatch.setattr(process,"_await_response",lost)
    with process.ArchiveAppEvaluatorProcess(target,registry) as child:
        with pytest.raises(EvaluatorProcessFailure) as caught:
            child.acquire_fixture(fixture_bytes=raw,**case)
    error=caught.value
    assert error.error_code in {"archive_acquire_release_failed","archive_acquire_ipc_failed"}
    _assert_acquisition_failure(error,target,error.error_code,"committed",fixture_only=True)
    assert intake.state_combined(case["source"],**pins(case)).status=="committed"
