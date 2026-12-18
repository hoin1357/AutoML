"""Calendar plan readiness: stock Windows handles an explicit spec or hold; no calculation."""
from hashlib import sha256
import json
import os
from threading import Thread
from time import monotonic, sleep
from zoneinfo import ZoneInfo

import pytest
from pydantic import ValidationError

from harness import observed_local_slots, studio_dot_assisted
from harness.broker import dot_assisted_transport as relay
from harness.studio_intake_custody import IntakeTransmissionPermit
from harness.studio_observed_calculation_plan import VisibleObservedCalculation, observed_catalog_sha256
from harness.studio_observed_local_slots_catalog import LocalCalendarCatalog, local_calendar_capability


pytestmark = pytest.mark.local_contract
_FIELDS=("utc_clock","local_day","local_slot","observed_kw")
_CSV=(b"utc_clock,local_day,local_slot,observed_kw\r\n2024-10-27T00:30:00Z,2024-10-27,4,7\r\n"
      b"2024-10-27T01:30:00Z,2024-10-27,6,4\r\n")
_PLAN={"action":"aggregate_local_slots","timestamp_utc":"utc_clock","measure":"observed_kw","measure_unit":"kW",
       "timezone_name":"Europe/London","start_local_day":"2024-10-27","end_local_day":"2024-10-28",
       "interval_minutes":30,"group_by":"weekday_weekend_local_slot_and_fold","weekend_rule":"iso_saturday_sunday",
       "dst_fold":"separate","day_length":"actual_zone","input_order":"require_utc_ascending",
       "missingness":"count_and_skip","statistics":["median","count"],"minimum_valid_n":3,
       "settlement_date":"local_day","settlement_period":"local_slot","settlement_period_base":1}


def _scope():
    # Test fixture data scope only. These are explicit fixture admissions, never
    # evidence or a default for a publisher, anonymous data, or user consent.
    return LocalCalendarCatalog(source_sha256=sha256(_CSV).hexdigest(),
        options=VisibleObservedCalculation(tool_id="aggregate_local_slots",clocks=["utc_clock"],
            measures=[{"column":"observed_kw","unit":"kW"}],calendar_verification_fields=["local_day","local_slot"],
            timezones=["Europe/London"],interval_minutes=[30],local_start="2024-10-27",local_end="2024-10-28",
            minimum_release_n=2,settlement_period_base=1),
        minimum_release_n=2,settlement_date="local_day",settlement_period="local_slot",settlement_period_base=1)


def test_calendar_scope_binding_requires_explicit_support_and_clock_labels():
    scope=_scope()
    cap=local_calendar_capability(scope)
    assert ZoneInfo("Europe/London").key=="Europe/London"
    assert cap.fits_catalog(cap.plan_contract.model_validate(_PLAN),cap.options)
    for update in ({"timezone_name":"UTC"},{"minimum_valid_n":1},{"settlement_period_base":0},
                   {"interval_minutes":60},{"measure_unit":"MW"},{"end_local_day":"2024-11-01"}):
        assert not cap.fits_catalog(cap.plan_contract.model_validate(_PLAN|update),cap.options)
    for key in ("minimum_valid_n","statistics","dst_fold","missingness"):
        with pytest.raises(ValidationError):
            cap.plan_contract.model_validate({k:v for k,v in _PLAN.items() if k!=key})
    raw=scope.model_dump()
    raw.pop("minimum_release_n")
    with pytest.raises(ValidationError):
        LocalCalendarCatalog.model_validate(raw)


@pytest.mark.skipif(os.name!="nt",reason="Physical stock Windows entry only.")
@pytest.mark.parametrize("answer",["plan","hold"])
def test_real_stock_calendar_plan_or_hold_only(tmp_path,answer,monkeypatch):
    source=tmp_path.resolve()/"calendar_fixture.csv"
    source.write_bytes(_CSV)
    directory=tmp_path.resolve()/"stock-calendar-entry"
    cap=local_calendar_capability(_scope())
    permit=IntakeTransmissionPermit(sha256(_CSV).hexdigest(),_FIELDS,"4"*64,lambda:"4"*64,
                                   admitted_calculation_catalog_sha256=observed_catalog_sha256(cap))
    def forbidden(*args,**kwargs):
        pytest.fail("Plan-only mode must not execute the calendar kernel.")
    monkeypatch.setattr(observed_local_slots,"aggregate_local_slots",forbidden)
    ready={}
    done={}
    def prep(_origin,_launch,project,mailbox):
        ready.update(project=project,mailbox=mailbox)
        assert (project/"input.csv").read_bytes()==_CSV
    def run():
        done["exit"]=studio_dot_assisted.run(directory,source,"Study past registered quantities.",
             max_calls=2,max_seconds=45,on_ready=prep,autonomous_research_intake=True,
             _observed_calculation=cap,_intake_transmission=permit)
    thread=Thread(target=run,daemon=True)
    thread.start()

    def claim(role,old=None):
        end=monotonic()+10
        while thread.is_alive() and monotonic()<end:
            box=ready.get("mailbox")
            if box and (box/"run.json").exists():
                run=relay._read_json(box/"run.json")
                t=run["active"]
                if t and t!=old and (box/t/"waiting.json").exists():
                    waiting=relay.pending(box)
                    if waiting:
                        assert waiting["role"]==role
                        raw,dig=relay.claim_envelope(box,t)
                        return box,t,dig,json.loads(raw)
            sleep(.05)
        pytest.fail("Expected app-owned calendar role ticket.")
    try:
        box,t,h,_=claim("ontology_preview")
        observed={"direction":"Describe prior local day and slot values.","intent_reason":"Past recorded observations only.",
            "research_intent":"observed_association","question":"","strategy":"single","suggested":[1],"roles":["main"],
            "mode":"time","origin":"utc_clock","settled":"","lag":None,"group":"","id":"","composite":None}
        relay.submit(box,t,h,json.dumps(observed).encode())
        box,t,h,packet=claim("observed_calculation_proposal",t)
        exact=json.loads(packet["messages"][1][1])
        assert exact["catalog"]==cap.options.model_dump(mode="json")
        assert "Europe/London" in exact["catalog"]["timezones"]
        assert "2024-10-27T00:30" not in json.dumps(exact)
        nested=json.loads(packet["schema_json"])["$defs"]["AggregateLocalSlots"]
        assert set(nested["required"])==set(_PLAN)
        out={"action":"propose","plan":_PLAN,"reason":"Compare by recorded local slot."} if answer=="plan" else {
            "action":"hold","plan":None,"reason":"This fixture may be too sparse for intersection groups."}
        relay.submit(box,t,h,json.dumps(out).encode())
        thread.join(20)
        assert not thread.is_alive() and done["exit"]==0
        project=ready["project"]; state=json.loads((project/"state.json").read_bytes())
        assert state["intake_only"] is True and state["turn"]==0 and not (project/"run").exists()
        assert state["observed_calculation"]["status"]==("proposed" if answer=="plan" else "held")
        if answer=="plan":
            assert state["observed_calculation"]["plan"]==_PLAN
            assert state["observed_calculation"]["execution_authority"] is False
    finally:
        if thread.is_alive() and "mailbox" in ready:
            relay.cancel(ready["mailbox"])
            thread.join(45)
