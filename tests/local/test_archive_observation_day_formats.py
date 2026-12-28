"""Documentary archive date contracts on invented values, no source/body IO."""
from datetime import date, datetime
import json

import pytest
from jsonschema import Draft202012Validator

from harness.contracts.common import canonical_sha256
from harness.model_lab.declarative_archive_plan import (
    ArchiveChronologyPlan, ArchivePublisherDescriptor, ArchivePlanRejected,
    ARCHIVE_OBSERVATION_DAY_FORMATS, archive_admission_schema,
    build_archive_admission_role_context, decode_archive_admission_proposal,
    parse_archive_boundary_day, parse_archive_observation_day,
    validate_archive_plan_against_descriptor,
)
from harness.model_lab.declarative_archive_research import build_archive_scope_packet
from test_studio_archive_fixture_e2e import _descriptor_doc, _plan_doc, _GOAL

pytestmark = pytest.mark.local_contract
_AUTH = 'a' * 64


@pytest.mark.parametrize('physical,fmt,expected', [
    ('2024-02-29','iso-day',date(2024,2,29)),
    ('29/02/2024','dmy-slash-day',date(2024,2,29)),
    ('01/02/2024','dmy-slash-day',date(2024,2,1)),
    ('2024-02-29 00:00:00','local-timestamp-calendar-day',date(2024,2,29)),
    ('2024-02-29 23:59:59','local-timestamp-calendar-day',date(2024,2,29)),
    ('2024-03-01 00:00:00','local-timestamp-calendar-day',date(2024,3,1)),
])
def test_exact_printed_calendar_day(physical,fmt,expected):
    assert parse_archive_observation_day(physical,fmt)==expected
    assert type(parse_archive_observation_day(physical,fmt)) is date
    assert parse_archive_boundary_day(expected.isoformat())==expected


@pytest.mark.parametrize('physical,fmt', [
    ('20240229','iso-day'),('2024-2-29','iso-day'),('2024-02-30','iso-day'),
    ('2024-02-29 ','iso-day'),('2024-02-29\n','iso-day'),('2024-02-29 00:00:00','iso-day'),
    ('2024-02-29','dmy-slash-day'),('2/01/2024','dmy-slash-day'),('01/2/2024','dmy-slash-day'),
    ('29/02/2023','dmy-slash-day'),('31/04/2024','dmy-slash-day'),('01/01/0000','dmy-slash-day'),
    ('02-01-2024','dmy-slash-day'),('０１/０２/２０２４','dmy-slash-day'),
    ('2024-02-29','local-timestamp-calendar-day'),('2024-02-29T00:00:00','local-timestamp-calendar-day'),
    ('2024-02-29 00:00:00Z','local-timestamp-calendar-day'),('2024-02-29 00:00:00+00:00','local-timestamp-calendar-day'),
    ('2024-02-29 24:00:00','local-timestamp-calendar-day'),('2024-02-29 23:60:00','local-timestamp-calendar-day'),
    ('2024-02-29 23:59:60','local-timestamp-calendar-day'),('2024-02-29 1:00:00','local-timestamp-calendar-day'),
    ('2024-02-29 00:00:00.1','local-timestamp-calendar-day'),('2023-02-29 00:00:00','local-timestamp-calendar-day'),
    ('2024-02-29 00:00:00\n','local-timestamp-calendar-day'),('2024-02-29T00:00:00Z','rfc3339-utc'),
    (date(2024,2,29),'iso-day'),(datetime(2024,2,29),'local-timestamp-calendar-day'),(b'2024-02-29','iso-day'),
    ('2024-02-29',None),('2024-02-29','auto'),
])
def test_no_detection_coercion_or_timezone(physical,fmt):
    with pytest.raises(ValueError):parse_archive_observation_day(physical,fmt)


@pytest.mark.parametrize('value', ['29/02/2024','2024-02-29 00:00:00','2024-02-29T00:00:00Z','20240229',date(2024,2,29)])
def test_boundaries_always_iso_days(value):
    with pytest.raises(ValueError):parse_archive_boundary_day(value)


def _new_descriptor_plan(fmt):
    doc=_descriptor_doc()
    doc['clock_format']=fmt
    pdoc=_plan_doc(clock_format=fmt)
    if fmt=='local-timestamp-calendar-day':
        doc['columns'][0]['data_type']='timestamp'
        doc['documented_observation_dates'][0]['description']='Invented local printed timestamp of observation, no zone or availability claim.'
        doc['documented_grain_keys']=[['observed_date']]
        doc['documented_row_grain']['description']='Invented full local timestamp uniquely identifies each measurement.'
        pdoc['grain_columns']=['observed_date']
    return doc,pdoc


@pytest.mark.parametrize('fmt', ['dmy-slash-day','local-timestamp-calendar-day'])
def test_new_role_declares_physical_format_and_iso_bounds(fmt):
    doc,pdoc=_new_descriptor_plan(fmt)
    descriptor=ArchivePublisherDescriptor.model_validate(doc)
    plan=ArchiveChronologyPlan.model_validate(pdoc)
    assert validate_archive_plan_against_descriptor(plan,descriptor)==plan
    assert descriptor.model_dump(mode='json')==doc and plan.model_dump(mode='json')==pdoc
    ctx=build_archive_admission_role_context(descriptor=descriptor,accepted_goal=_GOAL)
    payload=json.loads(ctx.messages[1][1]);schema=json.loads(ctx.schema_json)
    assert payload['capabilities']['calendar_formats']==[fmt]
    facts=payload['capabilities']['observation_day_contract']
    assert facts=={'physical_format':fmt,'boundary_format':'iso-day','grouping':'printed_calendar_day',
        'physical_grain_preserved':True,'timezone_inferred':False,'information_availability_inferred':False}
    assert 'printed calendar date' in ctx.messages[0][1] and 'exact ISO YYYY-MM-DD day' in ctx.messages[0][1]
    proposal={'action':'propose','plan':pdoc,'reason':'Use documented earlier and later calendar groups.'}
    validator=Draft202012Validator(schema)
    assert validator.is_valid(proposal) and decode_archive_admission_proposal(proposal,descriptor).plan==plan
    wrong={'action':'propose','plan':pdoc|{'clock_format':'iso-day'},'reason':'Wrong physical format.'}
    assert not validator.is_valid(wrong)
    with pytest.raises(ArchivePlanRejected,match='archive_undocumented_date'):decode_archive_admission_proposal(wrong,descriptor)
    for malformed in ('15/04/2031','2031-04-15 00:00:00'):
        bad={'action':'propose','plan':pdoc|{'freeze_cutoff':malformed},'reason':'Wrong boundary type.'}
        assert not validator.is_valid(bad)
        with pytest.raises(ArchivePlanRejected,match='invalid_archive_plan_schema'):decode_archive_admission_proposal(bad,descriptor)
        with pytest.raises(ValueError):ArchivePublisherDescriptor.model_validate(doc|{'observation_coverage':{'start':'2031-01-01','end':malformed}})
    for phase in ('consultation','ontology'):
        packet=build_archive_scope_packet(phase=phase,plan=plan,descriptor=descriptor,accepted_goal=_GOAL,
            expected_plan_sha256=plan.plan_sha256,expected_research_authority_sha256=_AUTH,
            consultation_evidence_sha256='c'*64 if phase=='ontology' else None)
        assert json.loads(packet.role_context.messages[1][1])['observation_day_contract']==facts
        if phase=='ontology':assert 'full timestamp' in packet.role_context.messages[0][1]
    # Incompatible documented physical column type is not a parser hint.
    doc['columns'][0]['data_type']='date' if fmt=='local-timestamp-calendar-day' else 'timestamp'
    with pytest.raises(ValueError):ArchivePublisherDescriptor.model_validate(doc)


def test_old_iso_role_bytes_and_hashes_unchanged():
    # Recorded pre-edit, ad853ee invented legacy fixture. No observed data
    # or external evidence is represented by these compatibility snapshots.
    d=ArchivePublisherDescriptor.model_validate(_descriptor_doc());p=ArchiveChronologyPlan.model_validate(_plan_doc())
    context=build_archive_admission_role_context(descriptor=d,accepted_goal=_GOAL)
    assert ARCHIVE_OBSERVATION_DAY_FORMATS==('iso-day','dmy-slash-day','local-timestamp-calendar-day')
    assert d.descriptor_sha256=='9816964778206c5a7aa39b271b74e892bee8054b0673b90a4dc93ad833a93a08'
    assert p.plan_sha256=='e8ecaf1545f5249052157550134bcf4d5f6a460404f5a9ae8af9fe00f7e6a45e'
    assert canonical_sha256({'messages':context.messages,'schema':context.schema_json})=='803c5952c38f1a8cdc7e5331f64b0a90b2172ba7e0a45445c3c381b80d3ed230'
    assert canonical_sha256(context.schema_json)=='28838836cc3e7e457e80c448556b3f7e66a407b84deaf4bdf3129180766c35a3'
    for phase,digest in [('consultation','105924b50bb26fca84fd15f7d03059dc3a9b50b6bc49d4f09442a940b87ffa4d'),
                         ('ontology','9eaf4126397c0cb65ecf82e289dd93fc096e3294366179182ae17c7fc721fe27')]:
        packet=build_archive_scope_packet(phase=phase,plan=p,descriptor=d,accepted_goal=_GOAL,
            expected_plan_sha256=p.plan_sha256,expected_research_authority_sha256=_AUTH,
            consultation_evidence_sha256='c'*64 if phase=='ontology' else None)
        assert packet.digest()==digest
