"""Synthetic independent calendar tests, no live role, data source, or evaluation."""
from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from harness._artifact_io import sha256
from harness.observed_local_slots import AggregateLocalSlots, LocalSlotAuthority, aggregate_local_slots


_PROJECT = 'a'*32
_BASE = {'action':'aggregate_local_slots', 'timestamp_utc':'clock', 'measure':'value', 'measure_unit':'unit',
         'timezone_name':'Europe/London', 'start_local_day':'2024-03-25', 'end_local_day':'2024-11-06',
         'interval_minutes':30, 'group_by':'weekday_weekend_local_slot_and_fold', 'weekend_rule':'iso_saturday_sunday',
         'dst_fold':'separate', 'day_length':'actual_zone', 'input_order':'require_utc_ascending',
         'missingness':'count_and_skip', 'minimum_valid_n':5, 'statistics':['range','mean','count'], 'settlement_date':None,
         'settlement_period':None, 'settlement_period_base':None}


def _case(**changes):
    return AggregateLocalSlots.model_validate({**_BASE, **changes})


def _raw(lines):
    return ('clock,value,recorded_local_day,recorded_interval,private_row\n' + '\n'.join(lines) + '\n').encode()


def _csv(start, end, *, reverse=False, extra=(), mutations=None):
    d = datetime.fromisoformat(start).replace(tzinfo=timezone.utc)
    stop = datetime.fromisoformat(end).replace(tzinfo=timezone.utc)
    rows = []
    while d < stop:
        stamp = d.strftime('%Y-%m-%dT%H:%MZ')
        row = f'{stamp},{10 if d.minute==0 else 20},,,TOP-SECRET'
        if stamp not in (mutations or {}) or mutations[stamp] is not None:
            rows.append((mutations or {}).get(stamp, row))
        d += timedelta(minutes=30)
    return _raw((list(reversed(rows)) if reverse else rows) + list(extra))


def _run(plan, raw, *, authority=None, check=lambda:None):
    return aggregate_local_slots(plan, authority=authority or _permit(plan,raw), project_id=_PROJECT,
                                 view=raw, check_limits=check)


def _permit(plan, raw, *, floor=1):
    return LocalSlotAuthority(scope='development_description_only', project_id=_PROJECT, claim_sha256='b'*64,
                              consent_sha256='c'*64, view_sha256=sha256(raw), plan_sha256=plan.digest(), minimum_release_n=floor)


def _row(report, day, time, fold):
    return next(row for row in report['buckets'] if (row['day_type'],row['local_slot'],row['fold'])==(day,time,fold))


def test_full_utc_grid_crosses_both_dst_transitions_and_preserves_stat_order():
    raw = _csv('2024-03-25', '2024-11-06')
    report = _run(_case(), raw)
    assert report['local_day_lengths'] == [{'expected_intervals':46,'days':1}, {'expected_intervals':48,'days':224},
                                            {'expected_intervals':50,'days':1}]
    assert report['observed_intervals'] == report['expected_intervals'] == 226*48
    weekday = _row(report,'weekday','13:00',0)
    assert weekday['statistics'] == [{'name':'range','value':0.0}, {'name':'mean','value':10.0},
                                      {'name':'count','value':weekday['valid_n']}]
    fold = _row(report,'weekend','01:00',1)
    assert (fold['expected_intervals'], fold['missing_intervals'], fold['valid_n'], fold['statistics']) == (1,0,1,[])
    first = _row(report,'weekend','01:00',0)
    assert first['expected_intervals'] == _row(report,'weekend','02:00',0)['expected_intervals']-1
    assert set(report['exclusions'].values()) == {0}
    assert report['official_evaluation'] is report['prediction'] is False
    assert 'TOP-SECRET' not in str(report) and '2024-10-27T01:00' not in str(report)


def test_explicit_order_sets_equal_processed_clock_digest_but_bad_order_fails_closed():
    plan = _case(start_local_day='2024-01-01', end_local_day='2024-01-09')
    ordered = _csv('2024-01-01', '2024-01-09'); reversed_ = _csv('2024-01-01','2024-01-09',reverse=True)
    with pytest.raises(ValueError, match='order_mismatch'): _run(plan,reversed_)
    a = _run(plan, ordered)
    b = _run(plan.model_copy(update={'input_order':'utc_sort'}), reversed_)
    assert a['utc_order_sha256']==b['utc_order_sha256'] and a['buckets']==b['buckets']
    with pytest.raises(ValueError, match='duplicate_utc'):
        _run(plan, _csv('2024-01-01','2024-01-09',extra=('2024-01-01T00:00Z,9,,,other',)))


def test_req_spring_and_fall_labels_check_true_elapsed_utc_not_fixed_48():
    # Local 01:00 occurs twice on the fall day; actual labels distinguish period 3 and 5.
    plan = _case(start_local_day='2024-10-27',end_local_day='2024-10-28',
                 settlement_date='recorded_local_day',settlement_period='recorded_interval',settlement_period_base=1)
    first, second = '2024-10-27T00:00Z,40,2024-10-27,3,a', '2024-10-27T01:00Z,55,2024-10-27,5,b'
    report = _run(plan, _raw([first,second,'2024-10-27T23:30Z,7,2024-10-27,50,last']))
    assert report['local_day_lengths'] == [{'expected_intervals':50,'days':1}]
    assert _row(report,'weekend','01:00',0)['valid_n']==_row(report,'weekend','01:00',1)['valid_n']==1
    with pytest.raises(ValueError, match='publisher_labels_mismatch'):
        _run(plan, _raw([first,second.replace(',5,b',',3,b')]))
    spring = plan.model_copy(update={'start_local_day':'2024-03-31','end_local_day':'2024-04-01'})
    report = _run(spring, _raw(['2024-03-31T22:30Z,7,2024-03-31,46,last']))
    assert report['local_day_lengths'] == [{'expected_intervals':46,'days':1}]
    assert not any(row['local_slot']=='01:00' for row in report['buckets'])


def test_missingness_distinguishes_unseen_slots_invalid_and_missing_measures():
    plan = _case(start_local_day='2024-01-01',end_local_day='2024-01-09')
    raw = _csv('2024-01-01','2024-01-09', mutations={
        '2024-01-01T13:00Z':None, '2024-01-02T13:00Z':'2024-01-02T13:00Z,,,,none',
        '2024-01-03T13:00Z':'2024-01-03T13:00Z,NaN,,,bad'},
        extra=('2024-01-01T18:11Z,1,,,off-grid','2024-01-01T13:00+01:00,9,,,badclock',
               '2023-12-31T00:00Z,2,,,outside'))
    report = _run(plan, raw)
    row = _row(report,'weekday','13:00',0)
    assert (row['missing_intervals'], row['missing_measure'], row['invalid_measure'], row['valid_n'])==(1,1,1,3)
    assert report['exclusions'] == {'invalid_utc':1,'outside_local_window':1,'off_grid':1}
    assert row['statistics']==[] and row['status']=='below_selected_minimum'
    with pytest.raises(ValueError, match='incomplete'):
        _run(plan.model_copy(update={'missingness':'reject_any'}),raw)


@pytest.mark.parametrize('mutated', ['timezone_name','statistics','missingness','input_order','settlement_period_base','group_by','minimum_valid_n'])
def test_no_defaults_for_any_method_fields(mutated):
    with pytest.raises(ValidationError): AggregateLocalSlots.model_validate({key:value for key,value in _BASE.items() if key!=mutated})


def test_authority_binds_exact_metrics_fold_plan_and_bytes_separate_from_held_intent():
    plan = _case(); raw = _raw(['2024-04-05T00:00Z,5,,,test'])
    permit = _permit(plan,raw)
    with pytest.raises(PermissionError): _run({'action':'hold'},raw,authority=permit)
    with pytest.raises(PermissionError): _run(plan,raw+b'\n',authority=permit)
    with pytest.raises(PermissionError): _run(plan.model_copy(update={'statistics':['mean','range','count']}),raw,authority=permit)
    with pytest.raises(ValidationError): LocalSlotAuthority.model_validate({**permit.model_dump(),'scope':'official_evaluation'})
    with pytest.raises(ValidationError): _case(settlement_period='recorded_interval')


def test_unavailable_zone_and_cancel_do_not_return_partial_measurements():
    raw = _raw(['2024-04-05T00:00Z,5,,,test'])
    with pytest.raises(ValueError, match='unavailable_zone'):
        _run(_case(timezone_name='Unknown/Example'),raw)
    count = 0
    def check():
        nonlocal count
        count += 1
        if count==8: raise TimeoutError('fixture cancelled')
    with pytest.raises(TimeoutError): _run(_case(),raw,check=check)


def test_second_time_zone_has_real_local_bounds_and_accepts_explicit_utc_csv_encoding():
    plan = _case(timezone_name='America/New_York', start_local_day='2024-03-10', end_local_day='2024-03-11')
    raw = _raw(['2024-03-10 04:30:00+00:00,9,,,outside', '2024-03-10 05:00:00+00:00,5,,,inside',
                '2024-03-11 03:30:00+00:00,8,,,inside', '2024-03-11 04:00:00+00:00,9,,,outside'])
    output = _run(plan, raw)
    assert output['local_day_lengths'] == [{'expected_intervals':46,'days':1}]
    assert output['exclusions']['outside_local_window'] == 2 and output['observed_intervals'] == 2
    assert _row(output,'weekend','00:00',0)['valid_n'] == _row(output,'weekend','23:30',0)['valid_n'] == 1
    assert output['method']['statistics'] == ['range','mean','count']


def test_low_support_is_role_selected_not_silently_changed_by_the_app():
    plan = _case(start_local_day='2024-10-27', end_local_day='2024-10-28', minimum_valid_n=1, statistics=['count','mean'])
    raw = _raw(['2024-10-27T00:00Z,40,,,first', '2024-10-27T01:00Z,55,,,repeat'])
    report = _run(plan, raw)
    for fold, value in ((0,40),(1,55)):
        observed = _row(report, 'weekend', '01:00', fold)
        assert observed['valid_n']==1 and observed['status']=='measured'
        assert observed['statistics']==[{'name':'count','value':1}, {'name':'mean','value':value}]
    higher = plan.model_copy(update={'minimum_valid_n':2})
    report = _run(higher, raw)
    assert _row(report, 'weekend', '01:00', 1)['status']=='below_selected_minimum'
    assert _row(report, 'weekend', '01:00', 1)['valid_n']==1
    with pytest.raises(PermissionError,match='release_floor'):
        _run(plan,raw,authority=_permit(plan,raw,floor=2))
