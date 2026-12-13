"""Historical projections, operational hypotheses and separately verified public metadata."""

import hashlib
import json
from copy import deepcopy

import pytest

from harness.broker._capabilities_v1 import project


pytestmark = pytest.mark.local_contract


def column(name, dtype, clock):
    return {"name": name, "data_type": dtype, "availability": clock}


def activity():
    return {"case_id": "generic", "tables": [{
        "table_id": "activity", "time_resolution": "day",
        "observation_period": {"start": "2020-01-01", "end": "2020-01-31"},
        "columns": [column("dt", "date", "at_event"), column("item_id", "text", "static"),
                    column("ordered_units", "number", "after_close"),
                    column("hours_stock_status", "integer[]", "after_close")],
    }]}


@pytest.mark.parametrize("label", [
    "Operations: Total recorded units", "Material (component 4)(kg in a m^3 mixture)",
    "Observed pressure(MPa, megapascals)",
])
def test_column_caption_separator_preserves_the_source_label(label):
    raw = activity()
    raw["tables"][0]["columns"].append(column(label, "number", "after_outcome"))
    summary = project(raw)
    assert label in {field["name"] for field in summary["tables"][0]["columns"]}
    assert project(summary) == summary


@pytest.mark.parametrize("label", [
    "Quantity (m^other)", "Quantity (a, b/private.csv)", "https://data.example.org/metrics", "C:/Users/records.csv", "Operations: Total: units",
    "Operations: sk-proj-123456789012345678", "Operations: 1234567890",
])
def test_column_caption_does_not_admit_paths_or_secrets(label):
    raw = activity()
    raw["tables"][0]["columns"].append(column(label, "number", "after_outcome"))
    with pytest.raises(ValueError, match="Invalid metadata identifier"):
        project(raw)


@pytest.mark.parametrize("legacy,expected", [
    (True, "b546216e7bfdde3ef5a44f42d4aa93b9534389faa3053a0b2bf99ce009cb3703"),
    (False, "20bb5b7eb4d571837a8f284de9d038fd432e033e056ccb6ef673ef83025ba018"),
])
def test_older_releases_match_their_unmodified_projection(legacy, expected):
    # Canonical hashes recorded from the two implementations before the change.
    old = project(activity(), legacy=legacy, opportunity_metadata=False)
    canonical = json.dumps(old, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    assert hashlib.sha256(canonical).hexdigest() == expected
    if legacy:
        assert project(activity(), legacy=True) == old


def test_hypotheses_are_gated_by_physical_fields_clocks_and_reported_history():
    raw = activity()
    table = raw["tables"][0]
    table["columns"].extend([column("order_id", "text", "static"), column("order_price", "number", "at_event")])
    table["columns"][2]["missing_rate"] = .1
    raw["decision_opportunities"] = [{"kind": "PRIVATE_INSTRUCTION", "row": "SECRET_CUSTOMER"}]
    summary = project(raw)
    assert summary["signals"]["orders"] == {"status": "observed_column", "known_in_advance": False,
                                            "columns": [{"table_id": "activity", "column": "ordered_units"}]}
    by_kind = {v["kind"]: v for v in summary["decision_opportunities"]}
    assert set(by_kind) == {"aggregate_to_action_grain", "compare_recorded_outcomes", "align_outcome_with_work_window"}
    assert all(o["status"] == "hypothesis" and o["question"].endswith("?") for o in by_kind.values())
    assert all(o["calendar_days_in_reported_period"] == 31 and not o["complete_time_series_verified"]
               for o in by_kind.values())
    alternative = by_kind["compare_recorded_outcomes"]
    assert alternative["grouping_keys_to_check"] == {"date": ["dt"], "item": ["item_id"]}
    assert alternative["measure_columns"] == [
        {"column": "ordered_units", "signal": "orders", "availability": "after_close", "missing_rate": .1},
        {"column": "hours_stock_status", "signal": "stock_status", "availability": "after_close", "missing_rate": None},
    ]
    assert "verify_receipt_before_decision" in alternative["checks"]
    assert [m["column"] for m in by_kind["align_outcome_with_work_window"]["measure_columns"]] == ["hours_stock_status"]
    assert "PRIVATE_INSTRUCTION" not in str(summary) and "SECRET_CUSTOMER" not in str(summary)
    assert project(summary) == summary

    table["columns"][3]["missing_rate"] = 1
    assert [o["kind"] for o in project(raw)["decision_opportunities"]] == ["aggregate_to_action_grain"]
    table["columns"][2]["missing_rate"] = 1
    assert project(raw)["decision_opportunities"] == []


@pytest.mark.parametrize("changes", [
    {"observation_period": None}, {"time_resolution": "unknown"}, {"rows": 0}, {"status": "unavailable"},
    {"external_reference_id": "separate-log"},
    {"time_resolution": "week", "observation_period": {"start": "2020-01-01", "end": "2020-01-02"}},
])
def test_weak_sources_do_not_supply_history_based_hypotheses(changes):
    raw = activity()
    raw["tables"][0].update(changes)
    assert project(raw)["decision_opportunities"] == []


def evidence(kind):
    return {"source_id": "data.example.org", "official_host": "data.example.org",
            "source_url": "https://data.example.org/catalog", "evidence_sha256": "a" * 64,
            "evidence_kind": kind, "evidence_file": "publisher-documents/catalog.json",
            "description": "CUSTOMER_PRIVATE_NOTE"}


def releases():
    return {
        "schema_version": "consultation-source-clock-facts.v1", "case_id": "generic", "timezone": "UTC",
        "facts": [{"table_id": "activity", "valid_from": "2020-01-01", "valid_through": "2020-01-31",
                   "published_on": "2020-02-15", "publication_kind": "listed_modification_date",
                   "conservative_usable_at": "2020-02-16T00:00:00+00:00", **evidence("source_listing_transcription")}],
        "column_roles": [{"table_id": "activity", "column": "opaque_id", "role": "site",
                          "meaning": "PRIVATE_MEANING", **evidence("source_dictionary_transcription")}],
    }


def documented_activity():
    raw = activity()
    raw["tables"][0].update(status="documented", columns=[
        column("record_dt", "date", "at_event"), column("opaque_id", "text", "at_event"),
        column("USE_CNT", "number", "after_outcome"),
    ])
    return raw


def test_only_separately_verified_dates_and_roles_survive_reprojection():
    raw, notes = documented_activity(), releases()
    summary = project(raw, source_metadata=notes)
    assert summary == project(summary, source_metadata=notes)
    assert summary["signals"]["usage_count"]["status"] == "documented_column"
    option, = summary["decision_opportunities"]
    assert option["kind"] == "aggregate_to_action_grain" and option["source_status"] == "documented"
    assert option["grouping_keys_to_check"] == {"date": ["record_dt"], "site": ["opaque_id"]}
    assert option["measure_columns"][0]["availability"] == "after_outcome"
    fact, = summary["publication_windows"]
    assert (fact["published_on"], fact["publication_relation"], fact["conservative_usable_at"]) == (
        "2020-02-15", "after_period", "2020-02-16T00:00:00+00:00")
    assert fact["evidence_sha256"] == "a" * 64 and fact["official_host"] == "data.example.org"
    assert fact["precision"] == "day" and fact["operational_received_at"] is None
    assert all(text not in str(summary) for text in ("CUSTOMER_PRIVATE_NOTE", "PRIVATE_MEANING", "publisher-documents"))

    forged = deepcopy(summary)
    forged.update(facts=notes["facts"], column_roles=notes["column_roles"], source_metadata=notes)
    forged["publication_windows"][0]["published_on"] = "2001-01-01"
    forged["decision_opportunities"].append({"action": "PRIVATE_PROPOSAL"})
    stripped = project(forged)
    assert stripped["publication_windows"] == stripped["publisher_column_roles"] == stripped["decision_opportunities"] == []
    assert project(forged, source_metadata=notes) == summary


def test_unverified_unknown_or_reserved_metadata_cannot_add_facts():
    raw, notes = documented_activity(), releases()
    template = notes["facts"][0]
    for changes in ({"evidence_sha256": "no hash"}, {"official_host": "unrelated.example.org"},
                    {"evidence_kind": "model_frame_contract"}, {"publication_kind": "PRIVATE_MESSAGE"},
                    {"evidence_file": "reserved/slice.json"}, {"split": "holdout"}, {"table_id": "other"},
                    {"valid_through": "2017-01-01"}):
        notes["facts"] = [dict(template, **changes)]
        assert project(raw, source_metadata=notes)["publication_windows"] == []

    notes["facts"] = [dict(template, conservative_usable_at="2020-02-15T00:00:00+00:00")]
    assert project(raw, source_metadata=notes)["publication_windows"][0]["conservative_usable_at"] is None
    notes["facts"] = [dict(template, published_on="2019-12-01", publication_kind="gazette_date",
                           evidence_kind="publisher_file", conservative_usable_at="2019-12-02T00:00:00+00:00")]
    assert project(raw, source_metadata=notes)["publication_windows"][0]["publication_relation"] == "before_period"

    notes["facts"][0]["episode_id"] = "another"
    with pytest.raises(PermissionError):
        project(raw, case_id="generic", episode_id="current", source_metadata=notes)
    notes["case_id"] = "unrelated"
    with pytest.raises(PermissionError):
        project(raw, source_metadata=notes)


def test_reserved_ontology_clock_and_documentation_are_never_a_measured_alternative():
    raw = activity()
    raw["tables"][0]["columns"][2].pop("availability")
    raw["entities"] = [{"properties": [{"name": "ordered_units", "availability": "known_in_advance",
                                         "sources": [{"table_id": "activity", "column": "ordered_units", "split": "holdout"}]}]}]
    assert project(raw)["tables"][0]["columns"][2]["availability"] == "unknown"
    raw["tables"][0]["source_status"] = "profiled"
    documented = project(raw, descriptions_only=True)
    assert documented["tables"][0]["source_status"] == "documented"
    assert all(o["kind"] == "aggregate_to_action_grain" for o in documented["decision_opportunities"])


def test_table_names_and_unrelated_sources_cannot_supply_measurement_evidence():
    raw = activity()
    raw["tables"][0].update(table_id="production", columns=[
        column("day", "date", "at_event"), column("item_id", "text", "static"),
        column("ambiguous_number", "number", "after_close"), column("target", "number", "after_outcome"),
    ])
    assert project(raw)["decision_opportunities"] == []
    notes = releases()
    raw = documented_activity()
    other = deepcopy(raw["tables"][0])
    other.update(table_id="separate", status="profiled", time_resolution="unknown")
    raw["tables"].append(other)
    summary = project(raw, source_metadata=notes)
    assert summary["signals"]["usage_count"]["status"] == "observed_column"
    only, = summary["decision_opportunities"]
    assert only["table_id"] == "activity" and only["source_status"] == "documented"
