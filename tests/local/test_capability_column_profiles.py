"""General column roles inferred from approved structural profiles."""

import json

import pytest

from harness.broker import ContextBuilder, PromptRelease, RoleArtifact, RoleScope, build_data_capability_summary
from harness.broker._capabilities_v1 import project as project_v1
from harness.model_lab.onboard import inspect_sources
from harness.paths import project_root


pytestmark = pytest.mark.local_contract


def test_new_projection_never_guesses_sales_even_when_headers_match_an_old_demo():
    columns = [{"name": name, "dtype": "float64", "n_unique": 17}
               for name in ("invoice", "unit_price", "quantity")]
    result = build_data_capability_summary({"tables": [{"table_id": "sample", "rows": 30, "columns": columns}]})
    assert "sales" not in result["signals"]
    assert not {"decision_opportunities", "enrichment_opportunities"} & result.keys()


def test_live_capabilities_do_not_infer_a_business_from_the_column_names(monkeypatch):
    from harness.broker import _capabilities_v1

    def disallow(*args, **kwargs):
        pytest.fail("Live consultations must use measured evidence only.")

    for name in ("_signals", "_decision_opportunities", "_join_diagnosis"):
        monkeypatch.setattr(_capabilities_v1, name, disallow)
    for label in ("sales", "inventory_quantity", "undocumented"):
        result = build_data_capability_summary({"tables": [{
            "table_id": "input", "rows": 200,
            "columns": [{"name": label, "dtype": "float64", "n_unique": 120}],
        }]}, structural_only=True)
        assert "sales" not in result["signals"]
        assert "inventory_quantity" not in result["signals"]
        assert "decision_opportunities" not in result


@pytest.mark.parametrize("dimension,measure,dtype,signal", [
    ("route_id", "boarding_count", "integer", "count"),
    ("clinic_id", "wait_duration", "number", "numeric_measure"),
    ("account_id", "payment_amount", "decimal(14,2)", "amount"),
    ("meter_id", "capacity_ratio", "float64", "rate"),
    ("line_id", "defect_count", "integer", "count"),
    ("cohort_id", "completion_rate", "number", "rate"),
    ("line_id", "점검 건수", "integer", "count"),
    ("line_id", "교체 횟수", "integer", "count"),
    ("account_id", "결제 금액", "number", "amount"),
    ("line_id", "반납 수량", "integer", "amount"),
    ("line_id", "수리 비용", "number", "amount"),
    ("cohort_id", "완료 비율", "number", "rate"),
])
def test_domain_independent_dimensions_and_signals(dimension, measure, dtype, signal):
    raw = {"tables": [{
        "table_id": "observations", "rows": 100,
        "columns": [
            {"name": "observed_at", "dtype": "datetime64[ns, UTC]", "median_step_seconds": 3600},
            {"name": "received_at", "dtype": "timestamp", "median_step_seconds": 60},
            {"name": dimension, "dtype": "string", "distinct_count": 4},
            {"name": "row_id", "dtype": "int64", "distinct_count": 100},
            {"name": "status", "dtype": "category", "cardinality_ratio": .03},
            {"name": measure, "dtype": dtype, "cardinality_ratio": .6},
        ],
        "observation_period": {"start": "2025-02-01", "end": "2025-02-14"},
    }]}
    summary = project_v1(raw)
    assert summary["tables"][0]["time_resolution"] == "hour"
    assert {item["dimension"]: item["columns"] for item in summary["joinable_keys"]} == {
        "date": ["observed_at"], "entity": [dimension], "record_key": ["row_id"], "category": ["status"]
    }
    assert summary["signals"][signal] == {
        "status": "observed_column", "columns": [{"table_id": "observations", "column": measure}],
        "known_in_advance": False,
    }
    assert summary["signals"]["sales"]["status"] == "not_identified"
    assert "record_key" not in summary["supported_grains"][0]["observed_dimensions"]
    assert project_v1(summary) == summary


def test_profiled_counts_add_an_action_grain_without_including_row_keys():
    raw = {"tables": [{
        "table_id": "checkins", "rows": 40,
        "columns": [
            {"name": "observed", "dtype": "object", "date_parse_ratio": .98, "is_monotonic_increasing": True,
             "median_step_seconds": 86400},
            {"name": "location_key", "dtype": "int", "cardinality_ratio": .1},
            {"name": "row_ref", "dtype": "uuid", "is_unique": True},
            {"name": "member_count", "dtype": "float64", "integer_like": True, "nonnegative": True},
            {"name": "net_count", "dtype": "float64", "integer_like": True, "nonnegative": False,
             "cardinality_ratio": .6},
            {"name": "sequence", "dtype": "int64", "cardinality_ratio": 1, "monotonic": True},
        ],
        "observation_period": {"start": "2025-02-01", "end": "2025-02-14"},
    }]}
    summary = project_v1(raw)
    assert summary["tables"][0]["time_resolution"] == "day"
    assert [ref["column"] for ref in summary["signals"]["count"]["columns"]] == ["member_count"]
    assert [ref["column"] for ref in summary["signals"]["numeric_measure"]["columns"]] == ["net_count"]
    by_kind = {option["kind"]: option for option in summary["decision_opportunities"]}
    aggregate = by_kind["aggregate_to_action_grain"]
    assert aggregate["grouping_keys_to_check"] == {"date": ["observed"], "entity": ["location_key"]}
    assert [entry["column"] for entry in aggregate["measure_columns"]] == ["member_count"]
    assert project_v1(summary) == summary


def test_source_profiler_and_broker_project_only_approved_aggregate_shapes(tmp_path):
    path = tmp_path / "loading.csv"
    path.write_text(
        "clock,station_key,row_key,inspection_count,case_status,target\n"
        "2025-02-01T00:00:00+00:00,private_station_a,1,4,flag_a,.1\n"
        "2025-02-01T01:00:00+00:00,private_station_a,2,4,flag_b,.2\n"
        "2025-02-01T02:00:00+00:00,private_station_a,3,7,flag_b,.3\n"
        "2025-02-01T03:00:00+00:00,private_station_b,4,3,flag_a,.4\n",
        encoding="utf-8",
    )
    sources = {"loading": path}
    assert all("column_profile" not in col for col in inspect_sources(sources)["tables"][0]["columns"])
    raw = inspect_sources(sources, include_missing_rates=True)
    raw["tables"][0]["columns"][1]["column_profile"]["sample"] = "PRIVATE_ROW_VALUE"
    raw["tables"][0]["columns"].extend([
        {"name": "sealed_number", "dtype": "integer", "is_unique": True},
        {"name": "operational_code", "dtype": "integer",
         "column_profile": {"split": "holdout", "is_unique": True}},
    ])
    root = project_root() / "prompts"
    scope = RoleScope("structural-case", "test-episode", "consultation", "CONSULTING")
    artifact = RoleArtifact.freeze("profile", "data_profile", scope.case_id, scope.episode_id,
                                   frozenset({scope.actor}), raw)

    def projected(release):
        context = ContextBuilder(release).build(scope, (artifact,))
        return json.loads(context.messages[1][1])["artifacts"][0]["content"]

    summary = projected(PromptRelease.load(root))
    table, = summary["tables"]
    fields = {col["name"]: col for col in table["columns"]}
    assert table["time_resolution"] == "hour"
    assert "sealed_number" not in fields
    assert fields["target"]["availability"] == "after_outcome"
    assert "column_profile" not in fields["target"]
    assert "column_profile" not in fields["operational_code"]
    assert fields["row_key"]["column_profile"]["cardinality"] == "unique"
    assert fields["station_key"]["column_profile"]["cardinality"] == "repeated"
    assert summary["signals"]["count"]["columns"] == [{"table_id": "loading", "column": "inspection_count"}]
    assert summary == build_data_capability_summary(summary)
    assert all(value not in str(summary) for value in ("private_station", "flag_a", "flag_b", "PRIVATE_ROW_VALUE",
                                                       "distinct_count", "cardinality_ratio", "median_step_seconds"))

    archived = projected(PromptRelease.load(root, version="2.4.0"))
    assert "count" not in archived["signals"]
    assert archived["tables"][0]["time_resolution"] == "unknown"
    assert all("column_profile" not in col for col in archived["tables"][0]["columns"])


def test_repeated_and_unique_versions_of_the_same_key_supply_a_lookup_candidate():
    observations = {"table_id": "observations", "columns": [
        {"name": "observed_at", "dtype": "date"},
        {"name": "route_key", "dtype": "string", "cardinality_ratio": .2},
    ]}
    lookup = {"table_id": "routes", "columns": [
        {"name": "route_key", "dtype": "string", "is_unique": True},
        {"name": "city_code", "dtype": "string"},
    ]}
    result = project_v1({"tables": [observations, lookup]})
    assert result["supported_grains"][0]["candidate_lookups"] == [
        {"lookup_table": "routes", "left_column": "route_key", "right_column": "route_key",
         "adds_dimension": "region"}
    ]
    options = result["enrichment_opportunities"]
    assert any(option["category"] == "traffic_mobility" and option["status"] == "candidate_via_lookup"
               for option in options)
    assert project_v1(result) == result
