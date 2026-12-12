import hashlib
import json

import pandas as pd
import pytest

from harness.service_ontology.enrichment import (
    ApprovedLocalTable, build_enriched_asof_frame, enrich_ontology, export_enriched_asof_csv,
)
from harness.service_ontology.catalog import SourceTable
from test_ontology_enrichment import _ontology, _reference


pytestmark = pytest.mark.local_contract


def _approval(tmp_path, **changes):
    path = tmp_path / "approved.csv"
    path.write_text(
        "site,service_day,published,received,score,code,notes\n"
        "001,2024-07-04,2024-07-01T00:00:00Z,2024-07-01T01:00:00Z,2,04,private\n"
        "001,2024-07-04,2024-07-02T00:00:00Z,2024-07-03T01:00:00Z,8,07,private\n"
        "001,2024-07-04,2024-07-01T10:00:00Z,2024-07-04T01:00:00Z,3,06,private\n"
        "001,2024-07-05,2024-07-02T00:00:00Z,2024-07-02T01:00:00Z,50,10,private\n"
        "1,2024-07-04,2024-07-02T00:00:00Z,2024-07-02T01:00:00Z,60,12,private\n",
        encoding="utf-8",
    )
    return ApprovedLocalTable(**{
        "table_id": "local-calendar", "path": str(path),
        "expected_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "left_on": ["site_id"], "right_on": ["site"],
        "left_effective_day_col": "decision_day", "right_effective_day_col": "service_day",
        "published_at_col": "published", "received_at_col": "received",
        "columns": ["score", "code"], "text_columns": ["code"], "timezone": "America/New_York",
        "source_identifiers": ["https://source.example.com/data"],
        "base_entity": "decision", **changes,
    })


def test_local_approval_uses_effective_day_and_both_clocks_and_records_versions(tmp_path):
    approval = _approval(tmp_path)
    ontology = enrich_ontology(_ontology(), tmp_path, offline=True)
    base = tmp_path / "base.csv"
    base.write_text(
        "site_id,decision_day,origin\n"
        "001,2024-07-05T01:00:00Z,2024-07-03T00:59:59.999999999Z\n"
        "001,2024-07-04,2024-07-03T01:00:00Z\n"
        "001,2024-07-04,2024-07-04T02:00:00Z\n"
        "001,2024-07-04,2024-07-01T00:59:59.999999999Z\n"
        "001,2024-07-05,2024-07-02T01:00:00Z\n",
        encoding="utf-8",
    )
    result = export_enriched_asof_csv(
        base, ontology, tmp_path, approved_local_tables=[approval], required_sources=["local-calendar"],
    )
    with open(result["features"], encoding="utf-8") as fd:
        features = pd.read_csv(fd, dtype="string")
    assert features["site_id"].tolist() == ["001"] * 5
    assert features["local-calendar__score"].fillna("").tolist() == ["2", "8", "8", "", "50"]
    assert features["local-calendar__code"].fillna("").tolist() == ["04", "07", "07", "", "10"]
    assert not any("notes" in name for name in features.columns)
    with open(result["receipt"], encoding="utf-8") as fd:
        receipt = json.load(fd)
    assert receipt["schema_version"] == "external-asof-attachment.v2"
    assert receipt["source_hashes"]["local-calendar"] == approval.expected_sha256
    join, = receipt["join_lineage"]
    assert join["matched_rows"] == 4
    assert join["missing_rows"] == 1
    assert join["match_rate"] == 0.8
    assert join["future_leakage_rows"] == 0
    assert join["availability_clock_kind"] == "publication_and_receipt"
    assert [version["source_row"] for version in join["selected_versions"]] == [1, 2, 4]
    assert [version["matched_rows"] for version in join["selected_versions"]] == [1, 2, 1]
    assert join["selected_versions"][1]["received_at"] == "2024-07-03T01:00:00Z"

    rejected = enrich_ontology(ontology, tmp_path, offline=True, rejected_external_tables=[approval.table_id])
    with pytest.raises(ValueError, match="explicitly rejected"):
        export_enriched_asof_csv(base, rejected, tmp_path, approved_local_tables=[approval])
    # A previously published receipt cannot validate against the new ontology.
    assert hashlib.sha256((tmp_path / "enriched_ontology.json").read_bytes()).hexdigest() != (
        receipt["enriched_ontology_sha256"]
    )


@pytest.mark.parametrize("conditions", [
    {"rejected_sources": ["local_calendar"]},
    {"rejected_external_tables": ["approved.csv"]},
    {"rejected_sources": ["example.com"]},
    {"design_agreement": {"handoff": {"decision_terms": {
        "rejected_external_tables": ["https://source.example.com/data"],
    }}}},
])
def test_rejected_local_tables_fail_even_if_file_is_missing(tmp_path, conditions):
    approval = _approval(tmp_path)
    (tmp_path / "approved.csv").unlink()
    with pytest.raises(ValueError, match="explicitly rejected"):
        build_enriched_asof_frame(pd.DataFrame(), _ontology(), tmp_path,
                                  approved_local_tables=[approval], **conditions)


def test_local_alias_cannot_restore_a_rejected_inventory_table(tmp_path):
    approval = _approval(tmp_path, source_identifiers=["third party calendar"])
    ontology = _ontology(_reference("public_holidays", reference_id="calendar-ref", name="third party calendar"))
    ontology.inventory.append(SourceTable(
        table_id="provisioned-calendar", source_url="https://provider.example.org/calendar",
        asset="provider-calendar.csv", table="Documented calendar", status="documented",
        grain="One edition per date", external_reference_id="calendar-ref",
    ))
    (tmp_path / "approved.csv").unlink()
    with pytest.raises(ValueError, match="explicitly rejected"):
        build_enriched_asof_frame(
            pd.DataFrame(), ontology, tmp_path, approved_local_tables=[approval],
            rejected_external_tables=["provisioned-calendar"],
        )


def test_local_approval_rejects_replaced_csv_and_naive_clocks(tmp_path):
    approval = _approval(tmp_path)
    path = tmp_path / "approved.csv"
    path.write_text(path.read_text(encoding="utf-8").replace("2024-07-01T00:00:00Z", "2024-07-01T00:00:00"),
                    encoding="utf-8")
    base = pd.DataFrame({"site_id": ["001"], "decision_day": ["2024-07-04"], "origin": ["2024-07-02T00:00:00Z"]})
    with pytest.raises(ValueError, match="expected SHA-256"):
        build_enriched_asof_frame(base, _ontology(), tmp_path, approved_local_tables=[approval])
    refreshed = approval.model_copy(update={"expected_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    with pytest.raises(ValueError, match="timezone-aware"):
        build_enriched_asof_frame(base, _ontology(), tmp_path, approved_local_tables=[refreshed])


@pytest.mark.parametrize(("kind", "omitted", "clock"), [
    ("publication", "received_at_col", "published"),
    ("receipt", "published_at_col", "received"),
])
def test_single_approved_clock_is_labeled_and_requires_offset(tmp_path, kind, omitted, clock):
    approval = _approval(tmp_path, **{omitted: None, "columns": ["score"], "text_columns": []})
    first = f"2024-07-01T0{int(kind == 'receipt')}:00:00Z"
    base = pd.DataFrame({
        "site_id": ["001"], "decision_day": ["2024-07-04"], "origin": [first],
    })
    joined = build_enriched_asof_frame(base, _ontology(), tmp_path, approved_local_tables=[approval])
    lineage, = joined.join_lineage
    version, = lineage["selected_versions"]
    assert lineage["availability_clock_kind"] == kind
    assert lineage["available_on_col"] == clock
    assert joined.frame.loc[0, "local-calendar__score"] == 2
    assert version["published_at"] == (first if kind == "publication" else None)
    assert version["received_at"] == (first if kind == "receipt" else None)

    path = tmp_path / "approved.csv"
    path.write_text(path.read_text(encoding="utf-8").replace(first, first.removesuffix("Z")), encoding="utf-8")
    refreshed = approval.model_copy(update={"expected_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    with pytest.raises(ValueError, match="timezone-aware"):
        build_enriched_asof_frame(base, _ontology(), tmp_path, approved_local_tables=[refreshed])
