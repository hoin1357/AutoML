"""Exercise operator-approved snapshots through the offline pipeline CLI."""

import csv
import json
from datetime import date, timedelta
from hashlib import sha256

import pytest

from harness.cli import main
from harness.contracts.common import canonical_sha256
from harness.model_lab import cli
from harness.model_lab.orchestration import context as design_context
from harness.service_ontology import enrichment
from test_consultation_design_binding import evidence
from test_ontology_harness import _property, _proposal
from test_ontology_search_eda import RecordingTransport, turn as eda_turn
from test_step5_run_pipeline import HOLDOUT_START, _config, _ontology_response, _read_json, _split_response, _write_dataset


pytestmark = pytest.mark.local_contract


def _write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return str(path)


@pytest.mark.parametrize("simulate_customer", [False, True], ids=["prepared-agreement", "customer-card"])
def test_offline_pipeline_attaches_only_customer_approved_published_versions(tmp_path, monkeypatch, simulate_customer):
    data = tmp_path / "events.csv"
    _write_dataset(data, model=False)
    rates = tmp_path / "rates.csv"
    with rates.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["region_day", "version_date", "released_at", "multiplier", "operator_note"])
        for index in range(80):
            day = date(2025, 1, 1) + timedelta(days=index)
            previous = day - timedelta(days=1)
            writer.writerow([day, day, f"{previous}T21:00:00Z", index + 2, "unregistered"])
            writer.writerow([day, day, f"{day}T01:00:00Z", 999, "unregistered"])
    rates_hash = sha256(rates.read_bytes()).hexdigest()
    local_tables = _write_json(tmp_path / "local.json", [{
        "table_id": "rates", "path": rates.name, "expected_sha256": rates_hash,
        "left_on": ["day"], "right_on": ["region_day"], "left_effective_day_col": "day",
        "right_effective_day_col": "version_date", "published_at_col": "released_at", "columns": ["multiplier"],
        "base_entity": "events",
    }])
    source_metadata = {
        "source_artifact_id": "data-profile",
        "tables": {"rates": {"source_url": "https://rates.example.org/daily", "license": "Operator-approved modeling use"}},
    }
    if simulate_customer:
        source_metadata["consultation_source_clocks"] = {
            "schema_version": "consultation-source-clock-facts.v1", "case_id": "events", "timezone": "UTC",
            "facts": [{
                "table_id": "rates", "valid_from": "2025-01-01", "valid_through": "2025-01-01",
                "published_on": "2024-12-31", "publication_kind": "press_release_date",
                "conservative_usable_at": "2025-01-01T00:00:00+00:00", "official_host": "rates.example.org",
                "source_url": "https://rates.example.org/daily", "evidence_kind": "publisher_file",
                "evidence_sha256": rates_hash,
            }],
        }
    metadata = _write_json(tmp_path / "metadata.json", source_metadata)
    prepared = evidence()
    terms = prepared["handoff"]["decision_terms"]
    terms["decision_time"] = "00:00 UTC"
    terms["accepted_external_tables"] = ["rates"]
    terms["signal_columns"].append({"table_id": "rates", "column": "multiplier"})
    calls = prepared["consultation_receipt"]["calls"]
    for call in calls:
        call["envelope"]["payload"]["decision_terms"] = terms
        call["envelope_sha256"] = canonical_sha256(call["envelope"])
    consultation = []
    customer = None
    if simulate_customer:
        offer, handoff = (call["envelope"]["payload"] for call in calls)
        offer.update(source_turn_ids=["customer-1"], data_evidence_ids=["data-profile"],
                     questions=["Accept this plan?"], open_questions=[])
        handoff.update(source_turn_ids=["customer-1", "customer-2"], data_evidence_ids=["data-profile"])
        consultation = [{"action": call["envelope"]["action"], "payload": call["envelope"]["payload"]} for call in calls]
        customer = RecordingTransport([
            {"action": "customer_turn", "payload": {"utterance": "Keep the original count and use released rates.",
                                                   "can_answer": True, "unknown_items": []}},
            {"action": "customer_turn", "payload": {"utterance": "Yes, proceed as proposed.", "can_answer": True,
                                                   "unknown_items": [], "scope_response": {
                                                       "proposal_turn_id": "consultation-1", "choice": "accept"}}},
        ])
        card = _write_json(tmp_path / "card.json", {"case_id": "events"})
        consultation_args = ["--customer-card", card, "--customer-provider", "openai", "--customer-model", "test"]
    else:
        agreement = _write_json(tmp_path / "agreement.json", {key: prepared[key] for key in (
            "handoff", "consultation_receipt", "transcript",
        )})
        consultation_args = ["--agreement", agreement]
    ontology = _ontology_response()
    payload = ontology["payload"]
    payload["entities"][0]["properties"].append(_property("day", role="key"))
    external = _proposal(with_external=True)["payload"]
    entity = external["entities"][1]
    entity.update(source_artifact_id="data-profile", source_table_id="rates",
                  key_columns=["region_day", "released_at"])
    payload["entities"].append(entity)
    [relationship] = external["relationships"]
    relationship.update(left_entity="events", expected_cardinality="one_to_many")
    payload["relationships"].append(relationship)
    [reference] = external["external_references"]
    reference["source_artifact_id"] = "data-profile"
    payload["external_references"].append(reference)
    transport = RecordingTransport([
        *consultation, ontology, _split_response(), eda_turn("read_file", path="search_data.csv", end_line=3),
        eda_turn("finish"), {"action": "deploy_rule"},
    ])
    transports = {"codex-cli": transport, "openai": customer}
    monkeypatch.setattr(cli, "_make_transport", lambda args, root: transports[args.provider])
    monkeypatch.setattr(design_context, "_runtime_context", lambda: ({}, [], "unavailable"))
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))

    def unexpected_http(*args, **kwargs):
        pytest.fail("--offline must skip enrichment HTTP")

    monkeypatch.setattr(enrichment, "fetch_https", unexpected_http)
    monkeypatch.setattr(enrichment, "fetch_pinned_https", unexpected_http)
    config = _config(model=False)
    config["feature_cols"].append("multiplier")
    output = tmp_path / "run"
    assert main([
        "run-pipeline", "--data", str(data), "--config", _write_json(tmp_path / "config.json", config),
        *consultation_args, "--approved-local-tables", local_tables, "--approved-source-metadata", metadata,
        "--provider", "codex-cli", "--model", "gpt-6.2-sol", "--max-attempts", "1",
        "--output-dir", str(output), "--offline", "--skip-holdout",
    ]) == 0

    summary = _read_json(output / "pipeline_summary.json")
    assert summary["status"] == "ready_for_holdout"
    assert summary["pre_holdout_recommendation"] == "deploy_rule"
    assert summary["deployment_recommendation"] is None
    assert summary["holdout"] == {"status": "skipped", "reason": "disabled"}
    report = _read_json(output / summary["stages"]["customer_report"]["json"])
    assert report["pre_holdout_recommendation"] == "deploy_rule"
    assert report["deployment_recommendation"] is None
    receipt = _read_json(output / "asof_receipt.json")
    assert receipt["approved_inputs"] == ["multiplier"]
    assert receipt["source_hashes"] == {"rates": rates_hash}
    assert receipt["join_lineage"][0]["future_leakage_rows"] == 0
    assert receipt["join_lineage"][0]["unmatched_rows"] == 0
    assert len(transport.contexts) == 5 + len(consultation)
    assert "operator_note" not in json.dumps([context.messages for context in transport.contexts])
    cut = (HOLDOUT_START - date(2025, 1, 1)).days
    for path, start, stop in (
        (output / "development_enriched.csv", 0, cut), (output / "private" / "holdout_enriched.csv", cut, 80),
    ):
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert [float(row["multiplier"]) for row in rows] == list(range(start + 2, stop + 2))
