"""Only local, generated intake. No provider, learning, or official evaluation."""

import csv
import json
import os

import pytest

from harness import _pipeline_intake as intake, pipeline
from harness.broker import BrokerError, TransportResult
from harness.broker.capabilities import build_data_capability_summary
from harness.broker.dot_assisted_transport import DotAssistedTransport
from harness.paths import project_root


pytestmark = pytest.mark.local_contract
BAD_HEADERS = ("Gauge: Device: status", "private/archive/credentials")
GOOD_HEADERS = ("measured_on", "Demand")


class InspectFirstConsultation:
    live = False

    def __init__(self):
        self.contexts = []

    def run_spec(self):
        return {"provider": "scripted", "model": "synthetic-profile-check"}

    def send(self, context):
        self.contexts.append(context)
        assert context.role == "consultation"
        return TransportResult("not_configured")  # Stop on first request: no pretend LLM answer.


def source(path, columns):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows([[i + j for j in range(len(columns))] for i in range(20)])
    return path.read_bytes()


def invoke(tmp_path, columns, *, required=()):
    path = tmp_path / "source.csv"
    raw = source(path, columns)
    run = tmp_path / "run"
    run.mkdir()
    service = InspectFirstConsultation()
    kwargs = dict(source_paths={"input": path}, primary_table="input", output_dir=run, root=project_root(),
                  service_client=service, customer_client=lambda _: "Describe the observed relationship.",
                  offline=True, required_source_columns=required)
    return path, raw, run, service, kwargs


def test_unshareable_physical_names_are_projected_out_of_actual_consultation(tmp_path):
    path, raw, run, service, kwargs = invoke(tmp_path, (*GOOD_HEADERS, *BAD_HEADERS))
    with pytest.raises(BrokerError) as stop:
        intake.run_intake(**kwargs)
    assert stop.value.transport_status == "not_configured"
    context, = service.contexts
    body = json.loads(context.messages[1][1])
    profile = next(a["content"] for a in body["artifacts"] if a["artifact_id"] == "data-profile")
    hint = next(a["content"] for a in body["artifacts"] if a["artifact_id"] == "ontology-hint")
    assert [col["name"] for col in profile["tables"][0]["columns"]] == list(GOOD_HEADERS)
    assert hint == {"omitted_column_count": 2}
    assert all(name not in repr(context.messages) for name in BAD_HEADERS)
    proof = json.loads((run / "01_profile/role_column_visibility.json").read_bytes())
    assert proof == {"schema_version":"role-column-visibility.v1", "omitted_column_count": 2}
    assert path.read_bytes() == raw
    assert not (run / "04_package").exists() and not (run / "07_design_run").exists()


@pytest.mark.parametrize("generated_key", [False, True])
def test_no_shareable_names_stop_before_consultation(tmp_path, generated_key):
    kept = ("observation_id",) if generated_key else ()
    _, _, run, service, kwargs = invoke(tmp_path, (*BAD_HEADERS, *kept))
    kwargs["derived_source_columns"] = kept
    with pytest.raises(BrokerError) as stop:
        intake.run_intake(**kwargs)
    assert stop.value.reason == "no_role_visible_columns"
    assert service.contexts == []
    assert json.loads((run / "01_profile/role_column_visibility.json").read_bytes())["omitted_column_count"] == 2


@pytest.mark.parametrize("key", ["target_col", "feature_cols"])
def test_explicit_physical_scope_never_falls_back_when_a_column_is_omitted(tmp_path, monkeypatch, key):
    path = tmp_path / "source.csv"
    source(path, (*GOOD_HEADERS, *BAD_HEADERS))
    service = InspectFirstConsultation()
    run = tmp_path / "run"
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "fresh-ledger"))
    cfg = {"split_mode":"kfold",
           key: BAD_HEADERS[0] if key == "target_col" else [BAD_HEADERS[0]]}
    with pytest.raises(BrokerError) as stop:
        pipeline.run_pipeline(data=path, output_dir=run, config=cfg, service_client=service,
                              customer_client=lambda _: "Keep the required columns.",
                              offline=True, evaluate_holdout=False)
    assert stop.value.reason == "required_role_column_omitted"
    assert not service.contexts
    status = json.loads((run / "pipeline_summary.json").read_bytes())
    assert status["stages"]["reserve_data"]["status"] == "completed"
    assert status["stages"]["intake"]["status"] == "failed"
    assert not (run / "02_consultation/design_agreement.json").exists()
    assert not (run / "04_package").exists() and not (run / "07_design_run").exists()
    assert not (tmp_path / "fresh-ledger" / "holdouts").exists()


def test_broker_direct_inputs_remain_strict():
    with pytest.raises(ValueError, match="Invalid metadata identifier"):
        build_data_capability_summary({"tables": [{"table_id": "input", "columns": [BAD_HEADERS[1]]}]})


@pytest.mark.skipif(os.name != 'posix', reason='This temporary mailbox test uses POSIX private mode')
def test_small_mailbox_request_limit_unchanged_when_profile_is_projected(tmp_path):
    mailbox = tmp_path / "mailbox"
    mailbox.mkdir(mode=0o700)
    transport = DotAssistedTransport(mailbox, project_id="0" * 32, max_calls=1, max_seconds=60,
                                     max_request_bytes=1024)
    from harness.broker.context import RoleContext
    request = RoleContext((("system", "Bounded"), ("user", json.dumps({"schema":"x" * 2048}))),
                          "consultation", "ConsultationStep", "{}")
    assert transport.send(request).status != "completed"
    assert transport.initial_state()["calls"] == 0
