"""Synthetic descriptor-only source partitioning, with no external data access."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from harness import _pipeline_partition as partitioner
from harness.source_intake_reservation import ApprovedSource, SourceIntakeLedger

pytestmark = pytest.mark.local_contract

TRAIN = b"x,y\r\n1,10\r\n2,20\r\n3,30\r\n4,40\r\n5,50\r\n"
RAW = b"x,y\r\n6,60\r\n"
NORMALIZED = b"x,y\n6,60\n"


def _sha(value):
    return sha256(value).hexdigest()


@pytest.fixture
def admitted(tmp_path):
    # Only generated synthetic test-body hashes in trusted metadata. No file
    # representing the external holdout lives in the research workspace.
    evaluator = tmp_path / "evaluator-metadata"
    evaluator.mkdir()
    store = SourceIntakeLedger.initialize(evaluator / "intake.sqlite")
    source = ApprovedSource("example:family", "edition", ("example:alias",),
                            "https://publisher.example/test.csv",
                            _sha(b"approved descriptor"), _sha(b"normalizer"))
    receipt = store.commit(source, store.reserve(source), retrieved_locator=source.locator,
                           raw_sha256=_sha(RAW), normalized_sha256=_sha(NORMALIZED),
                           custody_artifact_sha256=_sha(b"synthetic sealed custody object"))
    data = tmp_path / "train.csv"
    data.write_bytes(TRAIN)
    return data, store, receipt


def _options(store, receipt):
    return dict(split_mode="kfold", defer_external_holdout=True, external_holdout_ledger=store,
                external_holdout_receipt=receipt, holdout_sha256=receipt.normalized_sha256)


def test_descriptor_partition_only_reads_and_preserves_entire_train(admitted, tmp_path, monkeypatch):
    data, store, receipt = admitted
    run = tmp_path / "research"
    original = partitioner.read_artifact_bytes
    reads = []

    def read(path, *args, **kwargs):
        reads.append(path)
        assert path == data
        return original(path, *args, **kwargs)

    monkeypatch.setattr(partitioner, "read_artifact_bytes", read)
    monkeypatch.setattr(partitioner, "_write_partitions", lambda *a, **k: pytest.fail("Holdout materialization"))
    monkeypatch.setattr(partitioner, "_validate_supplied_csv", lambda *a, **k: pytest.fail("Holdout inspection"))
    monkeypatch.setattr(partitioner, "_static_mask", lambda *a, **k: pytest.fail("Publisher TRAIN re-split"))
    part = partitioner.partition_dataset(data, run, **_options(store, receipt))
    assert reads == [data]
    assert part.holdout_path is None and part.holdout_sha256 == _sha(NORMALIZED)
    assert part.development_path == run / "05_splits" / "development.csv"
    assert part.development_path.read_bytes() == TRAIN
    assert part.metadata["development_rows"] == 5
    assert part.metadata["development_sha256"] == _sha(TRAIN)
    assert part.metadata["external_holdout_deferred"] is True
    assert part.metadata["external_holdout_descriptor_only"] is True
    assert part.metadata["source_intake_receipt_sha256"] == receipt.receipt_sha256
    assert part.metadata["holdout_rows"] is None and part.metadata["supplied_holdout"] is True
    assert "overlapping_holdout_rows" not in part.metadata
    assert "duplicate_group_columns" not in part.metadata
    assert [p.relative_to(run).as_posix() for p in run.rglob("*") if p.is_file()] == ["05_splits/development.csv"]
    metadata = json.dumps(part.metadata)
    for forbidden in (receipt.source.locator, receipt.source.family, receipt.source.aliases[0],
                      receipt.raw_sha256, receipt.custody_artifact_sha256, str(store.path), receipt.attempt_id):
        assert forbidden not in metadata


@pytest.mark.parametrize("bad", [
    {"external_holdout_ledger": None}, {"external_holdout_receipt": None},
    {"defer_external_holdout": False}, {"holdout_sha256": None},
    {"holdout_sha256": "0" * 64}, {"holdout_path": Path("not-a-real-holdout.csv")},
    {"external_holdout_receipt": {"normalized_sha256": _sha(NORMALIZED)}},
    {"duplicate_group_columns": ["x"]},
])
def test_descriptor_conflicts_reject_before_train_read(admitted, tmp_path, monkeypatch, bad):
    data, store, receipt = admitted
    monkeypatch.setattr(partitioner, "read_artifact_bytes", lambda *a, **k: pytest.fail("unexpected TRAIN read"))
    run = tmp_path / "research"
    with pytest.raises(ValueError, match="[Dd]escriptor-only"):
        partitioner.partition_dataset(data, run, **{**_options(store, receipt), **bad})
    assert not run.exists()


def test_forged_receipt_or_wrong_existing_store_pin_rejects_before_train_read(admitted, tmp_path, monkeypatch):
    data, store, receipt = admitted
    monkeypatch.setattr(partitioner, "read_artifact_bytes", lambda *a, **k: pytest.fail("unexpected TRAIN read"))
    wrong_pin = SourceIntakeLedger(store.path, "0" * 32)
    replacement = SourceIntakeLedger.initialize(tmp_path / "other.sqlite")
    for candidate_store, candidate_receipt in ((wrong_pin, receipt), (replacement, receipt),
            (store, replace(receipt, raw_sha256=_sha(b"other"))),
            (store, replace(receipt, custody_artifact_sha256=_sha(b"other"))),
            (store, replace(receipt, source=replace(receipt.source, edition="wrong")))):
        run = tmp_path / "research"
        with pytest.raises(ValueError, match="committed source intake receipt|descriptor conflict"):
            partitioner.partition_dataset(data, run, **_options(candidate_store, candidate_receipt))
        assert not run.exists()


@pytest.mark.parametrize("body", [RAW, NORMALIZED])
def test_development_matches_either_sealed_raw_or_normalized_content(admitted, tmp_path, body):
    data, store, receipt = admitted
    data.write_bytes(body)
    run = tmp_path / "research"
    with pytest.raises(ValueError, match="matches the sealed holdout"):
        partitioner.partition_dataset(data, run, **_options(store, receipt))
    assert not run.exists()


def test_descriptor_dto_and_legacy_path_operations_cannot_materialize_holdout(admitted, tmp_path, monkeypatch):
    data, store, receipt = admitted
    part = partitioner.partition_dataset(data, tmp_path / "research", **_options(store, receipt))
    monkeypatch.setattr(partitioner, "read_artifact_bytes", lambda *a, **k: pytest.fail("unexpected path read"))
    assert partitioner.group_development_copies(part) == part
    with pytest.raises(ValueError, match="Indexing requires"):
        partitioner.index_observations(part)
    with pytest.raises(ValueError, match="duplicate-group"):
        partitioner.group_development_copies(replace(part, metadata={**part.metadata, "duplicate_group_columns": ["x"]}))
    with pytest.raises(ValueError, match="duplicate-group"):
        partitioner.group_development_copies(replace(part, metadata={**part.metadata, "duplicate_unit_col": "dupe"}))
    with pytest.raises(ValueError, match="differs from the frozen registration"):
        partitioner._deferred_external_inputs(part, None, None, {})
    with pytest.raises(ValueError, match="differs from the frozen registration"):
        partitioner._deferred_external_inputs(part, Path("fake.csv"), None, {})
    with pytest.raises(ValueError, match="requires a verified descriptor-only"):
        replace(part, metadata={k: v for k, v in part.metadata.items() if k != "source_intake_receipt_sha256"})
    with pytest.raises(ValueError, match="requires a verified descriptor-only"):
        replace(part, metadata={k: v for k, v in part.metadata.items() if k != "external_holdout_descriptor_only"})
    with pytest.raises(ValueError, match="cannot have a research-workspace path"):
        replace(part, holdout_path=Path("fake.csv"))


def test_existing_attachment_guard_rejects_selected_asof_sources_without_holdout_path(admitted, tmp_path, monkeypatch):
    from harness import _pipeline_intake as intake_module

    data, store, receipt = admitted
    part = partitioner.partition_dataset(data, tmp_path / "research", **_options(store, receipt))
    dummy_intake = SimpleNamespace(agreement={"handoff": {}, "consultation_receipt": {}, "transcript": []},
                                  primary_table="data")
    monkeypatch.setattr(intake_module, "bind_studio_customer_decision", lambda *a, **k: SimpleNamespace(
        terms={"outcome_columns": [{"table_id": "data", "column": "y"}]}))
    monkeypatch.setattr(intake_module, "_attachment_sources", lambda *a, **k: [object()])
    monkeypatch.setattr(intake_module, "_assemble_attachment", lambda *a, **k: pytest.fail("ASOF materialization"))
    with pytest.raises(ValueError, match="judge-side ASOF materializer"):
        intake_module.attach_modeling_tables(dummy_intake, part, output_dir=tmp_path / "research",
                                             outcome_bindings={"y": (("data", "y"),)}, approved_inputs=["x"])
    monkeypatch.setattr(intake_module, "_attachment_sources", lambda *a, **k: [])
    preserved = intake_module.attach_modeling_tables(dummy_intake, part, output_dir=tmp_path / "research",
                                                       outcome_bindings={"y": (("data", "y"),)}, approved_inputs=["x"])
    assert preserved.holdout_path is None and preserved.holdout_sha256 == part.holdout_sha256
    assert preserved.development_path.read_bytes() == TRAIN
    assert preserved.metadata["outcome_sources"] == {"y": {"table_id": "data", "column": "y"}}


def test_descriptor_parquet_not_supported_without_read(admitted, tmp_path, monkeypatch):
    data, store, receipt = admitted
    monkeypatch.setattr(partitioner, "read_artifact_bytes", lambda *a, **k: pytest.fail("unexpected TRAIN read"))
    with pytest.raises(ValueError, match="CSV development input"):
        partitioner.partition_dataset(data.with_suffix(".parquet"), tmp_path / "research", **_options(store, receipt))


def test_descriptor_does_not_infer_clock_or_split_from_date_like_values(admitted, tmp_path, monkeypatch):
    data, store, receipt = admitted
    train = b"label,irrelevant_date,x,y\r\nA,2024-01-01,1,10\r\nB,2024-01-02,2,20\r\n"
    data.write_bytes(train)
    opts = _options(store, receipt)
    with monkeypatch.context() as patch:
        patch.setattr(partitioner, "read_artifact_bytes", lambda *a, **k: pytest.fail("unregistered semantics read TRAIN"))
        with pytest.raises(ValueError, match="explicit registered split mode"):
            partitioner.partition_dataset(data, tmp_path / "unregistered", **{**opts, "split_mode": None})
        with pytest.raises(ValueError, match="explicit split clock, origin"):
            partitioner.partition_dataset(data, tmp_path / "missing-origin", **{**opts,
                "split_mode": "chronological", "time_column": "irrelevant_date", "holdout_start": "2024-02-01"})
    part = partitioner.partition_dataset(data, tmp_path / "static", **opts)
    assert part.time_column is None and part.holdout_start is None
    assert part.metadata["strategy"] == "kfold"
    assert part.development_path.read_bytes() == train


def test_descriptor_chronological_requires_mature_full_train(admitted, tmp_path):
    data, store, receipt = admitted
    train = b"date,y\r\n2024-01-01,10\r\n2024-01-02,20\r\n"
    data.write_bytes(train)
    opts = {**_options(store, receipt), "split_mode": "chronological", "time_column": "date",
            "origin_column": "date", "target_maturity_days": 0, "target": "y"}
    with pytest.raises(ValueError, match="registered holdout_start"):
        partitioner.partition_dataset(data, tmp_path / "missing-cutoff", **opts)
    with pytest.raises(ValueError, match="partitioned and mature"):
        partitioner.partition_dataset(data, tmp_path / "crossing", **opts, holdout_start="2024-01-02")
    part = partitioner.partition_dataset(data, tmp_path / "valid", **opts, holdout_start="2024-01-03")
    assert part.development_path.read_bytes() == train
    assert part.metadata["development_rows"] == 2 and part.metadata["crossing_rows_excluded"] == 0
    assert part.holdout_path is None
