"""Studio lookup keys are explicit, ordered, and identical across storage paths."""

import hashlib
from types import SimpleNamespace

import pandas as pd
import pytest

from harness import studio_overview, studio_worker
from harness.contracts.common import canonical_sha256
from harness.studio_desktop import input_name, source_name


pytestmark = pytest.mark.local_contract


def source_project(tmp_path, right="registry_code,zone\n01,North\n1,South\n"):
    src = tmp_path / "sources"
    src.mkdir()
    (src / "0.csv").write_text("district_code,condition\n01,wet\n02,dry\n1,wet\n01,frozen\n", encoding="utf-8")
    (src / "1.csv").write_text(right, encoding="utf-8")
    tables = [
        {"columns": ["district_code", "condition"], "rows": 4, "dates": [], "ids": []},
        {"columns": ["registry_code", "zone"], "rows": 2, "dates": [], "ids": []},
    ]
    return {"source_profile": {"tables": tables, "files": ["survey.csv", "register.csv"], "id": "draft"},
            "desktop": False}


def proposal(unmatched="keep"):
    return {"strategy": "join", "indices": [0, 1], "options": {"mode": "static"},
            "join_keys": [{"table": 2, "left_on": "district_code", "right_on": "registry_code",
                           "unmatched": unmatched}]}


def read_rows(path):
    frame = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, dtype=str, keep_default_na=False)
    return frame.astype(str).values.tolist()


@pytest.mark.parametrize("disk", [False, True])
def test_typed_lookup_keeps_order_missing_base_rows_and_key_spelling(tmp_path, monkeypatch, disk):
    from harness import studio_desktop
    meta = source_project(tmp_path)
    if disk:
        meta["desktop"] = True
        monkeypatch.setattr(studio_desktop, "plan_resources", lambda *_args, **_kw: SimpleNamespace(use_disk=True))
    picked = proposal()
    info, cfg = studio_overview.prepare_choice(tmp_path, meta, picked)
    path = tmp_path / input_name(info)
    assert path.suffix == (".parquet" if disk else ".csv")
    assert info["rows"] == 4 and info["columns"] == ["district_code", "condition", "zone"]
    assert read_rows(path) == [["01", "wet", "North"], ["02", "dry", ""],
                               ["1", "wet", "South"], ["01", "frozen", "North"]]
    audit = dict(info["join_receipt"])
    assert audit.pop("binding_sha256") == canonical_sha256(audit)
    assert audit["join_keys"] == picked["join_keys"]
    assert audit["base_table"] == 1 and audit["rows"] == 4
    assert audit["joined_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert audit["source_sha256"] == {
        str(index + 1): hashlib.sha256(
            (tmp_path / "sources" / source_name(index, table)).read_bytes()
        ).hexdigest()
        for index, table in enumerate(meta["source_profile"]["tables"])
    }


@pytest.mark.parametrize("disk", [False, True])
@pytest.mark.parametrize(("right", "unmatched"), [
    ("registry_code,zone\n01,North\n01,Other\n", "keep"),
    ("registry_code,zone\n01,North\n ,Other\n", "keep"),
    ("registry_code,zone\n01,North\n1,South\n", "reject"),
    ("registry_code,zone\n", "keep"),
])
def test_typed_lookup_fails_transactionally_on_unsafe_keys_or_required_match(tmp_path, monkeypatch, disk,
                                                                            right, unmatched):
    from harness import studio_desktop
    meta = source_project(tmp_path, right)
    if disk:
        meta["desktop"] = True
        monkeypatch.setattr(studio_desktop, "plan_resources", lambda *_args, **_kw: SimpleNamespace(use_disk=True))
    with pytest.raises(ValueError):
        studio_overview.prepare_choice(tmp_path, meta, proposal(unmatched))
    assert not (tmp_path / "input.csv").exists() and not (tmp_path / "input.parquet").exists()
    assert (tmp_path / "sources" / "1.csv").read_text(encoding="utf-8") == right


@pytest.mark.parametrize("invalid", [
    {"table": 1}, {"right_on": "zone " + "unknown"}, {"left_on": "registry_code"}, {"unmatched": "drop"},
])
def test_invalid_key_plan_never_reaches_materialization(tmp_path, monkeypatch, invalid):
    meta = source_project(tmp_path)
    reply = proposal()
    reply["join_keys"][0].update(invalid)
    monkeypatch.setattr(studio_overview, "prepare_selected",
                        lambda *_args, **_kw: pytest.fail("Unvalidated plan reached the materializer."))
    with pytest.raises(ValueError):
        studio_overview.prepare_choice(tmp_path, meta, reply)


def test_legacy_single_common_key_inference_retains_strict_match(tmp_path):
    meta = source_project(tmp_path, "district_code,zone\n01,North\n1,South\n")
    meta["source_profile"]["tables"][1]["columns"][0] = "district_code"
    old = {"strategy": "join", "indices": [0, 1], "options": {"mode": "static"}}
    with pytest.raises(ValueError, match="연결할 수 없는"):
        studio_overview.prepare_choice(tmp_path, meta, old)
    (tmp_path / "sources" / "1.csv").write_text("district_code,zone\n01,North\n02,West\n1,South\n",
                                                encoding="utf-8")
    info, _ = studio_overview.prepare_choice(tmp_path, meta, old)
    assert info["rows"] == 4 and "join_receipt" not in info


def test_untyped_different_names_still_require_an_explicit_plan(tmp_path):
    meta = source_project(tmp_path)
    old = {"strategy": "join", "indices": [0, 1], "options": {"mode": "static"}}
    with pytest.raises(ValueError, match="Incompatible table schemas"):
        studio_overview.prepare_choice(tmp_path, meta, old)

def test_worker_does_not_replace_a_declared_lookup_with_a_single_table(tmp_path):
    from test_studio_worker import RecordingTransport, _preview
    meta = source_project(tmp_path)
    meta.update(message="서로 다른 이름의 열로 연결해서 보조 자료도 씁니다.", max_tokens=1000, max_seconds=100)
    service = RecordingTransport([
        _preview(strategy="join", suggested=[1, 2], roles=["main", "lookup"], mode="static", origin="", settled="",
                 join_keys=proposal("reject")["join_keys"]),
        _preview(strategy="single", roles=["main", "other"], mode="static", origin="", settled=""),
    ])
    session = studio_worker._Session(tmp_path, meta, service, {"tokens": 0, "messages": []})
    with pytest.raises(studio_worker._Stopped):
        session.select_tables()
    assert len(service.contexts) == 2
    assert "join_keys" in service.contexts[0].schema_json
    assert "단일 표로 바꾸지 않는다" in service.contexts[1].messages[1][1]
    assert not (tmp_path / "input.csv").exists()
    assert (tmp_path / "sources/0.csv").is_file() and (tmp_path / "sources/1.csv").is_file()
