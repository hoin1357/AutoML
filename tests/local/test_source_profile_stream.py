import csv
from dataclasses import replace
from hashlib import sha256
import json

import pytest

from harness.model_lab import _source_profile, onboard, rows


@pytest.mark.parametrize("statistics", [False, True])
def test_streaming_profile_matches_small_csv_across_batches(tmp_path, monkeypatch, statistics):
    plan = _source_profile.plan_resources(0, 12)
    monkeypatch.setattr(_source_profile, "plan_resources", lambda *a, **kw: replace(plan, batch_rows=2))
    path = tmp_path / "development.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["code", "numeric", "date", "time", "id", "flag", "ones", "empty", "note", "target"])
        writer.writerows([
            ["1", "3", "2025-01-01", "2025-01-01T09:00+09:00", 5, 0, "", "", "PRIVATE\r\nROW", 10],
            ["1.0", "3.00", "", "2025-01-01T00:00Z", 4, "1.0", "", " ", "한글", 20],
            ["0001", "-0.5", "2025-01-03", "2025-01-01T00:00:00.000009Z", 6, 1, "x", "", "한글", 30],
            ["1", "3", "2025-01-06", "2025-01-02T00:00:00+00:00", 2, "0.0", "", "", "NA", 40],
            ["01", "1e2", "2025-01-10", "2025-01-01T00:00:00Z", 1, "", "", "", "NaN", 50],
        ])
    sources = {"sales": path}
    expected = onboard.inspect_sources(sources, include_missing_rates=statistics)
    streamed = onboard.inspect_sources(sources, include_missing_rates=statistics, stream=True)
    assert streamed == expected
    assert "PRIVATE" not in json.dumps(streamed)
    assert "column_profile" not in streamed["tables"][0]["columns"][-1]


def test_stream_unbounded_by_snapshot_limits_only_for_trusted_profile(tmp_path, monkeypatch):
    path = tmp_path / "development.csv"
    raw = b"code,value\n" + b"001,1\n" * 500_000 + b"002,8\n"
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="row limit"):
        onboard.inspect_sources({"sales": path})
    monkeypatch.setattr(rows, "MAX_BYTES", 128)
    with pytest.raises(ValueError, match="size"):
        onboard._load_sources({"sales": path})
    profile = onboard.inspect_sources({"sales": path}, include_missing_rates=True, stream=True)["tables"][0]
    assert profile["rows"] == 500_001 and profile["sha256"] == sha256(raw).hexdigest()
    assert [col["column_profile"]["distinct_count"] for col in profile["columns"]] == [2, 2]


@pytest.mark.parametrize("name", ["holdout.csv", "sealed.csv", "test.csv", "holdout/development.csv",
                                  "sealed/development.csv", "hold_out/development.csv"])
def test_stream_rejects_held_sources_before_open(tmp_path, name):
    with pytest.raises(ValueError, match="Only development sources"):
        onboard.inspect_sources({"sales": tmp_path / name}, include_missing_rates=True, stream=True)


@pytest.mark.parametrize("raw", [b"a,A\n1,2\n", b"a,b\n1,2\n3\n", b"x\n", b'x\n"broken', b"x\n\x80"])
def test_stream_rejects_malformed_csv(tmp_path, raw):
    path = tmp_path / "development.csv"
    path.write_bytes(raw)
    with pytest.raises(ValueError):
        onboard.inspect_sources({"sales": path}, include_missing_rates=True, stream=True)
