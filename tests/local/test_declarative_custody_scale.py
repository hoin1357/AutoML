"""Synthetic-only scale admissions: no publisher/network or existing stores."""
from hashlib import sha256
import secrets

import pytest

from harness.model_lab import declarative_source_intake as intake
from harness.model_lab import declarative_source_vault as vault
from harness.model_lab.declarative_limits import LEGACY_MAX_DATA_BYTES, MAX_DATA_BYTES, MAX_ROWS
from harness.source_intake_reservation import ApprovedSource, SourceIntakeLedger, SourceIntakeReceipt


def _source(plan):
    return ApprovedSource("synthetic:scale", "synthetic:1", (), "https://example.invalid/invented",
                          "d"*64, plan.digest)


def test_legacy_20k_normalization_and_receipt_remain_byte_identical():
    # Pinned against the pre-expansion implementation (not computed from new outputs).
    plan = intake.NormalizationPlan("csv_header", ("x", "y"), 20_000)
    raw = b"x,y\r\n" + b"1,2\r\n"*20_000
    normalized = intake._normalize(raw, plan)
    source = _source(plan)
    receipt = SourceIntakeReceipt(source, "a"*32, "b"*32, sha256(raw).hexdigest(),
                                  sha256(normalized).hexdigest(), "c"*64)
    assert normalized == b"x,y\n" + b"1,2\n"*20_000
    assert plan.digest == "d45d5e4df9a4879f95c2b7a96d4d1bbb144e5b46644b78e771cc5cdf381d6b86"
    assert source.binding_sha256 == "320774b417868d39dd54ff5f4712d26aa71ba71438b0ec1b65e94d04bd71170d"
    assert receipt.receipt_sha256 == "ad1eb4ec9cd95e45f2de75e37615125d564b03194b915d494e7c99b8b5407c63"


def test_legacy_wide_valid_even_above_new_cell_budget():
    cols = tuple(f"c{i}" for i in range(51))
    raw = (b"e,"*50 + b"g\n")*20_000
    plan = intake.NormalizationPlan("csv_headerless", cols, 20_000)
    assert intake._normalize(raw, plan) == (",".join(cols) + "\n").encode() + raw


def test_50k_exact_cell_budget_and_more_rows_rejected():
    cols = tuple(f"f{i}" for i in range(20))
    raw = (b"1,"*19 + b"2\n")*50_000
    plan = intake.NormalizationPlan("csv_headerless", cols, 50_000)
    assert intake._normalize(raw, plan) == (",".join(cols) + "\n").encode() + raw
    with pytest.raises(ValueError):
        intake.NormalizationPlan("csv_headerless", cols + ("over",), 50_000)
    with pytest.raises(ValueError):
        intake.NormalizationPlan("csv_headerless", ("v",), 50_001)
    with pytest.raises(ValueError):
        intake._normalize(b"1\n"*50_001, intake.NormalizationPlan("csv_headerless", ("v",)))


def test_unknown_row_count_consumes_intake_once_on_expanded_cell_error(tmp_path):
    pytest.importorskip("cryptography")
    # Legal legacy shape on record 20,000; just one more now activates the
    # expanded cell guard. Failure must not create an artifact or replenish intake.
    plan = intake.NormalizationPlan("csv_headerless", tuple(f"x{i}" for i in range(51)))
    source = _source(plan)
    ledger = SourceIntakeLedger.initialize(tmp_path/"invented.sqlite")
    destination = tmp_path/"evaluator"
    destination.mkdir(mode=0o700)
    kwargs = dict(fixture_bytes=(b"1,"*50 + b"2\n")*20_001, source=source,
        pinned_source_binding_sha256=source.binding_sha256, normalization=plan, intake_ledger=ledger,
        pinned_store_id=ledger.store_id, approved_publisher_host="example.invalid",
        evaluator_key=secrets.token_bytes(32), sealed_destination=destination/"invented.sealed")
    with pytest.raises(ValueError, match="no further body retrieval"):
        intake.acquire_synthetic_source_fixture(**kwargs)
    assert ledger.state(source).status == "closed_without_receipt"
    with pytest.raises(ValueError):
        intake.acquire_synthetic_source_fixture(**kwargs)
    assert ledger.state(source).status == "closed_without_receipt"
    assert not kwargs["sealed_destination"].exists()


@pytest.mark.parametrize("source_expands", [True, False])
def test_either_raw_or_normalized_size_alone_activates_cell_budget(source_expands):
    columns = tuple(f"f{i}" for i in range(251))
    plan = intake.NormalizationPlan("whitespace_headerless", columns, 4_000)
    if source_expands:
        # 4,000 x 251 cells, extra spaces vanish during normalization.
        row = (b"v" + b" "*16)*250 + b"v\n"
    else:
        # Seven literal quotes: CSV escaping and surrounding quotes expand
        # each 7-byte field to 16 bytes. Source itself is under 8MiB.
        row = (b'"'*7 + b" ")*250 + b'"'*7 + b"\n"
    raw = row*4_000
    assert (len(raw) > LEGACY_MAX_DATA_BYTES) is source_expands
    with pytest.raises(ValueError):
        intake._normalize(raw, plan)


def test_streaming_normalization_uses_utf8_output_bytes_and_stops_before_next_row(monkeypatch):
    monkeypatch.setattr(intake, "MAX_DATA_BYTES", 10)
    plan = intake.NormalizationPlan("csv_headerless", ("abc", "d"))
    def rows(raw, metadata):
        yield ["é", "é"]  # 6-byte header + 6-byte row, despite just 10 characters.
        pytest.fail("Read further after exceeding the normalized byte cap")
    monkeypatch.setattr(intake, "_source_records", rows)
    with pytest.raises(ValueError, match="Normalized source exceeds"):
        intake._normalize(b"1,2\n", plan)


def test_whitespace_unicode_line_boundaries_match_legacy_normalization():
    whitespace = ["\v", "\f", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029", "\r", "\n", "\r\n"]
    raw = ("\ufeff" + "".join("abc   def" + delimiter for delimiter in whitespace)).encode()
    plan = intake.NormalizationPlan("whitespace_headerless", ("x", "y"), len(whitespace))
    assert intake._normalize(raw, plan) == b"x,y\n" + b"abc,def\n"*len(whitespace)


def test_vault_round_trip_above_old_envelope_sum_and_bounds():
    pytest.importorskip("cryptography")
    raw = b"a"*(LEGACY_MAX_DATA_BYTES+5_000)
    normalized = b"b"*(LEGACY_MAX_DATA_BYTES+5_000)
    key = secrets.token_bytes(32)
    sealed = vault.seal_source(raw_bytes=raw, normalized_bytes=normalized, key=key,
        source_binding_sha256="d"*64, intake_attempt_id="e"*32)
    assert len(sealed.artifact) > 2*LEGACY_MAX_DATA_BYTES+8192
    assert vault.open_normalized_source(artifact=sealed.artifact, key=key,
        expected_artifact_sha256=sealed.custody_artifact_sha256, source_binding_sha256="d"*64,
        intake_attempt_id="e"*32, expected_raw_sha256=sealed.raw_sha256,
        expected_normalized_sha256=sealed.normalized_sha256) == normalized
    assert len(vault._bounded(bytes(MAX_DATA_BYTES))) == MAX_DATA_BYTES
    with pytest.raises(ValueError):
        vault._bounded(bytes(MAX_DATA_BYTES+1))


def test_existing_evaluator_wire_bound_fits_maximum_base64_confirm_and_stays_bounded(monkeypatch):
    from harness._artifact_io import json_bytes
    from harness.model_lab import app_evaluator_process as process, declarative_sealed_receiver as receiver
    assert process.MAX_DATA_BYTES == MAX_DATA_BYTES == 32*1024**2
    assert process.MAX_ROWS == MAX_ROWS == 50_000
    assert process._MAX_MODEL == 16*1024**2 and process._MAX_BASELINE == 1024**2
    assert receiver._MAX_SEALED_BYTES >= 2*MAX_DATA_BYTES + vault._MAX_HEADER_BYTES + 100
    # A confirm command has four base64 values. Its remaining fixed digest/ID
    # fields are much smaller than the reserved metadata allowance.
    limits = (MAX_DATA_BYTES, process._MAX_MODEL, process._MAX_BASELINE, process.MAX_RECIPE_BYTES)
    assert sum(4*((n+2)//3) for n in limits) + process._MAX_META < process._MAX_RPC == 72*1024**2

    class TestPipe:
        def send_bytes(self, raw):
            self.raw = raw
        def recv_bytes(self, maxlength):
            assert len(self.raw) <= maxlength
            return self.raw

    message = {"command": "fixture-only", "data": "x"}
    pipe = TestPipe()
    monkeypatch.setattr(process, "_MAX_RPC", len(json_bytes(message)))
    process._send(pipe, message)
    assert process._receive(pipe) == message
    with pytest.raises(ValueError, match="exceeds"):
        process._send(pipe, {**message, "data": "xx"})


@pytest.mark.parametrize(("body", "declared", "valid", "consumed"), [
    (b"abcdefghij", None, True, 10),
    (b"abcdefghij", "10", True, 10),
    (b"abcdefghijklm", None, False, 11),
    (b"abcdefg", "5", False, 6),
    (b"ab", "4", False, 2),
    (b"abcdef", "11", False, 0),
])
def test_http_short_reads_share_a_single_bounded_response(monkeypatch, body, declared, valid, consumed):
    from io import BytesIO
    locator = "https://example.invalid/invented"
    src = BytesIO(body)
    requests = []
    class Response:
        status = 200
        headers = {} if declared is None else {"Content-Length": declared}
        def geturl(self):
            return locator
        def __enter__(self):
            return self
        def __exit__(self, *_):
            pass
        def read(self, n):
            assert 0 < n <= 11
            return src.read(min(3, n))  # legal short reads before EOF

    class LocalOnlyOpener:
        def open(self, request, timeout):
            requests.append(request.full_url)
            return Response()
    monkeypatch.setattr(intake, "build_opener", lambda *_: LocalOnlyOpener())
    monkeypatch.setattr(intake, "MAX_DATA_BYTES", 10)
    if valid:
        assert intake._fetch_exact(locator) == (body, locator)
    else:
        with pytest.raises(ValueError, match="size"):
            intake._fetch_exact(locator)
    assert requests == [locator]
    assert src.tell() == consumed


def test_real_child_fixture_mode_commits_50k_once_without_final_evaluation(tmp_path):
    pytest.importorskip("cryptography")
    from harness.model_lab.app_evaluator_process import AppEvaluatorProcess
    from test_app_evaluator_process import provision
    root, registry, ledger, _, _ = provision(tmp_path)
    plan = intake.NormalizationPlan("csv_headerless", ("x", "y"), 50_000)
    source = _source(plan)
    raw = b"1,2\r\n"*50_000
    with AppEvaluatorProcess(root/"invented", registry, fixture_only=True) as child:
        receipt = child.acquire(source, plan, pinned_source_binding_sha256=source.binding_sha256,
                                approved_publisher_host="example.invalid", fixture_bytes=raw)
    assert ledger.state(source).receipt == receipt
    assert receipt.raw_sha256 == sha256(raw).hexdigest()
    assert receipt.normalized_sha256 == sha256(b"x,y\n" + b"1,2\n"*50_000).hexdigest()
    with pytest.raises(ValueError):
        ledger.reserve(source)
    assert not (root/"invented"/"confirmation.json").exists()
    assert not (root/"invented"/"final.json").exists()
