"""Host-only authenticated envelope for a prospective sealed source intake.

No network/file IO or scoring; callers must have acquired a durable intake
reservation before receiving raw bytes. The key belongs exclusively to an
actual evaluator process, never a research role, its environment, or a run
artifact. Decrypt only from the evaluator after its independent final
reservation. Encryption protects data at rest but does not itself prove
process/credential isolation, persistence, or evaluation authority.
"""
from dataclasses import dataclass
import hashlib
import json
import re
import secrets

from .declarative_limits import MAX_DATA_BYTES as _MAX_SOURCE_BYTES

_MAGIC = b"HARNESS-SEALED-SOURCE-v1\0"
_MAX_HEADER_BYTES = 4096


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _digest(value):
    if type(value) is not str or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("A pinned lowercase source digest is required.")
    return value


def _aad(source_binding_sha256, attempt_id, raw_sha256, normalized_sha256):
    if type(attempt_id) is not str or not re.fullmatch(r"[0-9a-f]{32}", attempt_id):
        raise ValueError("An existing intake attempt ID is required.")
    return {"schema_version": "sealed-source.v1", "source_binding_sha256": _digest(source_binding_sha256),
        "intake_attempt_id": attempt_id, "raw_sha256": _digest(raw_sha256),
        "normalized_sha256": _digest(normalized_sha256)}


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _cipher(key):
    if type(key) is not bytes or len(key) != 32:
        raise ValueError("A private evaluator-owned 256-bit key is required.")
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    except ImportError:
        raise RuntimeError("Authenticated source vault capability is unavailable.") from None
    return AESGCM(key)


def verify_vault_available(key: bytes) -> None:
    """Test crypto availability with invented bytes before any real reservation."""
    cipher = _cipher(key)
    nonce = secrets.token_bytes(12)
    marker = b"assessment-vault-preflight-only"
    encoded = cipher.encrypt(nonce, marker, _MAGIC)
    if cipher.decrypt(nonce, encoded, _MAGIC) != marker:
        raise ValueError("Authenticated source vault preflight failed.")


def _bounded(data):
    if type(data) is not bytes or not 0 < len(data) <= _MAX_SOURCE_BYTES:
        raise ValueError("Expected bounded immutable source bytes.")
    return data


@dataclass(frozen=True)
class SealedSource:
    artifact: bytes
    raw_sha256: str
    normalized_sha256: str
    custody_artifact_sha256: str
    source_binding_sha256: str
    intake_attempt_id: str


def seal_source(*, raw_bytes: bytes, normalized_bytes: bytes, key: bytes,
                source_binding_sha256: str, intake_attempt_id: str) -> SealedSource:
    """Seal both exact publisher and mechanically normalized bytes in one envelope."""
    raw, normalized = _bounded(raw_bytes), _bounded(normalized_bytes)
    raw_hash, normal_hash = _sha(raw), _sha(normalized)
    header = _json(_aad(source_binding_sha256, intake_attempt_id, raw_hash, normal_hash))
    plaintext = len(raw).to_bytes(8, "big") + raw + normalized
    nonce = secrets.token_bytes(12)
    encrypted = _cipher(key).encrypt(nonce, plaintext, _MAGIC + header)
    artifact = _MAGIC + len(header).to_bytes(4, "big") + header + nonce + encrypted
    return SealedSource(artifact, raw_hash, normal_hash, _sha(artifact), source_binding_sha256, intake_attempt_id)


def open_normalized_source(*, artifact: bytes, key: bytes, expected_artifact_sha256: str,
                           source_binding_sha256: str, intake_attempt_id: str,
                           expected_raw_sha256: str, expected_normalized_sha256: str) -> bytes:
    """Evaluator-only reader; verifies exact receipt, returns normalized input only."""
    if (type(artifact) is not bytes or len(artifact) > 2 * _MAX_SOURCE_BYTES + _MAX_HEADER_BYTES + 100
            or _sha(artifact) != _digest(expected_artifact_sha256) or not artifact.startswith(_MAGIC)):
        raise ValueError("Sealed source differs from its committed custody receipt.")
    offset = len(_MAGIC)
    header_len = int.from_bytes(artifact[offset:offset+4], "big")
    if not 0 < header_len <= _MAX_HEADER_BYTES:
        raise ValueError("Invalid sealed source envelope.")
    header = artifact[offset+4:offset+4+header_len]
    nonce = artifact[offset+4+header_len:offset+16+header_len]
    encrypted = artifact[offset+16+header_len:]
    expected = _aad(source_binding_sha256, intake_attempt_id, expected_raw_sha256, expected_normalized_sha256)
    if len(nonce) != 12 or len(encrypted) < 24 or header != _json(expected):
        raise ValueError("Sealed source header differs from its committed custody receipt.")
    try:
        plaintext = _cipher(key).decrypt(nonce, encrypted, _MAGIC + header)
    except Exception:
        raise ValueError("Sealed source authentication failed.") from None
    split = int.from_bytes(plaintext[:8], "big")
    if not 0 < split <= _MAX_SOURCE_BYTES or len(plaintext) <= 8 + split:
        raise ValueError("Invalid sealed source payload.")
    raw, normalized = plaintext[8:8+split], plaintext[8+split:]
    if _sha(raw) != expected_raw_sha256 or _sha(_bounded(normalized)) != expected_normalized_sha256:
        raise ValueError("Opened source content differs from its committed custody receipt.")
    return normalized


def open_committed_source(*, artifact: bytes, key: bytes, intake_ledger, intake_receipt) -> bytes:
    """Evaluator helper: exact source intake receipt, still not a score grant.

    The actual judge must invoke this only after reserving its own separate
    FrozenEvaluation binding. This verification is additional to that gate.
    """
    from harness.source_intake_reservation import SourceIntakeLedger, SourceIntakeReceipt

    if type(intake_ledger) is not SourceIntakeLedger or type(intake_receipt) is not SourceIntakeReceipt:
        raise ValueError("Existing committed source custody is required.")
    intake_ledger.verify_receipt(intake_receipt)
    return open_normalized_source(artifact=artifact, key=key,
        expected_artifact_sha256=intake_receipt.custody_artifact_sha256,
        source_binding_sha256=intake_receipt.source.binding_sha256,
        intake_attempt_id=intake_receipt.attempt_id, expected_raw_sha256=intake_receipt.raw_sha256,
        expected_normalized_sha256=intake_receipt.normalized_sha256)
