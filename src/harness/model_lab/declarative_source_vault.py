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
import os
import re
import secrets

from .declarative_limits import MAX_DATA_BYTES as _MAX_SOURCE_BYTES

_MAGIC = b"HARNESS-SEALED-SOURCE-v1\0"
_MAX_HEADER_BYTES = 4096
_COMBINED_MAGIC = b"HARNESS-SEALED-COMBINED-SOURCE-v2\0"
_MAX_COMBINED_ARTIFACT_BYTES = 2 * _MAX_SOURCE_BYTES + _MAX_HEADER_BYTES + 100
_RAW_SECTION = b"\0raw-full"
_HELD_SECTION = b"\0derived-holdout"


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


@dataclass(frozen=True, repr=False)
class SealedCombinedSource:
    artifact: bytes
    raw_sha256: str
    normalized_sha256: str  # entire normalized source: hash only, not a third stored body
    holdout_sha256: str
    custody_artifact_sha256: str
    source_binding_sha256: str
    intake_attempt_id: str
    derivation_sha256: str


def _combined_aad(source_binding_sha256, attempt_id, raw_sha256, derivation, raw_size, holdout_size):
    from harness.source_intake_reservation import CombinedDerivation
    if (type(derivation) is not CombinedDerivation
            or type(attempt_id) is not str or not re.fullmatch(r"[0-9a-f]{32}", attempt_id)
            or any(type(size) is not int or not 0 < size <= _MAX_SOURCE_BYTES for size in (raw_size, holdout_size))):
        raise ValueError("Require exact combined derivation and bounded section sizes.")
    return {"schema_version": "sealed-combined-source.v2",
            "source_binding_sha256": _digest(source_binding_sha256),
            "intake_attempt_id": attempt_id, "raw_sha256": _digest(raw_sha256),
            "full_normalized_sha256": derivation.full_normalized_sha256,
            "holdout_sha256": derivation.holdout_sha256,
            "derivation_sha256": derivation.derivation_sha256,
            "raw_size": raw_size, "holdout_size": holdout_size}


def seal_combined_source(*, raw_bytes: bytes, holdout_bytes: bytes, derivation, key: bytes,
                         source_binding_sha256: str, intake_attempt_id: str) -> SealedCombinedSource:
    """Seal full publisher bytes and derived Holdout as independently authenticated sections.

    The trusted caller verifies the full normalized and DEV identities from
    the one reserved intake and exact mechanical split. This envelope stores
    the exact raw bytes and held slice, not another normalized full-body copy.
    """
    raw, holdout = _bounded(raw_bytes), _bounded(holdout_bytes)
    raw_hash = _sha(raw)
    header = _json(_combined_aad(source_binding_sha256, intake_attempt_id, raw_hash,
                                 derivation, len(raw), len(holdout)))
    if (len(header) > _MAX_HEADER_BYTES or _sha(holdout) != derivation.holdout_sha256
            or raw_hash in {derivation.development_sha256, derivation.holdout_sha256}):
        raise ValueError("Combined holdout differs from its exact derivation.")
    raw_nonce, held_nonce = secrets.token_bytes(12), secrets.token_bytes(12)
    if raw_nonce == held_nonce:
        raise ValueError("Distinct combined vault nonces required.")
    cipher = _cipher(key)
    aad = _COMBINED_MAGIC + header
    raw_encrypted = cipher.encrypt(raw_nonce, raw, aad + _RAW_SECTION)
    held_encrypted = cipher.encrypt(held_nonce, holdout, aad + _HELD_SECTION)
    artifact = b"".join((_COMBINED_MAGIC, len(header).to_bytes(4, "big"), header,
                         raw_nonce, raw_encrypted, held_nonce, held_encrypted))
    if len(artifact) > _MAX_COMBINED_ARTIFACT_BYTES:
        raise ValueError("Combined sealed source exceeds its bounded envelope.")
    return SealedCombinedSource(artifact, raw_hash, derivation.full_normalized_sha256,
                                derivation.holdout_sha256, _sha(artifact), source_binding_sha256,
                                intake_attempt_id, derivation.derivation_sha256)


def open_committed_combined_holdout(*, artifact: bytes, key: bytes, intake_ledger, intake_receipt,
                                   final_custody, frozen_binding, final_attempt_id: str) -> bytes:
    """Judge-side only: verify exact committed custody and current final reservation.

    The judge must already have validated its exact manifest/recipe/model and
    obtained this attempt ID from its final ledger's successful reserve call.
    A status lookup is not permission. Invoke once in that evaluation; this
    helper does not issue a grant, score, or expose a raw/full-source opener.
    Only the held section is decrypted; the raw section stays encrypted.
    """
    from harness.evaluator_reservation import CustodyContext, CustodyLedger, FrozenEvaluation
    from harness.source_intake_reservation import CombinedSourceIntakeReceipt, SourceIntakeLedger

    if (type(intake_ledger) is not SourceIntakeLedger or type(intake_receipt) is not CombinedSourceIntakeReceipt
            or type(final_custody) is not CustodyContext or type(final_custody.ledger) is not CustodyLedger
            or type(frozen_binding) is not FrozenEvaluation
            or type(final_attempt_id) is not str or not re.fullmatch(r"[0-9a-f]{32}", final_attempt_id)
            or type(final_custody.aliases) is not tuple or type(final_custody.holdout_alias_digests) is not tuple
            or final_custody.ledger.store_id != os.environ.get("HARNESS_ISOLATED_EVALUATOR_STORE_ID")
            or final_custody.ledger.store_id == intake_ledger.store_id):
        raise ValueError("Existing combined custody and isolated final judge reservation required.")
    source = intake_receipt.source
    if ((final_custody.family, final_custody.edition, tuple(sorted(final_custody.aliases)))
            != (source.family, source.edition, source.aliases)
            or (frozen_binding.family, frozen_binding.edition, frozen_binding.aliases)
            != (source.family, source.edition, source.aliases)
            or frozen_binding.holdout_sha256 != intake_receipt.holdout_sha256
            or frozen_binding.holdout_alias_digests != tuple(sorted(final_custody.holdout_alias_digests))
            or intake_receipt.derivation.development_sha256 in frozen_binding.holdout_alias_digests
            or not {intake_receipt.raw_sha256, intake_receipt.normalized_sha256}
            <= set(frozen_binding.holdout_alias_digests)):
        raise ValueError("Final judge binding differs from the committed combined source identity.")
    intake_ledger.verify_combined_receipt(intake_receipt)
    # Require the exact successful reserve attempt, not merely its status.
    with final_custody.ledger._transaction(False) as db:
        reserved = final_custody.ledger._read(db, frozen_binding)
        if reserved is None or reserved[1:] != (final_attempt_id, "reserved", None):
            raise ValueError("The exact final judge reservation is not active.")
    if (type(artifact) is not bytes or len(artifact) > _MAX_COMBINED_ARTIFACT_BYTES
            or not artifact.startswith(_COMBINED_MAGIC)
            or _sha(artifact) != intake_receipt.custody_artifact_sha256):
        raise ValueError("Combined sealed source differs from its committed custody receipt.")
    offset = len(_COMBINED_MAGIC)
    header_len = int.from_bytes(artifact[offset:offset+4], "big")
    if not 0 < header_len <= _MAX_HEADER_BYTES:
        raise ValueError("Invalid combined sealed source envelope.")
    offset += 4
    header = artifact[offset:offset+header_len]
    try:
        doc = json.loads(header)
        raw_size, held_size = doc["raw_size"], doc["holdout_size"]
        expected = _combined_aad(source.binding_sha256, intake_receipt.attempt_id,
                                 intake_receipt.raw_sha256, intake_receipt.derivation,
                                 raw_size, held_size)
        if header != _json(expected):
            raise ValueError("Inexact combined header.")
    except (TypeError, ValueError, KeyError, RecursionError):
        raise ValueError("Combined sealed source header differs from its committed custody receipt.") from None
    offset += header_len
    raw_nonce = artifact[offset:offset+12]
    held_offset = offset + 12 + raw_size + 16
    held_nonce = artifact[held_offset:held_offset+12]
    held_encrypted = artifact[held_offset+12:]
    if (len(raw_nonce) != 12 or len(held_nonce) != 12 or raw_nonce == held_nonce
            or len(held_encrypted) != held_size + 16):
        raise ValueError("Invalid combined sealed source sections.")
    try:
        # Never decrypt the raw-full section, even within the scorer.
        held = _cipher(key).decrypt(held_nonce, held_encrypted, _COMBINED_MAGIC + header + _HELD_SECTION)
    except Exception:
        raise ValueError("Combined held section authentication failed.") from None
    if len(held) != held_size or _sha(_bounded(held)) != intake_receipt.holdout_sha256:
        raise ValueError("Opened combined holdout differs from its committed derivation.")
    return held
