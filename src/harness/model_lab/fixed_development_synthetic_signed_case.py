"""Synthetic-only signed case adapter for the inactive fixed development executor.

No production issuer, route, file opener or signer. Test keys and test source
permits minted for this distinct domain have no authority over a real source.
Production-shaped interfaces remain host-injected and deny by default.
"""
from dataclasses import dataclass
import re
from typing import Annotated, Callable, Literal

from pydantic import Field, StringConstraints, model_validator

from harness.contracts.common import Contract, SHA256, canonical_json, canonical_sha256

from .fixed_development_multiclass import FixedDevelopmentExecutionCapability, FixedDevelopmentInputs


_PURPOSE = "synthetic_fixed_development_multiclass_execution.v1"
_OWNER_DOMAIN = b"automl.fixture.fixed-development.owner.v1\x00"
_CUSTODY_DOMAIN = b"automl.fixture.fixed-development.custody.v1\x00"
_MAX_CERT_BYTES = 16_384
_MAX_TTL_MS = 180_000
_Id = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{32}$")]
_Alias = Annotated[str, StringConstraints(pattern=r"^[A-Za-z][A-Za-z0-9_]{0,31}$")]
_Time = Annotated[int, Field(gt=0, lt=2**53)]
_Rows = Annotated[int, Field(gt=0, le=50_000)]


class SyntheticFixedCase(Contract, frozen=True):
    scope: Literal["synthetic_fixed_development_multiclass_execution.v1"]
    cohort: Literal["synthetic_fixture_only"]
    nonce_sha256: SHA256
    project: _Id
    planning_generation: _Id
    executor_generation: _Id
    build_sha256: SHA256
    source_sha256: SHA256
    membership_sha256: SHA256
    train_view_sha256: SHA256
    validation_view_sha256: SHA256
    accepted_intent_sha256: SHA256
    accepted_plan_sha256: SHA256
    accepted_candidate_action_sha256: SHA256
    developer_execution_sha256: SHA256
    independent_custody_receipt_sha256: SHA256
    authenticated_owner_evidence_sha256: SHA256
    owner_principal_sha256: SHA256
    active_owner_revision_sha256: SHA256
    approved_column_aliases: tuple[_Alias, ...] = Field(min_length=2, max_length=96)
    approved_target_alias: _Alias
    train_rows: _Rows
    validation_rows: _Rows
    after_ms: _Time
    before_ms: _Time
    local_guarded_development: Literal[True]
    allow_donor_test: Literal[False]
    allow_official: Literal[False]
    allow_model_export: Literal[False]
    allow_prediction_output: Literal[False]
    allow_external_release: Literal[False]

    @model_validator(mode="after")
    def exact_case(self):
        if (self.planning_generation == self.executor_generation
                or self.train_view_sha256 == self.validation_view_sha256
                or len(set(self.approved_column_aliases)) != len(self.approved_column_aliases)
                or self.approved_target_alias not in self.approved_column_aliases
                or self.train_rows + self.validation_rows > 50_000
                or not 0 < self.before_ms - self.after_ms <= _MAX_TTL_MS):
            raise ValueError("synthetic_fixed_case_shape")
        return self


@dataclass(frozen=True)
class SignedSyntheticFixedCase:
    canonical_bytes: bytes
    detached_owner_signature: bytes
    detached_custody_signature: bytes


@dataclass(frozen=True)
class SyntheticFixedCaseHost:
    """Explicit fixture contract, supplied only by trusted test code, never wire.

    expected_case is independently derived (not from the signed body). Issuer
    byte pins reside outside the project. This adapter imposes cryptographic
    verification but deliberately does not implement a real owner/attestor.
    """
    expected_case: SyntheticFixedCase
    expected_case_sha256: str
    verified_owner_public_key: bytes
    verified_custody_public_key: bytes
    now_ms: Callable[[], int]
    # Current local infrastructure pins; must reflect active actor, build, and study scope.
    current_scope: Callable[[], tuple[str, str, str] | None]
    # The private fixture host atomically burns nonce across all retries before opener.
    reserve_once: Callable[[str, str], bool]
    open_bound_fixture: Callable[[SyntheticFixedCase], FixedDevelopmentInputs]
    signature_backend: Literal["python_ed25519", "windows_pinned_node"] = "python_ed25519"


def _deny(reason="synthetic_fixed_scope_unavailable"):
    return PermissionError(reason)


def _verify(public, domain, body, signature, *, backend):
    if type(public) is not bytes or len(public) != 32 or type(signature) is not bytes or len(signature) != 64:
        raise _deny()
    if backend == "windows_pinned_node":
        from ._synthetic_fixed_native_crypto import verify

        verify(public, domain + body, signature)
    elif backend == "python_ed25519":
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

        Ed25519PublicKey.from_public_bytes(public).verify(signature, domain + body)
    else:
        raise _deny()


def establish_fixture_authority(signed, *, host, enabled=False):
    """Verify a distinct signed execution case, then return cold one-use callbacks.

    No fixture data is opened here. Returning a capability is not a fit, plan,
    dataset approval, report or independent evaluation.
    """
    if (enabled is not True or type(signed) is not SignedSyntheticFixedCase
            or type(host) is not SyntheticFixedCaseHost or type(host.expected_case) is not SyntheticFixedCase
            or type(signed.canonical_bytes) is not bytes or not 0 < len(signed.canonical_bytes) <= _MAX_CERT_BYTES
            or not re.fullmatch(r"[a-f0-9]{64}", host.expected_case_sha256 or "")
            or host.verified_owner_public_key == host.verified_custody_public_key):
        raise _deny()
    try:
        raw = signed.canonical_bytes
        case = SyntheticFixedCase.model_validate_json(raw)
        case_bytes = canonical_json(case.model_dump(mode="json"))
        case_digest = canonical_sha256(case.model_dump(mode="json"))
        if raw != case_bytes or case != host.expected_case or case_digest != host.expected_case_sha256:
            raise _deny()
        _verify(host.verified_owner_public_key, _OWNER_DOMAIN, raw, signed.detached_owner_signature,backend=host.signature_backend)
        _verify(host.verified_custody_public_key, _CUSTODY_DOMAIN, raw, signed.detached_custody_signature,backend=host.signature_backend)
    except Exception:
        # The fixture boundary never reveals malformed scope/signature contents.
        raise _deny() from None

    def active(execution):
        try:
            now = host.now_ms()
            return (execution == case.developer_execution_sha256 and type(now) is int
                    and case.after_ms <= now < case.before_ms
                    and host.current_scope() == (case.active_owner_revision_sha256,
                                                 case.build_sha256, case.executor_generation))
        except (ValueError, TypeError, OSError):
            return False

    def consume(execution):
        if not active(execution) or host.reserve_once(case.nonce_sha256, case_digest) is not True:
            raise _deny()
        if not active(execution):
            raise _deny()
        payload = host.open_bound_fixture(case)
        if (not active(execution) or type(payload) is not FixedDevelopmentInputs
                or payload.execution_sha256 != execution or payload.source_sha256 != case.source_sha256):
            raise _deny()
        return payload

    if not active(case.developer_execution_sha256):
        raise _deny()
    return FixedDevelopmentExecutionCapability(active, consume)
