"""Portable source/manifest bundles with byte-exact source integrity checks."""

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import Field, JsonValue, model_validator

from ..kitchen import validate_candidate, validate_extra_allowed_modules
from .contracts import CandidateDTO
from .validation import validate_library_request


def source_sha256(source: str) -> str:
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


class CandidateBundle(CandidateDTO):
    bundle_id: str = Field(min_length=1)
    execution_contract_id: str = Field(min_length=1)
    implementation_kind: Literal["compose", "patch", "custom"]
    family_id: str = Field(min_length=1)
    parent_bundle_id: str | None = None
    source_code: str = Field(min_length=1)
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    design: dict[str, JsonValue]
    component_ids: list[str] = Field(default_factory=list)
    extra_allowed_modules: list[str] = Field(default_factory=list)
    required_libraries: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_source(self):
        if source_sha256(self.source_code) != self.source_sha256:
            raise ValueError("Bundle source_sha256 integrity check failed.")
        validate_extra_allowed_modules(self.extra_allowed_modules)
        for package in self.required_libraries:
            validate_library_request(package, package.replace("-", "_").replace(".", "_"))
        validate_candidate(self.source_code, extra_allowed_modules=self.extra_allowed_modules)
        return self


def save_bundle(bundle: CandidateBundle, directory) -> None:
    """Write UTF-8 bytes, avoiding Windows newline translation of hashed source."""
    checked = CandidateBundle.model_validate(bundle.model_dump(mode="json"))
    destination = Path(directory)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "candidate_pipeline.py").write_bytes(checked.source_code.encode("utf-8"))
    manifest = checked.model_dump(mode="json", exclude={"source_code"})
    (destination / "bundle_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )


def load_bundle(directory) -> CandidateBundle:
    """Read without executing source. Digests detect corruption, not authorship.

    Import approvals in a manifest are provenance, not a fresh host approval;
    callers must explicitly pass their approved modules when executing a bundle.
    """
    location = Path(directory)
    manifest = json.loads((location / "bundle_manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or "source_code" in manifest:
        raise ValueError("Bundle manifest must omit source_code; candidate_pipeline.py owns source.")
    manifest["source_code"] = (location / "candidate_pipeline.py").read_bytes().decode("utf-8")
    return CandidateBundle.model_validate(manifest)
