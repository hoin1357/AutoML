"""Version and freeze the prompt and provider contract inputs of a run."""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from .dto import ROLE_DTOS, provider_schema


UNTRUSTED_DATA_CONTEXT_VERSION = "7"
_REVISION_ARCHIVES = {("2.4.0", "prompt-compression.1"): "2.4.0-prompt-compression.1"}
_ACTIVE_MANIFEST_SCHEMA = "3.0"
_WORKFLOW_TOOLS = {
    "customer_report": [],
    "ontology_search_eda": ["list_files", "read_file", "run_python"],
    "split_designer": [],
    "autonomous_model_design": ["explore_workspace", "inspect_component", "inspect_candidate", "request_library"],
}
_KITCHEN_PROMPT_SECTION = re.compile(rb"\r?\n<!-- Open Kitchen candidate instructions -->\r?\n")


def canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _read_prompt(root: Path, filename: str) -> bytes:
    leaf = Path(filename)
    if filename != leaf.name or leaf.suffix != ".md":
        raise ValueError("Prompt filenames must be direct Markdown files")
    path = (root / leaf).resolve(strict=True)
    if path.parent != root:
        raise ValueError("Prompt path escaped prompt directory")
    prompt = path.read_bytes()
    if not prompt.decode("utf-8-sig").strip():
        raise ValueError(f"Prompt is empty: {filename}")
    return prompt


def _read_manifest(root: Path) -> dict:
    path = (root / "manifest.json").resolve(strict=True)
    if path.parent != root:
        raise ValueError("Prompt manifest escaped prompt directory")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def autonomous_model_design_instruction(prompts_dir: Path) -> str:
    return _workflow_instruction(prompts_dir, "autonomous_model_design")


def split_design_instruction(prompts_dir: Path) -> str:
    return _workflow_instruction(prompts_dir, "split_designer")


def customer_report_instruction(prompts_dir: Path) -> str:
    return _workflow_instruction(prompts_dir, "customer_report")


def _read_workflow_prompt(root: Path, manifest: dict, name: str) -> bytes:
    workflows = manifest.get("workflows")
    if not isinstance(workflows, dict) or workflows.keys() != _WORKFLOW_TOOLS.keys():
        raise ValueError("Prompt manifest does not match active workflows")
    entry = workflows[name]
    if (not isinstance(entry, dict) or set(entry) != {"prompt", "tools"}
            or not isinstance(entry["prompt"], str) or entry["tools"] != _WORKFLOW_TOOLS[name]):
        raise ValueError(f"Unsupported workflow contract in prompt manifest for {name}")
    return _read_prompt(root, entry["prompt"])


def _workflow_instruction(prompts_dir: Path, name: str) -> str:
    root = prompts_dir.resolve(strict=True)
    manifest = _read_manifest(root)
    if manifest.get("schema_version") != _ACTIVE_MANIFEST_SCHEMA:
        raise ValueError("Workflow instructions require the active prompt manifest")
    common = _read_prompt(root, manifest["common"])
    prompt = _read_workflow_prompt(root, manifest, name)
    # Keep the release fingerprint byte-exact, but send the same text on Windows and Unix.
    return (common.decode("utf-8-sig") + "\n" + prompt.decode("utf-8-sig")).replace("\r\n", "\n")


def ontology_search_eda_instruction(prompts_dir: Path) -> str:
    return _workflow_instruction(prompts_dir, "ontology_search_eda")


@dataclass(frozen=True)
class FrozenRole:
    actor: str
    schema_name: str
    instruction: str
    schema_json: str
    schema_hash: str
    prompt_hash: str
    tool_schema_hash: str


@dataclass(frozen=True)
class PromptRelease:
    release_id: str
    version: str
    change_reason: str
    context_builder_version: str
    common_rules_hash: str
    model_config_json: str
    model_config_hash: str
    git_commit: str | None
    roles: tuple[FrozenRole, ...]
    revision: str | None = None

    @classmethod
    def load(
        cls, root: Path, *, model_config: dict | None = None, git_commit: str | None = None,
        version: str | None = None, revision: str | None = None, expected_release_id: str | None = None,
    ) -> "PromptRelease":
        root = root.resolve(strict=True)
        manifest = _read_manifest(root)
        archived = False
        if version is not None:
            archive_name = _REVISION_ARCHIVES.get((version, revision))
            if archive_name is None and version in {"2.3.0", "2.4.0"}:
                archive_name = version
            archive = root / "releases" / archive_name if archive_name is not None else None
            matches_current = manifest["version"] == version and (
                revision is None or revision == manifest.get("revision")
            )
            # The first release of a version keeps its original explicit selector.
            archived = bool(archive is not None and archive.is_dir() and (revision is None or not matches_current))
            if archived:
                resolved = archive.resolve(strict=True)
                if resolved != archive:
                    raise ValueError("Archived prompt release escaped prompt directory")
                root = resolved
                manifest = _read_manifest(root)
                if manifest["version"] != version:
                    raise ValueError("Archived prompt release version does not match its directory")
            elif not matches_current:
                raise ValueError("Unknown archived prompt release")
        if revision is not None and manifest.get("revision") != revision:
            raise ValueError("Unknown prompt release revision")
        manifest_schema = manifest["schema_version"]
        if manifest_schema not in {"2.2", _ACTIVE_MANIFEST_SCHEMA}:
            raise ValueError("Unsupported prompt manifest schema")
        role_dtos = ROLE_DTOS
        if manifest_schema == _ACTIVE_MANIFEST_SCHEMA:
            role_dtos = {actor: dto for actor, dto in ROLE_DTOS.items() if actor != "model_design"}
        elif "workflows" in manifest:
            raise ValueError("Archived prompt manifests cannot register active workflows")
        if set(manifest["roles"]) != role_dtos.keys():
            raise ValueError("Prompt manifest does not match role contracts")
        context_version = manifest["context_builder_version"]
        common = _read_prompt(root, manifest["common"])
        common_hash = hashlib.sha256(common).hexdigest()
        model_config = {"provider": "scripted", "endpoint": None} if model_config is None else model_config
        model_config_hash = digest(model_config)
        roles = []
        for actor, dto in sorted(role_dtos.items()):
            entry = manifest["roles"][actor]
            if entry["schema"] != dto.__name__ or entry["tools"] != []:
                raise ValueError(f"Unsupported contract in prompt manifest for {actor}")
            prompt = _read_prompt(root, entry["prompt"])
            if actor == "model_design":
                # Historical receipts hash only the archived broker instruction.
                prompt = _KITCHEN_PROMPT_SECTION.split(prompt, maxsplit=1)[0]
            if "supplemental_prompt" in entry:
                prompt += b"\n" + _read_prompt(root, entry["supplemental_prompt"])
            if (expected_release_id is not None or (archived and manifest["version"] == "2.4.0")
                    or (actor in {"consultation", "customer_simulator"} and manifest["version"] == "2.3.0")):
                schema_path = (root / f"{dto.__name__}.schema.json").resolve(strict=True)
                if schema_path.parent != root or not schema_path.is_file():
                    raise ValueError("Pinned provider schema escaped prompt directory")
                schema = json.loads(schema_path.read_bytes())
            else:
                schema = provider_schema(actor, extended_ontology=context_version == UNTRUSTED_DATA_CONTEXT_VERSION)
            roles.append(FrozenRole(
                actor=actor,
                schema_name=dto.__name__,
                instruction=common.decode("utf-8-sig") + "\n" + prompt.decode("utf-8-sig"),
                schema_json=canonical_json(schema),
                schema_hash=digest(schema),
                prompt_hash=hashlib.sha256(prompt).hexdigest(),
                tool_schema_hash=digest(entry["tools"]),
            ))
        fingerprint = {
            "manifest": manifest,
            "common_rules_hash": common_hash,
            "roles": {role.actor: [role.prompt_hash, role.schema_hash, role.tool_schema_hash] for role in roles},
            "model_config_hash": model_config_hash,
        }
        if manifest_schema == _ACTIVE_MANIFEST_SCHEMA:
            fingerprint["workflow_prompt_hashes"] = {
                name: hashlib.sha256(_read_workflow_prompt(root, manifest, name)).hexdigest()
                for name in _WORKFLOW_TOOLS
            }
        release_id = digest(fingerprint)
        if expected_release_id is not None and release_id != expected_release_id:
            raise ValueError("Pinned prompt release fingerprint does not match its registered ID")
        return cls(
            release_id=release_id,
            version=manifest["version"],
            change_reason=manifest["change_reason"],
            context_builder_version=context_version,
            common_rules_hash=common_hash,
            model_config_json=canonical_json(model_config),
            model_config_hash=model_config_hash,
            git_commit=git_commit,
            roles=tuple(roles),
            revision=manifest.get("revision"),
        )

    def for_role(self, actor: str) -> FrozenRole:
        for role in self.roles:
            if actor == role.actor:
                return role
        raise ValueError("Unknown broker actor")
