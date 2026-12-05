"""Version and freeze the prompt and provider contract inputs of a run."""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from .dto import ROLE_DTOS, provider_schema


UNTRUSTED_DATA_CONTEXT_VERSION = "7"
_KITCHEN_PROMPT_SECTION = re.compile(rb"\r?\n<!-- Open Kitchen candidate instructions -->\r?\n")
_PRODUCTION_PROMPT_SECTION = re.compile(rb"\r?\n<!-- Production model design instructions -->\r?\n")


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
    return path.read_bytes()


def _read_manifest(root: Path) -> dict:
    path = (root / "manifest.json").resolve(strict=True)
    if path.parent != root:
        raise ValueError("Prompt manifest escaped prompt directory")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def kitchen_model_design_instruction(root: Path, *, production: bool = False) -> str:
    root = root.resolve(strict=True)
    manifest = _read_manifest(root)
    common = _read_prompt(root, manifest["common"])
    prompt = _read_prompt(root, manifest["roles"]["model_design"]["prompt"])
    sections = _KITCHEN_PROMPT_SECTION.split(prompt, maxsplit=1)
    kitchen = sections[1] if len(sections) == 2 else b""
    legacy, *sections = _PRODUCTION_PROMPT_SECTION.split(kitchen, maxsplit=1)
    selected = next(iter(sections), b"") if production else legacy
    if not selected.strip():
        raise ValueError("The prompt release does not contain the requested model design instructions.")
    return common.decode("utf-8-sig") + "\n" + selected.decode("utf-8")


def autonomous_model_design_instruction(prompts_dir: Path) -> str:
    """Independent instructions leave archived and current role hashes unchanged."""
    root = prompts_dir.resolve(strict=True)
    common = _read_prompt(root, _read_manifest(root)["common"])
    autonomous = _read_prompt(root, "autonomous_model_design.md")
    return common.decode("utf-8-sig") + "\n" + autonomous.decode("utf-8-sig")


def split_design_instruction(prompts_dir: Path) -> str:
    """Upstream split design does not alter any registered role fingerprint."""
    root = prompts_dir.resolve(strict=True)
    common = _read_prompt(root, _read_manifest(root)["common"])
    split = _read_prompt(root, "split_design.md")
    return common.decode("utf-8-sig") + "\n" + split.decode("utf-8-sig")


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
            archive = root / "releases" / version if version in {"2.3.0", "2.4.0"} else None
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
        if manifest["schema_version"] != "2.2" or set(manifest["roles"]) != ROLE_DTOS.keys():
            raise ValueError("Prompt manifest does not match v2.2 role contracts")
        context_version = manifest["context_builder_version"]
        common = _read_prompt(root, manifest["common"])
        common_hash = hashlib.sha256(common).hexdigest()
        model_config = {"provider": "scripted", "endpoint": None} if model_config is None else model_config
        model_config_hash = digest(model_config)
        roles = []
        for actor, dto in sorted(ROLE_DTOS.items()):
            entry = manifest["roles"][actor]
            if entry["schema"] != dto.__name__ or entry["tools"] != []:
                raise ValueError(f"Unsupported contract in prompt manifest for {actor}")
            prompt = _read_prompt(root, entry["prompt"])
            if actor == "model_design":
                # Open Kitchen requests use a separate section of the authoring file.
                # Existing receipts keep the same legacy instruction and digest.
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
