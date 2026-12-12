"""Export short excerpts for the local AutoML dashboard, without loading the harness."""

import argparse
import json
import sys
import time
from pathlib import Path
from tempfile import NamedTemporaryFile


_MANIFEST = "prompts/manifest.json"
_COMMON = "prompts/common_rules.md"
_VISION = "docs/SERVICE_VISION_AND_HANDOFF.md"
_PROMPTS = {
    "consultation": ("roles", "consultation.md"),
    "ontology": ("roles", "ontology.md"),
    "split_designer": ("workflows", "split_design.md"),
    "ontology_search_eda": ("workflows", "ontology_search_eda.md"),
    "autonomous_model_design": ("workflows", "autonomous_model_design.md"),
}
_SECTIONS = {
    "vision": (
        (_VISION, "# AutoML", 3),
        (_VISION, "1. **처음에 함께", 4),
    ),
    "consult": (
        ("consultation", "- 일반 질문에 대한", 3),
        ("src/harness/_pipeline_intake.py", 'if action == "submit_consultation_handoff"', 12),
    ),
    "ontology": (
        ("ontology", "- `decision_grain`", 3),
        ("src/harness/broker/ontology_validation.py", "_require_columns(sources, source, [*entity.key_columns", 12),
    ),
    "split": (
        ("split_designer", "- 기간, 관측 간격", 4),
        ("src/harness/model_lab/split_designer.py", 'search = [(pd.Timestamp(w["validation_start"])', 11),
    ),
    "eda": (
        ("ontology_search_eda", "- `finish`의 각 관찰", 4),
        ("src/harness/service_ontology/search_eda.py", "cited = re.findall(", 12),
    ),
    "design": (
        ("autonomous_model_design", "- 비교할 모델", 3),
        ("src/harness/model_lab/orchestration/controller.py", "index = len(rows)", 8),
    ),
    "budget": (
        ("autonomous_model_design", "- `research_note`", 3),
        ("src/harness/model_lab/orchestration/policy.py", "def budget_signal(", 13),
    ),
    "evaluate": (
        ("src/harness/pipeline.py", 'if evaluate_holdout and status == "ready_for_holdout"', 7),
        ("src/harness/model_lab/prediction.py", "def predict_new_data(", 9),
    ),
}


def _read(path: Path) -> str:
    try:
        if path.resolve(strict=True) == path:
            return path.read_text(encoding="utf-8-sig")
    except (OSError, RuntimeError, UnicodeError):
        pass
    return ""


def _excerpt(root, manifest, source, anchor, count):
    is_prompt = source in _PROMPTS
    if is_prompt:
        group, default = _PROMPTS[source]
        try:
            filename = manifest[group][source]["prompt"]
        except (KeyError, TypeError):
            filename = None
        if not isinstance(filename, str) or filename not in {name for _, name in _PROMPTS.values()}:
            return {"path": f"prompts/{default}", "start": None, "text": ""}
        source = f"prompts/{filename}"
    text = _read(root / source)
    lines = text.splitlines()
    item = {"path": source, "start": None, "text": ""}
    if is_prompt:
        item["prompt"] = text
    for i, line in enumerate(lines):
        if line.lstrip().startswith(anchor):
            item.update(start=i + 1, text="\n".join(lines[i:i + count]))
            break
    return item


def export_sources(root: Path) -> None:
    root = root.resolve()
    try:
        manifest = json.loads(_read(root / _MANIFEST))
    except json.JSONDecodeError:
        manifest = {}
    if not isinstance(manifest, dict):
        manifest = {}
    revision = manifest.get("revision")
    payload = {
        "updated_at": time.time_ns() // 1_000_000,
        "revision": revision if isinstance(revision, str) else "",
        "common": _read(root / _COMMON) if manifest.get("common") == "common_rules.md" else "",
        "sections": {key: [_excerpt(root, manifest, *spec) for spec in specs]
                     for key, specs in _SECTIONS.items()},
    }
    output = root / "var/dashboard/sources.js"
    output.parent.mkdir(parents=True, exist_ok=True)
    script = "window.AutoMLSources = " + json.dumps(payload, ensure_ascii=False) + ";\n"
    stream = NamedTemporaryFile(dir=output.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(script.encode("utf-8"))
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def _mtime(path):
    try:
        if path.resolve(strict=True) == path:
            return path.stat().st_mtime_ns
    except (OSError, RuntimeError):
        pass
    return None


def _watch(root):
    files = {source for specs in _SECTIONS.values() for source, _, _ in specs if source not in _PROMPTS}
    files.update(f"prompts/{name}" for _, name in _PROMPTS.values())
    files.update((_MANIFEST, _COMMON))
    previous = None
    while True:
        current = {name: _mtime(root / name) for name in files}
        if current != previous:
            try:
                export_sources(root)
                previous = current
            except OSError as error:
                print(f"Dashboard update failed, retrying in 3 seconds: {error}", file=sys.stderr)
        time.sleep(3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true", help="Refresh when source files change.")
    project = Path(__file__).resolve().parents[2]
    if parser.parse_args().watch:
        try:
            _watch(project)
        except KeyboardInterrupt:
            pass
    else:
        export_sources(project)
