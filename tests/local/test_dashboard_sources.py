import json
from pathlib import Path

import pytest

from harness import _dashboard_sources as dashboard


def _write(root, path, text):
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


def _snapshot(root):
    dashboard.export_sources(root)
    script = (root / "var/dashboard/sources.js").read_text(encoding="utf-8")
    assert script.startswith("window.AutoMLSources = ") and script.endswith(";\n")
    return json.loads(script.split(" = ", 1)[1][:-2])


def test_active_manifest_and_shifted_anchors(tmp_path):
    manifest = {"revision": "v3.4-test", "common": "common_rules.md",
                "roles": {"consultation": {"prompt": "ontology.md"}}}
    _write(tmp_path, "prompts/manifest.json", json.dumps(manifest))
    _write(tmp_path, "prompts/common_rules.md", "공통 지침")
    _write(tmp_path, "prompts/ontology.md", "제목\n\n- 일반 질문에 대한 답\n  합의\n  인계\n제외")
    _write(tmp_path, "src/harness/_pipeline_intake.py", '\n    if action == "submit_consultation_handoff":\n        pass')
    result = _snapshot(tmp_path)
    assert result["revision"] == "v3.4-test" and isinstance(result["updated_at"], int)
    sections = result["sections"]
    assert list(sections) == ["vision", "consult", "ontology", "split", "eda", "design", "budget", "evaluate"]
    assert all(len(pair) == 2 for pair in sections.values())
    prompt, code = sections["consult"]
    assert result["common"] == "공통 지침"
    assert prompt["prompt"].startswith("제목") and prompt["prompt"].endswith("제외")
    assert prompt["path"] == "prompts/ontology.md" and prompt["start"] == 3
    assert prompt["text"] == "- 일반 질문에 대한 답\n  합의\n  인계"
    assert code["start"] == 2 and code["text"].startswith("    if action")
    assert sections["vision"][0]["start"] is None and sections["vision"][0]["text"] == ""


@pytest.mark.parametrize("filename", ["../secret.md", "private.md", ["consultation.md"]])
def test_no_unlisted_prompt_or_fallback(tmp_path, filename):
    manifest = {"roles": {"consultation": {"prompt": filename}}}
    _write(tmp_path, "prompts/manifest.json", json.dumps(manifest))
    for path in ("secret.md", "prompts/private.md", "prompts/consultation.md"):
        _write(tmp_path, path, "- 일반 질문에 대한 비공개 내용")
    assert _snapshot(tmp_path)["sections"]["consult"][0] == {
        "path": "prompts/consultation.md", "start": None, "text": "",
    }


def test_replace_failure_keeps_previous_file(tmp_path, monkeypatch):
    output = tmp_path / "var/dashboard/sources.js"
    _write(tmp_path, "var/dashboard/sources.js", "previous")

    def locked(source, destination):
        assert source.parent == output.parent and destination == output
        raise PermissionError

    monkeypatch.setattr(Path, "replace", locked)
    with pytest.raises(PermissionError):
        dashboard.export_sources(tmp_path)
    assert output.read_text() == "previous"
    assert list(output.parent.iterdir()) == [output]


def test_watch_retries_and_only_reloads_allowed_files(tmp_path, monkeypatch):
    calls = []
    ticks = []

    def export(root):
        calls.append(len(ticks))
        if len(calls) == 1:
            raise PermissionError

    def tick(seconds):
        assert seconds == 3
        ticks.append(seconds)
        if len(ticks) == 2:
            _write(tmp_path, "private.md", "ignored")
        elif len(ticks) == 3:
            _write(tmp_path, "prompts/manifest.json", "{}")
        elif len(ticks) == 4:
            raise KeyboardInterrupt

    monkeypatch.setattr(dashboard, "export_sources", export)
    monkeypatch.setattr(dashboard.time, "sleep", tick)
    with pytest.raises(KeyboardInterrupt):
        dashboard._watch(tmp_path)
    assert calls == [0, 1, 3]
