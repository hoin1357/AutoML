"""Run a repeatable Studio regression suite or inspect existing published receipts.

python -m scripts.validate_research SUITE.json --output NEW_DIRECTORY
Add --live --model MODEL for development-only Studio cases. Each case specifies
an id, an expect object and either an existing run or public/development inputs
(path or HTTPS URL plus sha256), messages, and a time budget. Paths are relative
to the suite. A failed case is logged and never retried on an independent set.
"""

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import sys
import time
from urllib.parse import unquote, urlsplit

from pydantic import BaseModel, ConfigDict, Field, model_validator

from harness._artifact_io import read_json, write_atomic_bytes
from harness.broker.capabilities import reserved_identifier
from harness.model_lab.orchestration.policy import ResearchMode
from harness.paths import project_root
from harness.service_ontology._public_http import fetch_pinned_https

WORDING_FIELDS = ("action", "decision_time", "horizon")


class Source(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str = Field(min_length=1)
    sha256: str = Field(pattern="[0-9a-f]{64}", min_length=64, max_length=64)


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    id: str = Field(min_length=1, max_length=80)
    run: str | None = None
    inputs: list[Source] = Field(default_factory=list)
    messages: list[str] = Field(default_factory=list)
    accept: str | None = None
    mode: ResearchMode | None = None
    seconds: int | None = Field(default=None, ge=60)
    tokens: int | None = Field(default=None, ge=10_000)
    equivalent: str | None = None
    expect: dict = Field(min_length=1)
    prediction: Source | None = None

    @model_validator(mode="after")
    def validate_source(self):
        if bool(self.run) == bool(self.inputs):
            raise ValueError("Choose either published evidence or pinned development inputs.")
        if self.inputs and (not self.seconds or not self.messages or not all(self.messages)):
            raise ValueError("Live cases require a time budget and customer messages.")
        if self.inputs and self.prediction:
            raise ValueError("Development cases cannot authorize prediction.")
        supported = {"status", "task", "target", "features", "exclude", "metric", "split", "capacity",
                     "decision_time", "horizon", "action", "grain_columns", "alternative_targets",
                     "min_trials", "prediction_rows", "model"}
        if unknown := self.expect.keys() - supported:
            raise ValueError(f"Unknown expectations {sorted(unknown)}.")
        for key in ("min_trials", "prediction_rows"):
            if key in self.expect and (type(self.expect[key]) is not int or self.expect[key] < 1):
                raise ValueError(f"{key} must be a positive integer.")
        for key in ("features", "exclude", "grain_columns", "alternative_targets"):
            if key in self.expect and (not isinstance(self.expect[key], list)
                                       or not all(isinstance(s, str) and s for s in self.expect[key])):
                raise ValueError(f"{key} must be a list of column names.")
        for key in WORDING_FIELDS:
            if key in self.expect:
                value = self.expect[key]
                options = value if isinstance(value, list) else [value]
                if not options or not all(isinstance(option, str) and option.strip() for option in options):
                    raise ValueError(f"{key} requires a phrase or a list of accepted phrasings.")
        return self


def snapshot():
    root = project_root()
    files = {}
    for directory, suffixes in (("src", {".py"}), ("prompts", {".md", ".json"}),
                                ("schemas", {".json", ".yaml"}), ("web/public", {".js", ".html", ".css"})):
        for path in sorted((root / directory).rglob("*")):
            if path.suffix in suffixes and path.is_file():
                files[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    for pattern in ("web/*.ts", "web/*.tsx", "web/package-lock.json", "pyproject.toml",
                    "benchmarks/studio_example.csv"):
        for path in sorted(root.glob(pattern)):
            files[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return files


def check_input_path(path):
    # Parent directories may themselves identify a sealed split.
    if reserved_identifier(path.name) or any(
        re.search(r"(?i)(?:^|[_ .-])(hold[ _-]?out|confirmation|sealed|reserved|private|봉인)(?:$|[_ .-])", part)
        for part in path.parts
    ):
        raise ValueError("Reserved data cannot be used for development.")


def materialize(source, base, directory):
    """Verify every byte before passing public or preselected development files to Studio."""
    if source.path.startswith("https://"):
        public = Path(unquote(urlsplit(source.path).path))
        check_input_path(public)
        name = public.name
        if not name or ":" in name or "\\" in name:
            raise ValueError("Missing public filename.")
        path = directory / name
        if path.exists():
            raise ValueError("Duplicate public filename.")
        data = fetch_pinned_https(source.path)
        if hashlib.sha256(data).hexdigest() != source.sha256:
            raise ValueError("Source digest mismatch.")
        write_atomic_bytes(path, data)
    else:
        path = (base / source.path).resolve(strict=True)
        check_input_path(path)
    if not path.is_file():
        raise ValueError("Unavailable data.")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != source.sha256:
            raise ValueError("Source digest mismatch.")
    return path


def wait_for_studio(client, route, case):
    """Use only the supplied customer turns. Never improvise consent or resume a task manually."""
    replies = iter(case.messages[1:])
    sent = set()
    deadline = time.monotonic() + case.seconds + 60
    failed_at = None
    state = {}
    try:
        while time.monotonic() < deadline:
            response = client.get(route)
            response.raise_for_status()
            state = response.json()
            if state["status"] == "completed":
                if next(replies, None) is not None:
                    raise ValueError("Study ended before the last customer revision.")
                return state
            if state["status"] in {"failed", "cancelled"}:
                # Studio's supervisor may still be restoring a verified checkpoint.
                failed_at = failed_at or time.monotonic()
                if time.monotonic() - failed_at > 5:
                    raise RuntimeError(state.get("error") or state["status"])
            else:
                failed_at = None
            if state["status"] == "waiting" and state["turn"] not in sent:
                answer = next(replies, None)
                if answer is None and state["offer"] and case.accept and "accepted" not in sent:
                    answer = case.accept
                    sent.add("accepted")
                if not answer:
                    raise ValueError("No scripted reply for this consultation turn.")
                client.post(route + "/reply", json={"turn": state["turn"], "text": answer}).raise_for_status()
                sent.add(state["turn"])
            time.sleep(0.5)
        raise TimeoutError("Studio did not finish within its budget and shutdown allowance.")
    except BaseException:
        # This route belongs only to this test's fresh project directory.
        if state.get("status") not in {"completed", "failed", "cancelled"}:
            client.post(route + "/cancel").raise_for_status()
        raise


def run_studio(case, base, directory, model, effort):
    from fastapi.testclient import TestClient
    from harness.studio import create_app

    paths = [materialize(source, base, directory) for source in case.inputs]
    storage = directory / "projects"
    origin, token = "http://127.0.0.1:8181", secrets.token_urlsafe()
    app = create_app(storage, origin, token, root=directory)
    with TestClient(app, base_url=origin, headers={"X-Studio": "1"}) as client:
        def post(path, **kw):
            response = client.post("/api/" + path, **kw)
            response.raise_for_status()
            return response.json()

        post("session", headers={"X-Launch": token})
        post("models", json={"provider": "codex-cli"})
        settings = post("settings", json={"provider": "codex-cli", "model": model, "effort": effort})
        if settings["model"] != model or (effort and settings["effort"] != effort):
            raise ValueError("Requested model or reasoning effort unavailable.")
        with ExitStack() as stack:
            files = [("file", (p.name, stack.enter_context(p.open("rb")))) for p in paths]
            draft = post("upload", files=files)
        job = post("projects", json=dict(
            draft=draft["id"], name=case.id, message=case.messages[0], consent=True,
            research_mode=case.mode or "guided", public_research=False, search_only=True,
            max_seconds=case.seconds, max_tokens=case.tokens,
        ))
        folder = storage / job["id"]
        wait_for_studio(client, "/api/projects/" + job["id"], case)
        return folder / "run"


def save(path, value):
    write_atomic_bytes(path, (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())


def portable_case(case, base):
    row = case.model_dump(mode="json", exclude_none=True)
    if case.run:
        row["run"] = str((base / case.run).resolve())
    sources = row["inputs"] + ([row["prediction"]] if case.prediction else [])
    for source in sources:
        if not source["path"].startswith("https://"):
            source["path"] = str((base / source["path"]).resolve())
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--live", action="store_true", help="Use the Codex CLI for the listed development inputs")
    parser.add_argument("--model")
    parser.add_argument("--effort", default="")
    args = parser.parse_args(argv)
    suite = read_json(args.suite)
    cases = [Case.model_validate(row) for row in suite["cases"]]
    if not cases or len({c.id for c in cases}) != len(cases):
        parser.error("Supply at least one case with unique IDs.")
    if any(c.inputs for c in cases) and not (args.live and args.model):
        parser.error("Executing new development studies requires --live and --model.")
    if any(c.inputs for c in cases):
        os.environ.update(HARNESS_PROJECT_ROOT=str(project_root()), AUTOML_DESKTOP="1",
                          AUTOML_PROVIDER="codex-cli", PYTHONPATH=str(project_root() / "src"))
        if os.name == "nt":
            os.environ.setdefault("HARNESS_KITCHEN_BACKEND", "windows_guarded")
    from .research_checks import check_study, compare_equivalent, record_failure

    base = args.suite.resolve().parent
    output = args.output.resolve()
    output.mkdir(exist_ok=False, parents=True)
    files = snapshot()
    fingerprint = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    validator = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in (Path(__file__), Path(__file__).with_name("research_checks.py"))}
    save(output / "program.json", files)
    results = []
    saved = [portable_case(c, base) for c in cases]
    save(output / "suite.json", {"cases": saved, "model": args.model, "effort": args.effort})
    for index, case in enumerate(cases, 1):
        item = {"id": case.id, "source": "published" if case.run else "live", "errors": []}
        if case.inputs:
            item["study_program_sha256"] = fingerprint
        results.append(item)
        directory = output / str(index)
        directory.mkdir()
        try:
            if snapshot() != files:
                raise ValueError("Program changed during the suite.")
            run = (base / case.run).resolve() if case.run else run_studio(case, base, directory, args.model, args.effort)
            item["run"] = str(run)
            check_study(run, case, item, base)
            if snapshot() != files:
                raise ValueError("Program changed during the study.")
        except Exception as error:
            item["errors"].append(f"{type(error).__name__}: {str(error)[:500]}")
            for state in (directory / "projects").glob("*/state.json"):
                item["run"] = str(state.parent / "run")
            if "run" in item:
                try:
                    record_failure(Path(item["run"]), item)
                except (ValueError, OSError, KeyError, TypeError) as diagnostic_error:
                    item["errors"].append(f"Failure diagnostics unavailable ({type(diagnostic_error).__name__}).")
        save(output / "progress.json", results)
    compare_equivalent(cases, results)
    failures = [r["id"] for r in results if r["errors"]]
    if failures:
        save(output / "retry.json", {"cases": [c for c in saved if c["id"] in failures],
                                     "model": args.model, "effort": args.effort})
    save(output / "results.json", {"passed": len(results) - len(failures), "failed": failures,
                                   "application_sha256_at_check": fingerprint,
                                   "validator_files_sha256": validator, "cases": results})
    print(f"{len(results) - len(failures)}/{len(results)} passed  {output / 'results.json'}")
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
