"""Run exact checked-out split code and guards, with only disposable synthetic fixtures."""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import json
import os
import socket
import sys
from unittest.mock import patch


def _encoded(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")


def _digest(value):
    return sha256(_encoded(value)).hexdigest()


def _files(directory):
    return {path.relative_to(directory).as_posix(): sha256(path.read_bytes()).hexdigest()
            for path in sorted(directory.rglob("*")) if path.is_file()}


def forbidden(*args, **kwargs):
    raise AssertionError("No network, worker, fitting or scoring in this qualification")


def actual_split_traces(checkout, root, split_designer):
    import pandas as pd
    from harness.model_lab import _referee_data
    from harness.model_lab.design_package import build_design_package
    from test_design_package import agreement, config, ontology
    from test_split_designer import RecordingTransport, chronological_config, chronological_plan, wire

    package = build_design_package(ontology=ontology(), design_agreement=agreement())
    traces = {}
    for mode in ("chronological", "group_kfold"):
        if mode == "chronological":
            times = pd.date_range("2023-01-01", "2025-01-01", tz="UTC", inclusive="left")
            frame = pd.DataFrame({"x": range(len(times)), "outcome": range(10_000_000, 10_000_000 + len(times)),
                                  "origin": times, "target_on": times, "group": ["001"] * len(times)})
            settings = chronological_config()
            plan = chronological_plan()
        else:
            # Distinct lexical identities exercise exact parsing and fold assignment.
            keys = [str(i) for i in range(26)] + [f"{i:03d}" for i in range(26)]
            keys = list(dict.fromkeys(keys))
            frame = pd.DataFrame({"x": range(520), "outcome": range(10_000_000, 10_000_520),
                                  "group": [keys[i % len(keys)] for i in range(520)]})
            settings = config()
            plan = split_designer.SplitPlanProposal(
                split_mode=mode, confirmation_fraction=.2, n_splits=3,
                screen_fold_ids=["fold-1"], rationale="Use locked synthetic groups.",
            )
        source = root / f"{mode}.csv"
        frame.to_csv(source, index=False, lineterminator="\r\n", encoding="utf-8-sig")
        kwargs = dict(package=package, data_path=source, base_config=settings,
                      prompts_dir=checkout / "prompts")
        recorded = []

        def observe(function):
            def record(*args, **kw):
                folds = function(*args, **kw)
                recorded.extend((fold.fold_id, tuple(map(int, fold.train.index)),
                                 tuple(map(int, fold.evaluation.index))) for fold in folds)
                return folds
            return record

        with ExitStack() as stack:
            for name in ("_make_time_folds", "make_folds", "make_confirmation_folds"):
                stack.enter_context(patch.object(_referee_data, name, observe(getattr(_referee_data, name))))
            transport = RecordingTransport([wire(plan)])
            result = split_designer.design_splits_with_llm(transport, **kwargs)
            assert len(transport.contexts) == 1 and recorded
            # Synthetic targets never appear in the initial role request.
            context = asdict(transport.contexts[0])
            assert b"10000000" not in _encoded(context)
            first_folds = tuple(recorded)
            recorded.clear()
            no_proposal = RecordingTransport([])
            replay = split_designer.design_splits_with_llm(no_proposal, registered_plan=result["plan"], **kwargs)
            assert replay == {**result, "attempts": 0} and not no_proposal.contexts
            assert tuple(recorded) == first_folds
        traces[mode] = {
            "payload": _digest(context), "contract": _digest(result["contract"].model_dump(mode="json")),
            "recipe": _digest(result["recipe"]), "metadata": _digest(result["metadata"]),
            "plan": _digest(result["plan"]), "fold_membership": _digest(first_folds),
        }
    return traces


def main():
    role, checkout, output = sys.argv[1:]
    assert role in {"baseline", "candidate"}
    checkout = Path(checkout).resolve()
    output = Path(output).resolve()
    source = checkout / "src"
    sys.path.insert(0, str(checkout / "tests" / "local"))
    sys.path.insert(0, str(source))
    os.environ["HARNESS_PROJECT_ROOT"] = str(checkout)
    old = output / "baseline-compat"
    os.environ["HARNESS_REFEREE_LEDGER"] = str(old / "ledger")

    from harness import studio, studio_lifecycle
    from harness.broker.codex_transport import CodexEphemeralTransport
    from harness.broker.transport import OpenAIResponsesTransport
    from harness.model_lab import referee, split_designer

    for module in (studio, studio_lifecycle, referee, split_designer):
        assert Path(module.__file__).resolve().is_relative_to(source)
    synthetic = output / role
    synthetic.mkdir()
    with ExitStack() as stack:
        for target, names in (
            (socket.socket, ("connect", "connect_ex")),
            (OpenAIResponsesTransport, ("send",)),
            (CodexEphemeralTransport, ("send",)),
            (studio, ("_launch", "_start_worker")),
            (referee, ("_fit_candidate", "_score_holdout", "freeze_and_evaluate_holdout", "run_development")),
        ):
            for name in names:
                stack.enter_context(patch.object(target, name, forbidden))
        traces = actual_split_traces(checkout, synthetic, split_designer)
        fingerprint = {"studio": studio_lifecycle.resume_contract(), "engine": referee._engine_digest()}
        # Positive check of the real same-source worker-generation gate; no process spawned.
        generation = "0" * 32
        studio_lifecycle.save(synthetic / "meta.json", {"resume_contract": fingerprint["studio"]})
        studio_lifecycle.register(synthetic, os.getpid(), generation)
        studio_lifecycle.check_worker(synthetic, generation)
        sealed = old / "manifest-shape-not-a-model"
        old_project = old / ("9" * 32)
        if role == "baseline":
            old.mkdir()
            # Genuine baseline manifest/registry binding; no model/target, train or score.
            referee._commit_run(sealed, {
                "recipe.json": b"{}", "report.json": b"{}", "candidate_pipeline.py": b"# not a model\n",
            })
            referee._open_run(sealed, check_engine=True)
            old_project.mkdir()
            studio_lifecycle.save(old_project / "meta.json", {"id": old_project.name,
                                                               "resume_contract": fingerprint["studio"]})
            studio_lifecycle.save(old_project / "state.json", {"status": "failed", "turn": 1})
            (old / "expected.json").write_bytes(_encoded({"fingerprints": fingerprint, "traces": traces}))
            print("baseline_import_and_anchor=ok")
            return
        before = _files(old)
        expected = json.loads((old / "expected.json").read_bytes())
        assert traces == expected["traces"], "Exact baseline differs in role, plan, metadata, recipe or fold membership"
        assert all(fingerprint[key] != expected["fingerprints"][key] for key in fingerprint)
        # Distinguish a changed engine from corrupted old bytes without disabling any guard.
        manifest = (sealed / "manifest.json").read_bytes()
        anchor = old / "ledger" / "runs" / f"{sha256(manifest).hexdigest()}.json"
        assert anchor.read_bytes() == manifest
        try:
            referee._open_run(sealed, check_engine=True)
        except ValueError as exc:
            assert "installed referee implementation or scoring dependencies differ" in str(exc)
        else:
            raise AssertionError("Changed referee should refuse a frozen baseline")
        stale = json.loads((old_project / "meta.json").read_bytes())
        failed = json.loads((old_project / "state.json").read_bytes())
        class CheckpointPathReached(Exception):
            pass

        # The compatible control has identical ID/status/turn and proceeds to
        # artifact checking. Only the mismatched original fingerprint stays out.
        def inspect_boundary(path):
            assert path == old_project
            raise CheckpointPathReached

        with patch.object(studio, "require_plain", inspect_boundary):
            try:
                studio._consultation_checkpoint(old_project, {**stale, "resume_contract": fingerprint["studio"]}, failed)
            except CheckpointPathReached:
                pass
            else:
                raise AssertionError("Resume compatibility control missed the artifact boundary")
            assert studio._consultation_checkpoint(old_project, stale, failed) is None
        assert _files(old) == before
        print("exact_split_parity=ok registered_replay=ok engine_mismatch_refused=ok "
              "studio_mismatch_refused=ok old_records_unchanged=ok")


if __name__ == "__main__":
    main()
