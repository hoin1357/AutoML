"""Append search results to a shared case journal without confirmation or holdout scores."""

import json
import os
from pathlib import Path


def append_search_journal(
    case_dir: Path, *, code_sha256: str, search_primary_score: float,
    leakage_passed: bool | None, deployment_recommendation: str,
    candidate_id: str | None = None, parent_id: str | None = None, hypothesis: str | None = None,
    stage: str | None = None, family_id: str | None = None,
) -> None:
    record = {
        "candidate_id": code_sha256 if candidate_id is None else candidate_id,
        "parent_id": parent_id,
        "hypothesis": hypothesis,
        "code_sha256": code_sha256,
        "search_primary_score": search_primary_score,
        "leakage_passed": leakage_passed,
        "deployment_recommendation": deployment_recommendation,
        "confirmation_hidden": True,
    }
    optional = {"stage": stage, "family_id": family_id}
    record.update({key: value for key, value in optional.items() if value is not None})
    line = (json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    case_dir.mkdir(parents=True, exist_ok=True)
    with (case_dir / "search_journal.jsonl").open("ab") as stream:
        # Lock the journal itself so concurrent runs append complete records.
        if os.name == "nt":
            import msvcrt

            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        stream.seek(0, os.SEEK_END)
        stream.write(line)
        stream.flush()
        os.fsync(stream.fileno())
