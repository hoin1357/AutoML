
import os
from pathlib import Path

def _is_checkout(root: Path) -> bool:
    return (root / "pyproject.toml").is_file() and (root / "prompts" / "manifest.json").is_file()


def project_root() -> Path:
    if configured := os.getenv("HARNESS_PROJECT_ROOT"):
        root = Path(configured).resolve()
        if _is_checkout(root):
            return root
        raise ValueError("HARNESS_PROJECT_ROOT must point to the repository checkout.")
    for start in (Path.cwd(), Path(__file__).resolve().parent):
        for candidate in (start, *start.parents):
            if _is_checkout(candidate):
                return candidate
    raise FileNotFoundError("Run from the research harness checkout or set HARNESS_PROJECT_ROOT.")


def data_paths(root: Path) -> tuple[Path, Path]:
    database = Path(os.getenv("SERVICE_DATABASE_PATH", root / "var" / "service.sqlite3"))
    artifacts = Path(os.getenv("ARTIFACT_ROOT", root / "var" / "artifacts"))
    return database, artifacts
