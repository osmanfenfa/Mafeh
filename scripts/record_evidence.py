"""Record reproducibility evidence: test results and an artefact manifest.

Writes documentation/test_results.json (every test with its outcome) and
documentation/evidence_manifest.json (git commit, timestamps, SHA-256 of the
source CSVs, pooled dataset files and the served model artefact, model version,
threshold and software versions). Run after training and benchmarking.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import unittest
from datetime import datetime, timezone
from importlib.metadata import version as package_version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import settings  # noqa: E402

DOCS = ROOT / "documentation"


def sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git(*args) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


class _Recorder(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.records = []

    def _add(self, test, outcome, detail=None):
        self.records.append({"test": test.id().replace("tests.test_research_pipeline.", ""), "outcome": outcome,
                             "detail": detail})

    def addSuccess(self, test):
        super().addSuccess(test)
        self._add(test, "passed")

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self._add(test, "failed", self._exc_info_to_string(err, test)[-500:])

    def addError(self, test, err):
        super().addError(test, err)
        self._add(test, "error", self._exc_info_to_string(err, test)[-500:])

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        self._add(test, "skipped", reason)


def run_tests() -> dict:
    suite = unittest.defaultTestLoader.loadTestsFromName("tests.test_research_pipeline")
    with open(DOCS / "test_output.txt", "w", encoding="utf-8") as stream:
        runner = unittest.TextTestRunner(stream=stream, verbosity=2, resultclass=_Recorder)
        result = runner.run(suite)
    outcomes = [r["outcome"] for r in result.records]
    return {
        "run_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": "python -m unittest discover tests (via scripts/record_evidence.py)",
        "total": len(outcomes), "passed": outcomes.count("passed"), "failed": outcomes.count("failed"),
        "errors": outcomes.count("error"), "skipped": outcomes.count("skipped"),
        "tests": result.records,
    }


def main() -> int:
    DOCS.mkdir(exist_ok=True)
    tests = run_tests()
    (DOCS / "test_results.json").write_text(json.dumps(tests, indent=2), encoding="utf-8")
    name = "pooled"
    version = settings.get_current_version(name)
    model_dir = settings.version_dir(name, version) if version else None
    metadata = json.loads((model_dir / "model_metadata.json").read_text()) if model_dir else {}
    manifest = json.loads((settings.POOLED_DIR / "manifest.json").read_text())
    evidence = {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "git": {"commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                "uncommitted_changes": bool(git("status", "--porcelain"))},
        "source_files": {s: {"file": i["file"], "sha256": i["sha256"], "license": i["license"]}
                         for s, i in manifest["sources"].items()},
        "pooled_dataset": {p.name: sha256(p) for p in sorted(settings.POOLED_DIR.glob("*")) if p.is_file()},
        "served_model": {
            "schema": name, "version": version,
            "artifact": str(model_dir.relative_to(ROOT) / "saved_model.pkl") if model_dir else None,
            "artifact_sha256": sha256(model_dir / "saved_model.pkl") if model_dir else None,
            "model_name": metadata.get("model_name"), "threshold": metadata.get("threshold"),
            "variants": metadata.get("variants"), "default_variant": metadata.get("default_variant"),
        },
        "reports": {p.name: sha256(p) for p in sorted(model_dir.glob("*.json"))} if model_dir else {},
        "api_evidence": {
            f"documentation/{name}": sha256(DOCS / name) if (DOCS / name).is_file() else None
            for name in ("api_benchmark.json", "api_benchmark_4workers.json", "pipeline_replay.json")
        },
        "tests": {k: tests[k] for k in ("total", "passed", "failed", "errors", "skipped")},
        "software": {"python": platform.python_version(), **{
            p: package_version(p) for p in ("numpy", "pandas", "scikit-learn", "xgboost", "lightgbm", "shap",
                                            "fairlearn", "fastapi", "scipy")}},
        "dependency_lock": "requirements-lock.txt",
        "random_seed": settings.RANDOM_STATE,
        "reproduce": [
            "python scripts/build_pooled_dataset.py",
            "python train.py",
            "API_RATE_LIMIT_PER_MINUTE=0 uvicorn app.main:app --port 8000 --workers 1  (separate terminal, API_KEY set)",
            "python scripts/benchmark_api.py --workers 1 --output documentation/api_benchmark.json",
            "python scripts/replay_pipeline.py --output documentation/pipeline_replay.json",
            "(restart the server with --workers 4) python scripts/benchmark_api.py --workers 4 --output documentation/api_benchmark_4workers.json",
            "python scripts/record_evidence.py",
            "python scripts/build_revised_chapters.py",
        ],
    }
    (DOCS / "evidence_manifest.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(f"tests: {tests['passed']} passed, {tests['failed']} failed, {tests['errors']} errors, {tests['skipped']} skipped")
    print(f"served model v{version} sha256 {evidence['served_model']['artifact_sha256']}")
    return 0 if tests["failed"] == 0 and tests["errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
