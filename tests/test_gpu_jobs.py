"""Consistency of the GPU job manifest and the launcher's approval gate (no GPU needed)."""
import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "docs" / "audits" / "gpu_jobs.json").read_text())
LAUNCHER = (ROOT / "gpu_jobs" / "run_job.sh").read_text()
FETCH = (ROOT / "gpu_jobs" / "fetch_data.sh").read_text()


@pytest.mark.parametrize("job", MANIFEST["jobs"], ids=lambda j: j["id"])
def test_job_entrypoints_exist_and_launcher_handles_job(job):
    assert job["readiness"] in MANIFEST["readiness_levels"]
    assert job["gpu_run_completed"] is False or job["readiness"] == "GPU_READY"
    for path in re.findall(r"\d\d-[\w-]+/[\w/.-]+\.py", job.get("entrypoint", "")):
        assert (ROOT / path).exists(), path
    assert job["id"] in LAUNCHER and job["id"] in FETCH


def test_pinned_hashes_are_well_formed_and_match_manifest():
    pinned = set(re.findall(r"\b[0-9a-f]{64}\b", FETCH))
    for job in MANIFEST["jobs"]:
        for item in job.get("data", []):
            if "sha256" in item:
                assert item["sha256"] in pinned, (job["id"], item["name"])


def test_full_run_refused_without_approval(tmp_path):
    run = subprocess.run(["bash", str(ROOT / "gpu_jobs" / "run_job.sh"), "FIN-01"],
                         env={"PATH": "/usr/bin:/bin", "MODE": "full", "OUTPUT_ROOT": str(tmp_path)},
                         capture_output=True, text=True, cwd=ROOT)
    assert run.returncode == 3 and "APPROVED=yes" in run.stderr


def test_requirements_keep_platform_torch():
    for req in (ROOT / "gpu_jobs" / "requirements").glob("*.txt"):
        lines = [l for l in req.read_text().splitlines() if l and not l.startswith("#")]
        assert not any(l.split("=")[0].split(">")[0].strip() == "torch" for l in lines), req.name
