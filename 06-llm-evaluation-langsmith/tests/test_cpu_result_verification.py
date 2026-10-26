"""Committed, text-free experiment evidence must fail closed when corrupted."""
import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("verify_cpu_t5_results", ROOT / "scripts/verify_cpu_t5_results.py")
verifier = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verifier)


@pytest.fixture
def evidence():
    def read(name):
        return json.loads((ROOT / "results" / f"cnndm_test500_cpu_t5_{name}_v1.json").read_text())
    return [read("scores"), read("per_article"),
            (ROOT / "results/cnndm_test_sample_seed0_n500.ids.txt").read_text().split(),
            read("protocol"), read("manifest")]


def test_committed_evidence_reproduces_without_models(evidence):
    assert verifier.verify(*evidence)["verified"]


@pytest.mark.parametrize("damage", ["duplicate_id", "changed_mean", "wrong_device", "wrong_revision"])
def test_corrupted_evidence_is_rejected(evidence, damage):
    args = copy.deepcopy(evidence)
    if damage == "duplicate_id":
        args[1]["articles"][1]["id"] = args[1]["articles"][0]["id"]
    elif damage == "changed_mean":
        args[0]["models"]["lead3"]["rouge1"]["mean"] += .01
    elif damage == "wrong_device":
        args[4]["runs"]["t5_base"]["sessions"][0]["device"] = "cuda"
    else:
        args[4]["runs"]["t5_base"]["resolved_revision"] = "0" * 40
    with pytest.raises(ValueError):
        verifier.verify(*args)
