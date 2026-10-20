"""The regenerated synthetic data must equal what the notebooks trained on."""
import hashlib
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "make_synthetic_dataset", ROOT / "scripts" / "make_synthetic_dataset.py")
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)

COMMITTED = ROOT / "data" / "synthetic_pairs_v1.csv"
COMMITTED_SHA256 = "dbfb1a38c4ef018186db6f95bfa1aec18e39eb71e913af6b8c186b87781be9b2"


def test_regeneration_matches_notebook_outputs():
    assert gen.verify(gen.build())


def test_regeneration_is_byte_identical_to_committed_csv(tmp_path):
    out = tmp_path / "pairs.csv"
    gen.build().to_csv(out, index=False, lineterminator="\n")
    assert out.read_bytes() == COMMITTED.read_bytes()
    assert hashlib.sha256(COMMITTED.read_bytes()).hexdigest() == COMMITTED_SHA256
