"""Static integrity checks for every committed notebook; nothing is executed."""
from pathlib import Path

import nbformat
import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted(p for p in [*ROOT.glob("[0-9][0-9]-*/**/*.ipynb"), *ROOT.glob("gpu_jobs/*.ipynb")]
                   if ".ipynb_checkpoints" not in p.parts)


def test_notebooks_found():
    assert len(NOTEBOOKS) >= 9


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: str(p.relative_to(ROOT)))
def test_notebook_matches_nbformat_schema(path):
    notebook = nbformat.read(path, as_version=nbformat.NO_CONVERT)
    nbformat.validate(notebook)


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: str(p.relative_to(ROOT)))
def test_notebook_has_no_embedded_secrets(path):
    text = path.read_text(encoding="utf-8")
    for marker in ("sk-proj-", "sk-ant-", "hf_", "ghp_", "AKIA"):
        for line in text.splitlines():
            index = line.find(marker)
            # Literal key material is a long token after the prefix, not a variable name.
            if index >= 0 and len(line[index:].split('"')[0].split("\\")[0]) > 30:
                pytest.fail(f"Possible credential with prefix {marker!r} in {path.name}")
