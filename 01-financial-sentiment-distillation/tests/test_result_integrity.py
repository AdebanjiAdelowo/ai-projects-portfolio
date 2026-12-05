"""Validate result exports and paired-analysis inputs without models or network."""
import ast
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("fin01_input_analysis", ROOT / "scripts/analyze_fin01.py")
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


def test_pruning_export_uses_saved_model_configuration():
    notebook = json.loads((ROOT / "notebooks/02_Model_Pruning.ipynb").read_text())
    export = next("".join(c["source"]) for c in notebook["cells"]
                  if c["cell_type"] == "code" and "pruning_results = {" in "".join(c["source"]))
    tree = ast.parse(export)
    assignment = next(node for node in tree.body if isinstance(node, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == "pruning_results" for t in node.targets))
    # Execute the actual export expression, without downloading models or running inference.
    scope = dict(model_student_save=SimpleNamespace(config=SimpleNamespace(num_hidden_layers=9)),
                 N_DROP=3, layers_to_drop=[0, 1, 11], result_head={}, result_layer={}, result_combined={})
    exec(compile(ast.Module(body=[assignment], type_ignores=[]), "pruning_export", "exec"), scope)
    saved = json.loads((ROOT / "pruning_results.json").read_text())
    assert saved["n_layers_remaining"] == scope["pruning_results"]["n_layers_remaining"] == 9
    assert saved["n_layers_remaining"] + len(saved["layers_dropped"]) == 12


@pytest.mark.parametrize("content", [
    "id,label,teacher\na,0,0\na,1,1\n",  # duplicate observations inflate certainty
    "id,label,teacher\n,0,0\n",
    "id,label\na,0\n",
    "id,label,teacher,teacher\na,0,0,1\n",  # DictReader silently discards one column
])
def test_analysis_rejects_invalid_prediction_schema(tmp_path, content):
    path = tmp_path / "test_predictions.csv"
    path.write_text(content)
    with pytest.raises(ValueError):
        analysis.read_predictions(path)


def test_analysis_rejects_unpaired_arrays():
    with pytest.raises(ValueError, match="every example"):
        analysis.analyse_split([0, 1, 2], {"teacher": [0, 1]}, 20, 0)


@pytest.mark.parametrize("case", ["empty_run", "overwrite", "zero_bootstrap"])
def test_analysis_cli_fails_before_writing_output(tmp_path, case):
    predictions = tmp_path / "test_predictions.csv"
    output = tmp_path / "analysis.json"
    args = ["--run-dir", str(tmp_path), "--output", str(output)]
    if case != "empty_run":
        predictions.write_text("id,label,teacher\na,0,0\n")
    if case == "overwrite":
        args[-1] = str(predictions)
    if case == "zero_bootstrap":
        args += ["--bootstrap", "0"]
    with pytest.raises(SystemExit) as caught:
        analysis.main(args)
    assert caught.value.code == 2
    assert not output.exists()
    if predictions.exists():
        assert predictions.read_text() == "id,label,teacher\na,0,0\n"
