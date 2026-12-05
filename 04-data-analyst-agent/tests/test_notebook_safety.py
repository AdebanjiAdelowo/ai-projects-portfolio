"""Static notebook safety regression; does not execute the notebook or LLM."""
import ast
import json
from pathlib import Path


def test_dangerous_agent_is_explicitly_gated():
    notebook = Path(__file__).resolve().parents[1] / "notebooks/data_analyst_agent.ipynb"
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    sources = [("".join(c["source"]) if isinstance(c["source"], list) else c["source"])
               for c in cells if c["cell_type"] == "code"]
    dangerous = [s for s in sources if "allow_dangerous_code=True" in s]
    assert len(dangerous) == 1
    source = dangerous[0]
    ast.parse(source)
    assert "ENABLE_UNSAFE_PANDAS_AGENT" in source
    assert "raise RuntimeError" in source
    assert source.index("raise RuntimeError") < source.index("create_pandas_dataframe_agent(")
