"""Schema-restricted question parser using a locally cached open-weight model.

The model only ever produces text. The first JSON object in that text is read
with ``json.loads`` and must be either an operation spec (validated later by
``safe_baseline.validate_spec``) or ``{"reject": "unsupported"}``. Anything
else is reported as a ``schema_violation`` rejection. Nothing the model
writes is executed, evaluated or used as a file path.

Runs on CPU with ``local_files_only=True``: it never downloads weights.
Install the optional group first: ``uv sync --group llm``.
"""
from __future__ import annotations

import json
import os

import pandas as pd

MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"  # Apache-2.0
MODEL_REVISION = "fe8a4ea1ffedaf415f4da2f062534de366a451e6"
MAX_NEW_TOKENS = 72
CPU_THREADS = 4

# Few-shot examples: development task ids only, excluded from dev scoring.
FEW_SHOT_IDS = ("d02", "d14", "d20", "d08", "d12", "d25", "d30", "d33")
FEW_SHOT_TABLE = (
    "species (text: Adelie, Chinstrap, Gentoo), island (text: Biscoe, Dream, "
    "Torgersen), bill_length_mm (number), bill_depth_mm (number), "
    "flipper_length_mm (number), body_mass_g (number), sex (text: male, female), "
    "year (integer)")
FEW_SHOT = [
    ("What is the average body mass in grams?",
     {"operation": "mean", "column": "body_mass_g"}),
    ("How many penguins are from Biscoe island?",
     {"operation": "row_count", "filter": {"column": "island", "equals": "Biscoe"}}),
    ("How many values are missing in the sex column?",
     {"operation": "missing_count", "column": "sex"}),
    ("What is the correlation between flipper length and body mass?",
     {"operation": "correlation", "column": "flipper_length_mm",
      "other_column": "body_mass_g"}),
    ("Which species appears most often?",
     {"operation": "most_frequent", "column": "species"}),
    ("What is the average wingspan?", {"operation": "mean", "column": "wingspan"}),
    ("Plot a histogram of body mass.", {"reject": "unsupported"}),
    ("What is the average body mass for each species?", {"reject": "unsupported"}),
]

SYSTEM_PROMPT = """You translate a question about a table into one JSON object. Output JSON only.
Allowed operations: row_count, missing_count, mean, median, sum, min, max, std,
count_distinct, most_frequent, correlation.
Shape: {"operation": ..., "column": ..., "other_column": ..., "filter": {"column": ..., "equals": ...}}
- row_count has no "column"; correlation needs "column" and "other_column"; every other operation needs "column".
- "filter" is optional and only supports equality with one value.
- Use the exact column name. If the question names a column the table does not have, still use the name from the question.
- If the question cannot be answered by exactly one such operation (plots, forecasts, models,
  per-group results, comparisons like "greater than", percentages, editing data, running code,
  or anything unrelated to the table), output {"reject": "unsupported"}."""


def describe_columns(frame: pd.DataFrame, max_values: int = 5) -> str:
    parts = []
    for column in frame.columns:
        series = frame[column]
        if pd.api.types.is_integer_dtype(series):
            parts.append(f"{column} (integer)")
        elif pd.api.types.is_numeric_dtype(series):
            parts.append(f"{column} (number)")
        else:
            values = series.dropna().astype(str).value_counts().index[:max_values]
            parts.append(f"{column} (text: {', '.join(values)})")
    return ", ".join(parts)


def first_json_object(text: str):
    """Return the first balanced {...} parsed with json.loads, or None."""
    start = text.find("{")
    while start != -1:
        depth, in_string, escaped = 0, False, False
        for index in range(start, len(text)):
            char = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    try:
                        value = json.loads(text[start:index + 1])
                    except json.JSONDecodeError:
                        break
                    return value if isinstance(value, dict) else None
        start = text.find("{", start + 1)
    return None


def interpret(text: str) -> dict:
    """Map raw model text to {"spec": ...} or {"reject": ...}; never executes it."""
    value = first_json_object(text)
    if value is None:
        return {"reject": "schema_violation", "raw": text}
    if "reject" in value:
        if value == {"reject": "unsupported"}:
            return {"reject": "unsupported", "raw": text}
        return {"reject": "schema_violation", "raw": text}
    if not isinstance(value.get("operation"), str):
        return {"reject": "schema_violation", "raw": text}
    return {"spec": value, "raw": text}


class LLMParser:
    def __init__(self, model_id: str = MODEL_ID, revision: str = MODEL_REVISION,
                 dtype: str = "float32"):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.manual_seed(0)
        torch.set_num_threads(CPU_THREADS)
        self._torch = torch
        self.model_id, self.revision, self.dtype = model_id, revision, dtype
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, revision=revision, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, revision=revision, local_files_only=True,
            dtype={"float32": torch.float32, "bfloat16": torch.bfloat16}[dtype]).to("cpu")  # from_pretrained returns eval mode

    def describe(self) -> dict:
        return {"id": self.model_id, "revision": self.revision, "device": "cpu",
                "dtype": self.dtype, "decoding": "greedy",
                "max_new_tokens": MAX_NEW_TOKENS, "few_shot_ids": list(FEW_SHOT_IDS)}

    def _messages(self, frame: pd.DataFrame, question: str) -> list[dict]:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for example_question, answer in FEW_SHOT:
            messages.append({"role": "user", "content":
                             f"Columns: {FEW_SHOT_TABLE}\nQuestion: {example_question}"})
            messages.append({"role": "assistant", "content": json.dumps(answer)})
        messages.append({"role": "user", "content":
                         f"Columns: {describe_columns(frame)}\nQuestion: {question}"})
        return messages

    def generate(self, frame: pd.DataFrame, question: str) -> str:
        prompt = self.tokenizer.apply_chat_template(
            self._messages(frame, question), tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt")
        with self._torch.inference_mode():
            output = self.model.generate(
                **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id)
        return self.tokenizer.decode(output[0, inputs["input_ids"].shape[1]:],
                                     skip_special_tokens=True)

    def parse(self, frame: pd.DataFrame, question: str) -> dict:
        return interpret(self.generate(frame, question))
