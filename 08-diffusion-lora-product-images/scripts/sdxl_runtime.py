"""Small, dependency-free runtime checks shared by training and smoke preparation."""
import math
import re


def component_load_options(model_config, weights=False):
    revision = model_config.get("revision")
    if revision is not None and not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("SDXL revision must be a full 40-character commit or null for legacy/local runs")
    options = {"revision": revision,
               "local_files_only": bool(model_config.get("local_files_only", False))}
    if weights and model_config.get("variant"):
        options["variant"] = model_config["variant"]
    return options


def require_finite_loss(value):
    if not math.isfinite(float(value)):
        raise FloatingPointError("Non-finite diffusion loss; stop before the optimizer update")
