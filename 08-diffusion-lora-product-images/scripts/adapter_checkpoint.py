"""Accelerate hooks that checkpoint adapters without copying frozen base weights."""
from pathlib import Path


def register_adapter_checkpoint_hooks(accelerator):
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file, save_file
    import torch

    def save_hook(models, weights, output_dir):
        if len(models) != 1 or len(weights) != 1:
            raise ValueError("Adapter checkpoints require exactly one model")
        if accelerator.is_main_process:
            model = accelerator.unwrap_model(models[0])
            state = get_peft_model_state_dict(model)
            if not state or not all(bool(torch.isfinite(v).all()) for v in state.values()):
                raise FloatingPointError("Invalid adapter checkpoint")
            state = {k: v.detach().cpu().contiguous() for k, v in state.items()}
            save_file(state, str(Path(output_dir) / "adapter_model.safetensors"))
        weights.pop()  # Accelerate still saves optimizer, scheduler, scaler and RNG.

    def load_hook(models, input_dir):
        if len(models) != 1:
            raise ValueError("Adapter checkpoints require exactly one model")
        model = accelerator.unwrap_model(models.pop())
        state = load_file(str(Path(input_dir) / "adapter_model.safetensors"))
        expected = get_peft_model_state_dict(model)
        if set(state) != set(expected) or any(state[k].shape != expected[k].shape for k in state):
            raise ValueError("Adapter checkpoint keys/shapes differ")
        if not all(bool(torch.isfinite(v).all()) for v in state.values()):
            raise FloatingPointError("Non-finite adapter checkpoint")
        result = set_peft_model_state_dict(model, state)
        if result.unexpected_keys:
            raise ValueError("Unexpected adapter checkpoint keys")

    accelerator.register_save_state_pre_hook(save_hook)
    accelerator.register_load_state_pre_hook(load_hook)
