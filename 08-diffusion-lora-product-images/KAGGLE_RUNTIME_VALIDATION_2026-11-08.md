# Kaggle runtime validation

The private Kaggle CPU probe passed on Python 3.13.18, PyTorch 2.11.0+cpu,
and torchvision 0.26.0+cpu. It imported the trainer, exported an adapter from
a tiny random UNet, and passed the exact checkpoint restoration test. Setup
and verification took 56.24 seconds. The four selected wheels totaled
39,081,007 bytes. The probe performed zero optimizer updates and used zero
pretrained model files.

- [Successful CPU run](https://www.kaggle.com/code/adebanjiadelowo/diff08-runtime-py313-torchao-20261108)
- [Runtime result](results/kaggle_runtime_cpu_2026-11-08/runtime_result.json)
- [Wheel lock and hashes](results/kaggle_runtime_cpu_2026-11-08/host_overlay.lock)
- [Attempt records and log hashes](results/kaggle_runtime_cpu_2026-11-08/attempts.json)

The Python 3.12 image request supplied a Python 3.13 interpreter. The first
3.13 probe then failed in the host's `ensurepip`, so the environment now
inherits the host installer. The next probe installed the project pins and
exposed a Diffusers import failure with Kaggle's TorchAO 0.10.0. The separate
hosted profile pins TorchAO 0.17.0 for PyTorch 2.11.0. The local project lock
continues to cover Python 3.11 and 3.12.
[TorchAO compatibility table](https://github.com/pytorch/ao/issues/2919)

The GPU worker uses the same overlay installer, records the actual host and
hashes its selected wheels. It verifies the CUDA 12.8 runtime, a small CUDA
operation and the trainer imports before downloading the model. CUDA execution,
full SDXL loading, training, and generation remain pending. Local regression
verification recorded 114 passed and 2 skipped. The 24 focused runtime and
input tests also passed after the final TorchAO pin.

## Prepared GPU retry

The local private input bundle contains the same five verified `robot_toy`
photos and frozen prompts. Its size is 2,653,918 bytes and its SHA-256 is
`e4deead714aca17b0a2d972c888df70e88d820729ef05659644212dcc88e1719`.
The retry still requires explicit approval under the no-retry policy recorded
in the smoke proposal. It requests a free Kaggle T4 allocation with GPU 0
visible, a 2,700-second cap, $0 spending, and the 6,941,187,536-byte SDXL
download on Kaggle. It is limited to six planned optimizer updates including
resume and four smoke images.

After approval, check the available GPU quota. Submit from the repository
root only after the private dataset reports `ready`.

```sh
kaggle datasets create --path 08-diffusion-lora-product-images/outputs/kaggle_identity_py313_20261108/dataset --keep-tabular
kaggle datasets status adebanjiadelowo/diff08-identity-smoke-py313-20261108-inputs
kaggle kernels push --path 08-diffusion-lora-product-images/outputs/kaggle_identity_py313_20261108 --timeout 2700 --accelerator NvidiaTeslaT4
```
