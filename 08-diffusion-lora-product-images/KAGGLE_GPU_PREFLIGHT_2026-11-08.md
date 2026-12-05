# GPU smoke attempt and CUDA preflight correction

The approved private Kaggle run stopped in preflight after 52.29 seconds of
wrapper wall time. The account displayed 25.46 GPU-hours before submission
and 25.38 afterward, with a reset on November 14. These readings are shared
account quota, so their difference is not a per-run charge measurement.
[Kaggle run](https://www.kaggle.com/code/adebanjiadelowo/diff08-identity-smoke-py313-20261108)

Kaggle supplied a Tesla T4, Python 3.13.16, PyTorch 2.11.0+cu130, and
torchvision 0.26.0+cu130. The dependency overlay installed and the trainer
and inference modules imported. The worker then rejected the CUDA 13.0
build because its check required 12.8. The tensor check and SDXL download
were never reached. The run recorded zero optimizer updates and zero
generated images.
[Execution record](results/kaggle_gpu_preflight_2026-11-08/execution_record.json)

The new dataset upload stalled. The submitted wrapper staged the existing
private dataset, overlaid three updated code and configuration files, and
verified every file against the prepared manifest. It reported the expected
bundle SHA-256. The stalled local upload process was stopped.

The profile now admits CUDA 12.8 and 13.0. Before any model download, the
worker reports unsupported or unavailable CUDA explicitly and still requires
a successful tensor operation. The regression suite recorded 115 passed and
2 skipped. Lint and the diff check passed. CUDA tensor execution and full
SDXL loading remain pending.

The corrected bundle is under `outputs/kaggle_identity_cuda13_20261108`.
Its SHA-256 is
`fa32e2f10c65be5d017592f644c16b72ca4769c22d00cf859611733a60050db5`.
The proposed retry keeps the same five photos, pinned SDXL model, 2,700-second
limit, six planned optimizer updates including resume, and four smoke images
at $0. A further submission requires a fresh approval under the agreed
no-automatic-retry policy.

## CUDA 13 retry and first-batch correction

The approved CUDA 13 retry passed the GPU tensor check, verified the pinned
SDXL files, loaded the model components, and reached the first training batch.
It stopped after 151.85 seconds of wrapper wall time with zero optimizer
updates and zero generated images. The quota readings were 25.31 hours
before submission and 25.20 afterward.
[Kaggle run](https://www.kaggle.com/code/adebanjiadelowo/diff08-identity-smoke-cuda13-20261108)

The SDXL time conditioning function created a CPU target-size tensor and tried
to concatenate it with metadata already on CUDA. The function now places all
three tensors on the requested device and dtype before concatenation. The
regression test checks exact CPU values and uses PyTorch's meta device to
exercise device placement without a GPU. The two Torch tests passed.
The CPU suite gave 115 passed and 2 skipped. Lint and the diff check passed.
[Execution record](results/kaggle_gpu_cuda13_2026-11-08/execution_record.json)

The next local bundle is under `outputs/kaggle_identity_devicefix_20261108`.
Its SHA-256 is
`f7f78cb93a13ddc27954cec45bfb6fb2c8ba561b1603dc122629113ef57c21af`.
The prepared run keeps the 2,700-second cap, $0 budget, five photos, and
6.94 GB hosted model staging. It can reuse the existing private photos
with the updated trainer and runtime files. Hosted validation of the
first-batch correction, checkpoint resume, and generation is pending.

## Successful device-fix run

The approved device-fix run completed on November 8 in 215.60 seconds on one
Tesla T4. It performed four initial optimizer updates and resumed checkpoint 2
for two further updates. All 1,120 saved optimizer parameter states carry the
expected step counters. The resumed optimizer file and final PEFT adapter file
are byte-identical to the initial step-4 artifacts. All 1,120 final adapter
tensors were independently compared on CPU on November 28.
[Completed Kaggle run](https://www.kaggle.com/code/adebanjiadelowo/diff08-identity-smoke-devicefix-20261108)

The run generated four distinct, non-uniform 512×512 PNG images from two prompts,
with matched seed 0 and two denoising steps per condition. The inference manifest
references the verified Diffusers-format adapter hash. Peak allocated training
VRAM was 7.99 GB decimal. Retained outputs totaled 308,476,398 bytes. Shared GPU
quota readings on the run date were 24.91 hours before and 24.74 after. These
readings do not describe the current quota or isolate this run's charge.
[Independent verification](results/identity_gpu_smoke_2026-11-08/independent_verification.json)

The smoke establishes execution of this bounded pipeline. Image quality,
identity preservation, memorization controls, and final-subject performance
remain unmeasured. Four training updates and two-step generation provide no
defensible quality comparison. Losses in the record are noisy training batches.
The recorded warnings cover optional TorchAO Tensor imports, upstream precision
and API deprecations, frozen text encoders without CLIP adapter keys, and
unauthenticated downloads. Quantized checkpoint compatibility remains untested.
[Execution record and warning assessment](results/identity_gpu_smoke_2026-11-08/execution_record.json)

Compact metadata and hashes are committed. Photos, weights, optimizer states,
and generated images remain in ignored output directories and private Kaggle
artifacts. The standalone verifier checks the downloaded optimizer counters,
adapter equality, inference hash, paired seeds and image files without inference.
Run from this project directory in the existing locked torch environment.

```sh
HF_HUB_OFFLINE=1 uv run --offline --locked python scripts/verify_identity_smoke.py \
  --artifacts outputs/kaggle_identity_devicefix_20261108_evidence \
  --adapters outputs/kaggle_identity_devicefix_20261108_adapter_verification
```

The next research step is to freeze the development training settings,
copy/transformation controls, and blind human rating protocol before a larger
approved experiment.
