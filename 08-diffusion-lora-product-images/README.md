# SDXL LoRA for Eyewear Identity

**Author** Adebanji Oluwatimileyin Adelowo

This project adapts the frozen SDXL 1.0 UNet with a low-rank adapter to
personalize one pair of pink sunglasses. The frozen experiment uses four
distinct DreamBooth photographs for training and one withheld photo for
identity review. A sixth photo was excluded for letterboxing. The
[image and prompt manifest](configs/eyewear_identity_v1.json) records source
credits, hashes, image roles, prompts and paired seeds.

## Results

A pipeline test on a separate development subject used one Tesla T4.
The initial four optimizer steps took 20.1 s and peaked at 7.99 GB of
allocated GPU memory. The resumed adapter matched the uninterrupted adapter
bit for bit. Both inference pipelines saved paired 512 px images. These
measurements characterize execution on the development subject.
[Smoke measurements and artifacts](results/identity_gpu_smoke_2026-11-08/execution_record.json)

Copy controls used 54 development photos from 10 subjects, with the
sunglasses excluded. At cosine similarity 0.98, SigLIP flagged all exact,
JPEG and 50% resize copies, 63% of center crops, and 17% of small rotations.
There were zero false flags among the distinct same-product controls at that
threshold. This exploratory screen can miss transformed copies and requires
manual review.

The 120-step eyewear pilot completed on one T4 in 433.9 seconds of worker
wall time, including setup and paired inference. The training loop took 268.2
seconds and peaked at 7.99 GB of allocated GPU memory. Across six matched
pairs, mean CLIP text-image cosine was 0.285 for base SDXL and 0.351 for
the LoRA adapter, a difference of +0.066. Visual review found partial identity
retention. Several outputs formed catalog collages or changed the frame
material and shape. The exploratory copy screen flagged zero of 12 images.
[Measurements](results/eyewear_pilot_2026-12-04/completed.json) ·
[Visual review](results/eyewear_pilot_2026-12-04/visual_review.md)

## Reproduction and limitations

Run `python scripts/prepare_eyewear.py --photos /path/to/pink_sunglasses
--output /path/to/eyewear-run` from this project directory to verify the
images and write the pinned training configuration. The [GPU runbook](GPU_RUNBOOK.md)
covers the CUDA command sequence and paired CPU evaluation.

One product and one held-out reference limit what can be inferred
about other designs or unseen viewpoints. Public source photos may also have
appeared in SDXL's training data. CLIP measures prompt alignment and visual
review assesses product identity and possible copying.
