"""FIN-01 full run on Kaggle (approved: one full run, Tesla T4, <= 30 GPU-minutes in total).

Runs the reviewed commit unchanged: MODE=full APPROVED=yes bash gpu_jobs/run_job.sh FIN-01.
Frozen protocol: distill.py defaults (3 epochs, batch 16, lr 2e-5, T=3, alpha=0.7, seed 42).
Hard stops before any work if the runtime does not match; artifacts are hashed afterwards.
"""
import hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path

COMMIT = "2fbda1961f4883feeca6ca08b53cacbb516eccfc"
BUNDLE = "ai-projects-portfolio-2fbda19.bundle"
BUNDLE_SHA256 = "dae36da2ada3d73d5e679f0d4762eba1a928ad0e4cb2a20b8642a15da506dd5d"
JOB_TIMEOUT_S = 1440     # 24 min; kernel hard limit 1620 s; smoke used ~4 GPU-min under its own approval
RUN_ID = "2fbda19-full"
WORK = Path("/kaggle/working"); OUT = WORK / "runs"; META = WORK / "full_meta"
META.mkdir(parents=True, exist_ok=True)
t0 = time.time()

def sh(cmd):
    print("+", cmd, flush=True)
    return subprocess.run(cmd, shell=True, text=True, capture_output=True)

def stop(reason):
    print("PREFLIGHT FAILED:", reason, flush=True)
    (META / "preflight_failed.txt").write_text(reason + "\n")
    sys.exit(1)

# Phase 1: preflight (stop on any failure)
checks = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
checks["nvidia_smi"] = sh("nvidia-smi --query-gpu=index,name,memory.total,memory.used,driver_version,compute_cap "
                          "--format=csv,noheader").stdout.strip()
checks["python"] = sys.version.split()[0]
checks["disk_working_free_gb"] = round(shutil.disk_usage("/kaggle/working").free / 1e9, 1)
import torch
checks["torch_preinstalled"] = torch.__version__
checks["cuda_available"] = torch.cuda.is_available()
if torch.cuda.is_available():
    free, total = torch.cuda.mem_get_info(0)
    checks["gpu0"] = {"name": torch.cuda.get_device_name(0), "free_gb": round(free / 1e9, 2),
                      "total_gb": round(total / 1e9, 2), "compute_capability": list(torch.cuda.get_device_capability(0))}
(META / "preflight.json").write_text(json.dumps(checks, indent=2))
print(json.dumps(checks, indent=2), flush=True)
if not checks["cuda_available"]:
    stop("CUDA not available")
if "Tesla T4" not in checks["gpu0"]["name"]:
    stop(f"expected Tesla T4, got {checks['gpu0']['name']}")
if checks["gpu0"]["free_gb"] < 14:
    stop(f"only {checks['gpu0']['free_gb']} GB free on GPU 0")
if checks["disk_working_free_gb"] < 5:
    stop("less than 5 GB free in /kaggle/working")
bundles = sorted(Path("/kaggle/input").rglob(BUNDLE))
if not bundles:
    stop("source bundle not mounted")
digest = hashlib.sha256(bundles[0].read_bytes()).hexdigest()
checks["bundle_sha256"] = digest
(META / "preflight.json").write_text(json.dumps(checks, indent=2))
if digest != BUNDLE_SHA256:
    stop(f"bundle hash mismatch {digest}")
r = sh(f"git clone -q {bundles[0]} /kaggle/repo && git -C /kaggle/repo checkout -q {COMMIT} && "
       f"git -C /kaggle/repo rev-parse HEAD")
if r.returncode or COMMIT not in r.stdout:
    stop("checkout failed: " + r.stdout + r.stderr)
shutil.copy("/kaggle/repo/gpu_jobs/requirements/fin01.txt", META / "requirements_fin01.txt")

# Phase 2: the approved command, with GPU memory/utilisation trace
monitor = subprocess.Popen("nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu "
                           f"--format=csv,noheader,nounits -l 2 > {META}/gpu_monitor.csv", shell=True)
env = {**os.environ, "MODE": "full", "APPROVED": "yes", "OUTPUT_ROOT": str(OUT), "RUN_ID": RUN_ID}
job_start = time.time()
with open(META / "job.log", "w") as log:
    try:
        proc = subprocess.run(["bash", "gpu_jobs/run_job.sh", "FIN-01"], cwd="/kaggle/repo", env=env,
                              stdout=log, stderr=subprocess.STDOUT, timeout=JOB_TIMEOUT_S)
        code, timed_out = proc.returncode, False
    except subprocess.TimeoutExpired:
        code, timed_out = None, True
job_seconds = round(time.time() - job_start, 1)
monitor.terminate()

# Phase 5: artifact integrity manifest
run_dir = OUT / "FIN-01" / RUN_ID
manifest = {}
for path in sorted(p for p in WORK.rglob("*") if p.is_file() and "runs/data" not in str(p)):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    manifest[str(path.relative_to(WORK))] = {"bytes": path.stat().st_size, "sha256": h.hexdigest()}
(META / "artifact_manifest.json").write_text(json.dumps(manifest, indent=2))

peak, util = {}, {}
for line in (META / "gpu_monitor.csv").read_text().splitlines():
    parts = [p.strip() for p in line.split(",")]
    if len(parts) >= 5 and parts[2].isdigit():
        peak[parts[1]] = max(peak.get(parts[1], 0), int(parts[2]))
        util.setdefault(parts[1], []).append(int(parts[4]))
summary = {"commit": COMMIT, "command": "MODE=full APPROVED=yes bash gpu_jobs/run_job.sh FIN-01",
           "exit_code": code, "timed_out": timed_out, "job_seconds": job_seconds,
           "kernel_seconds": round(time.time() - t0, 1), "peak_gpu_memory_used_mib_by_gpu": peak,
           "gpu_utilization_mean_pct_by_gpu": {k: round(sum(v) / len(v), 1) for k, v in util.items()},
           "gpu_utilization_samples": {k: len(v) for k, v in util.items()},
           "run_dir": str(run_dir), "artifacts": len(manifest)}
(META / "full_summary.json").write_text(json.dumps(summary, indent=2))
print(open(META / "job.log").read()[-8000:], flush=True)
print(json.dumps(summary, indent=2), flush=True)
sys.exit(0 if code == 0 else 3)
