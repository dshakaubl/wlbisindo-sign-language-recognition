import json
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
runs_dir = repo_root / "results/production_ssf/results"

expected_runs = [
    f"{fold}_{model}_s{s}_ssf"
    for fold in ["B3", "B4"]
    for model in ["spoter", "siformer"]
    for s in range(3)
]

print("=" * 80)
print(f"VERIFIKASI KELENGKAPAN 12 RUN BATCH 2 (B3 + B4 SSF)")
print("=" * 80)

missing_runs = []
run_summaries = {}

for r in sorted(expected_runs):
    r_dir = runs_dir / r
    if not r_dir.exists():
        missing_runs.append(r)
        continue

    files = [f.name for f in r_dir.iterdir()]
    has_sum = "summary.json" in files
    has_cfg = "config.json" in files
    has_hist = "history.csv" in files
    has_pred = "predictions.csv" in files
    has_model = any("best" in f for f in files)

    if not (has_sum and has_cfg and has_hist and has_pred and has_model):
        print(f"[INCOMPLETE] {r}: files={files}")

    with open(r_dir / "summary.json", "r", encoding="utf-8") as fp:
        sdata = json.load(fp)
    run_summaries[r] = sdata

    macro = sdata.get("test_macro_top1", 0) * 100
    micro = sdata.get("micro_top1", 0) * 100
    dur = sdata.get("total_durasi", 0)
    ssf = sdata.get("ssf")
    t_val = sdata.get("threshold_T")
    th_v = sdata.get("torch_version")
    b_ep = sdata.get("best_epoch")

    print(f"{r:20s} | macro: {macro:6.2f}% | micro: {micro:6.2f}% | best_ep: {b_ep:2d} | dur: {dur:7.1f}s | ssf={ssf} | T={t_val} | torch={th_v}")

assert len(missing_runs) == 0, f"Missing runs: {missing_runs}"
assert len(run_summaries) == 12, f"Expected 12 runs, got {len(run_summaries)}"
print(f"\n-> Seluruh 12 run Batch 2 verified LENGKAP dan VALID!")

# Perbandingan environment dengan run lama
old_p = repo_root / "results/production/B/results/B3_spoter_s0/summary.json"
new_p = runs_dir / "B3_spoter_s0_ssf/summary.json"

with open(old_p, "r", encoding="utf-8") as fp:
    old_data = json.load(fp)
with open(new_p, "r", encoding="utf-8") as fp:
    new_data = json.load(fp)

print("\n" + "=" * 80)
print("PERBANDINGAN ENVIRONMENT: BATCH 2 SSF VS RUN LAMA")
print("=" * 80)
keys = ["python_version", "torch_version", "cuda_version", "gpu_name", "gpus_used", "split", "model", "seed"]
for k in keys:
    old_val = str(old_data.get(k))
    new_val = str(new_data.get(k))
    match_str = "[COCOK]" if old_val == new_val else "[BEDA]"
    print(f"{k:20s} | Lama: {old_val:22s} | SSF: {new_val:22s} | {match_str}")

assert new_data.get("torch_version") == "2.11.0+cu128", f"Torch mismatch: {new_data.get('torch_version')}"
print("\n-> torch_version VALID dan IDENTIK dengan 2.11.0+cu128.")

# Periksa durasi aktual kernel dari run-batch-scenario-a.log
log_p = repo_root / "results/production_ssf/run-batch-scenario-a.log"
print("\n" + "=" * 80)
print("DURASI AKTUAL KERNEL DARI LOG")
print("=" * 80)
if log_p.exists():
    with open(log_p, "r", encoding="utf-8", errors="ignore") as fp:
        lines = fp.readlines()
    for l in lines[-30:]:
        print(l.rstrip())
