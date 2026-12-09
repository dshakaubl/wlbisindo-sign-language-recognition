import json
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
old_p = repo_root / "results/production/B/results/B1_spoter_s0/summary.json"
new_p = repo_root / "results/production_ssf/results/B1_spoter_s0_ssf/summary.json"

with open(old_p, "r", encoding="utf-8") as fp:
    old_data = json.load(fp)

with open(new_p, "r", encoding="utf-8") as fp:
    new_data = json.load(fp)

print("=" * 80)
print("PERBANDINGAN ENVIRONMENT: RUN SSF VS RUN LAMA")
print("=" * 80)
keys = ["python_version", "torch_version", "cuda_version", "gpu_name", "gpus_used", "split", "model", "seed"]
for k in keys:
    old_val = str(old_data.get(k))
    new_val = str(new_data.get(k))
    match_str = "[COCOK]" if old_val == new_val else "[BEDA]"
    print(f"{k:20s} | Lama: {old_val:22s} | SSF: {new_val:22s} | {match_str}")

print("\nDetail SSF:")
print(f"ssf               : {new_data.get('ssf')}")
print(f"threshold_T       : {new_data.get('threshold_T')}")
print(f"train_csv_path    : {new_data.get('train_csv_path')}")

# Cek torch_version
assert new_data.get("torch_version") == "2.11.0+cu128", f"Torch mismatch: {new_data.get('torch_version')}"
print("\n-> torch_version VALID dan IDENTIK dengan 2.11.0+cu128.")

# Periksa durasi aktual dari run-batch-scenario-a.log
log_p = repo_root / "results/production_ssf/run-batch-scenario-a.log"
print("\n" + "=" * 80)
print("DURASI AKTUAL KERNEL DARI LOG")
print("=" * 80)
if log_p.exists():
    with open(log_p, "r", encoding="utf-8", errors="ignore") as fp:
        lines = fp.readlines()
    for l in lines[-30:]:
        print(l.rstrip())
else:
    print("run-batch-scenario-a.log tidak ditemukan.")
