"""
Verifikasi val_dump.pkl MViTv2 (Tahap 11c Langkah 0).
Target:
A: 168 sampel, macro top-1 0.9938
B1: 420 sampel, macro top-1 0.9927
B2: 420 sampel, macro top-1 0.8750
B3: 320 sampel, macro top-1 0.7875
B4: 320 sampel, macro top-1 0.8656
B5: 420 sampel, macro top-1 0.9698
Toleransi: +-5e-5
"""

import json
import pickle
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

expected_targets = {
    "A":  (168, 0.9938),
    "B1": (420, 0.9927),
    "B2": (420, 0.8750),
    "B3": (320, 0.7875),
    "B4": (320, 0.8656),
    "B5": (420, 0.9698),
}


def verify():
    all_match = True
    print("=========================================================================")
    print("Verifikasi val_dump.pkl MViTv2 terhadap splits/*.json dan log server")
    print("=========================================================================")
    
    results = []
    
    for sp, (exp_n, exp_macro) in expected_targets.items():
        split_file = REPO_ROOT / "splits" / f"{sp}.json"
        with open(split_file, "r", encoding="utf-8") as f:
            recs = json.load(f)
        val_recs = [r for r in recs if r["split"] == "val"]
        n_split_val = len(val_recs)
        
        dump_path = REPO_ROOT / "results" / "mvit" / f"{sp}_mvit_s0" / "val_dump.pkl"
        if not dump_path.exists():
            print(f"[{sp}] GAGAL: Berkas {dump_path} tidak ditemukan!")
            all_match = False
            continue
            
        with open(dump_path, "rb") as f:
            dump = pickle.load(f)
        n_dump = len(dump)
        
        # Ekstrak label dan skor
        y_true = np.array([r["label"] for r in val_recs])
        raw_scores = []
        for sample in dump:
            ps = sample.get("pred_score") if isinstance(sample, dict) else getattr(sample, "pred_score", None)
            if hasattr(ps, "cpu"):
                arr = ps.detach().cpu().numpy()
            else:
                arr = np.array(ps)
            raw_scores.append(arr.flatten())
        raw_scores = np.stack(raw_scores)
        y_pred = np.argmax(raw_scores, axis=1)
        
        # MMAction2 mean_class_accuracy
        classes = np.unique(y_true)
        recalls = [np.mean(y_pred[y_true == c] == c) for c in classes]
        macro = float(np.mean(recalls))
        
        diff = abs(macro - exp_macro)
        n_match = (n_dump == exp_n) and (n_split_val == exp_n)
        macro_match = diff <= 5e-5
        
        status = "PASS" if (n_match and macro_match) else "FAIL"
        if status == "FAIL":
            all_match = False
            
        print(f"Split {sp:2s}: N={n_dump:3d} (exp {exp_n:3d}), Macro={macro:.6f} vs Log={exp_macro:.6f}, selisih={diff:.6f} -> [{status}]")
        results.append({
            "split": sp,
            "n_dump": n_dump,
            "n_expected": exp_n,
            "macro_calc": macro,
            "macro_server": exp_macro,
            "selisih": diff,
            "status": status
        })
        
    print("=========================================================================")
    if all_match:
        print("[VERIFIKASI SUKSES] Seluruh berkas val_dump.pkl 100% cocok dengan target!")
        return True, results
    else:
        print("[VERIFIKASI GAGAL] Ada ketidakcocokan data! Berhenti.")
        return False, results


if __name__ == "__main__":
    success, res = verify()
    if not success:
        exit(1)
