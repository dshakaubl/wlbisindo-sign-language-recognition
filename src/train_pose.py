import os
import sys
import time
import json
import random
import argparse
import subprocess
from pathlib import Path
from typing import Dict, Any, List

# Prevent Python from writing .pyc files to keep third_party clean
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms


def get_git_commit() -> str:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            text=True,
            stderr=subprocess.DEVNULL
        ).strip()
        if commit:
            return commit
    except Exception:
        pass

    # Fallback to COMMIT file in code dataset root or candidate directories
    commit_candidates = [
        Path(__file__).resolve().parent.parent / "COMMIT",
        Path(__file__).resolve().parent / "COMMIT",
        Path.cwd() / "COMMIT",
    ]
    if Path("/kaggle/input").exists():
        commit_candidates.extend(Path("/kaggle/input").glob("**/COMMIT"))

    for cand in commit_candidates:
        if cand.is_file():
            try:
                commit = cand.read_text(encoding="utf-8").strip()
                if commit:
                    return commit
            except Exception:
                pass
    return "unknown"


def register_dataset_module(repo_dir: Path) -> str:
    import importlib.util
    import types
    dataset_file = repo_dir / "datasets" / "czech_slr_dataset.py"
    if dataset_file.exists():
        spec = importlib.util.spec_from_file_location("datasets.czech_slr_dataset", dataset_file)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["datasets.czech_slr_dataset"] = mod
        if "datasets" not in sys.modules:
            pkg = types.ModuleType("datasets")
            pkg.__path__ = [str(repo_dir / "datasets")]
            pkg.czech_slr_dataset = mod
            sys.modules["datasets"] = pkg
        else:
            setattr(sys.modules["datasets"], "czech_slr_dataset", mod)
        spec.loader.exec_module(mod)
        return str(getattr(mod, "__file__", dataset_file))
    raise FileNotFoundError(f"czech_slr_dataset.py not found at {dataset_file}")


def setup_spoter_environment() -> str:
    candidates = [
        Path(__file__).resolve().parent.parent / "third_party" / "WL-BISINDO" / "spoter",
        Path(__file__).resolve().parent / "third_party" / "WL-BISINDO" / "spoter",
        Path.cwd() / "third_party" / "WL-BISINDO" / "spoter",
        Path.cwd() / "WL-BISINDO" / "spoter",
    ]
    spoter_dir = None
    for cand in candidates:
        if cand.exists():
            spoter_dir = cand.resolve()
            break
    if spoter_dir is None:
        for cand in Path.cwd().glob("**/WL-BISINDO/spoter"):
            if cand.exists():
                spoter_dir = cand.resolve()
                break
    if spoter_dir and str(spoter_dir) not in sys.path:
        sys.path.insert(0, str(spoter_dir))
    
    assert spoter_dir is not None, "Could not find spoter directory!"
    loaded_dataset_path = register_dataset_module(spoter_dir)
    norm_path = loaded_dataset_path.replace("\\", "/").lower()
    assert "/spoter/" in norm_path or norm_path.endswith("spoter/datasets/czech_slr_dataset.py"), (
        f"Assert failed: Loaded dataset file {loaded_dataset_path} is not in spoter/ folder!"
    )

    import spoter.spoter_model as sm

    # Monkey patch for PyTorch 2.x compatibility without modifying third_party files on disk
    orig_layer_init = sm.SPOTERTransformerDecoderLayer.__init__

    def patched_layer_init(self, *args, **kwargs):
        orig_layer_init(self, *args, **kwargs)
        class _DummySelfAttn:
            batch_first = False
        self.self_attn = _DummySelfAttn()

    sm.SPOTERTransformerDecoderLayer.__init__ = patched_layer_init

    orig_layer_forward = sm.SPOTERTransformerDecoderLayer.forward

    def patched_layer_forward(self, tgt, memory, *args, **kwargs):
        valid_keys = {"tgt_mask", "memory_mask", "tgt_key_padding_mask", "memory_key_padding_mask"}
        filtered_kwargs = {k: v for k, v in kwargs.items() if k in valid_keys}
        return orig_layer_forward(self, tgt, memory, *args, **filtered_kwargs)

    sm.SPOTERTransformerDecoderLayer.forward = patched_layer_forward
    return loaded_dataset_path


def setup_siformer_environment() -> str:
    candidates = [
        Path(__file__).resolve().parent.parent / "third_party" / "WL-BISINDO" / "Siformer",
        Path(__file__).resolve().parent / "third_party" / "WL-BISINDO" / "Siformer",
        Path.cwd() / "third_party" / "WL-BISINDO" / "Siformer",
        Path.cwd() / "WL-BISINDO" / "Siformer",
    ]
    siformer_dir = None
    for cand in candidates:
        if cand.exists():
            siformer_dir = cand.resolve()
            break
    if siformer_dir is None:
        for cand in Path.cwd().glob("**/WL-BISINDO/Siformer"):
            if cand.exists():
                siformer_dir = cand.resolve()
                break
    if siformer_dir and str(siformer_dir) not in sys.path:
        sys.path.insert(0, str(siformer_dir))

    assert siformer_dir is not None, "Could not find Siformer directory!"
    loaded_dataset_path = register_dataset_module(siformer_dir)
    norm_path = loaded_dataset_path.replace("\\", "/").lower()
    assert "/siformer/" in norm_path or norm_path.endswith("siformer/datasets/czech_slr_dataset.py"), (
        f"Assert failed: Loaded dataset file {loaded_dataset_path} is not in Siformer/ folder!"
    )
    return loaded_dataset_path


def compute_metrics(y_true: List[int], y_pred: List[int], y_top5: List[List[int]] = None):
    y_true_arr = np.array(y_true, dtype=int)
    y_pred_arr = np.array(y_pred, dtype=int)
    total_samples = len(y_true_arr)

    if total_samples == 0:
        return 0.0, 0.0, {}, 0.0

    micro_top1 = float(np.mean(y_pred_arr == y_true_arr))

    unique_classes = np.unique(y_true_arr)
    class_recalls = {}
    macro_recalls = []

    for c in unique_classes:
        mask = (y_true_arr == c)
        rec = float(np.mean(y_pred_arr[mask] == c))
        class_recalls[int(c)] = rec
        macro_recalls.append(rec)

    macro_top1 = float(np.mean(macro_recalls))

    macro_top5 = 0.0
    if y_top5 is not None:
        class_top5_recalls = []
        for c in unique_classes:
            mask = np.where(y_true_arr == c)[0]
            in_top5 = [y_true[idx] in y_top5[idx] for idx in mask]
            class_top5_recalls.append(float(np.mean(in_top5)))
        macro_top5 = float(np.mean(class_top5_recalls))

    return macro_top1, micro_top1, class_recalls, macro_top5


def train_one_epoch_spoter(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    pred_correct = 0
    total_samples = 0

    for data in dataloader:
        inputs, labels = data
        inputs = inputs.squeeze(0).to(device)
        labels = labels.to(device, dtype=torch.long)

        optimizer.zero_grad()
        outputs = model(inputs).expand(1, -1, -1)

        loss = criterion(outputs[0], labels[0])
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        pred = int(torch.argmax(F.softmax(outputs, dim=2)))
        if pred == int(labels[0][0]):
            pred_correct += 1
        total_samples += 1

    train_loss = running_loss / len(dataloader) if len(dataloader) > 0 else 0.0
    train_acc = pred_correct / total_samples if total_samples > 0 else 0.0
    return train_loss, train_acc


def eval_spoter(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    y_true = []
    y_pred = []
    top5_list = []
    top5_probs_list = []

    with torch.no_grad():
        for data in dataloader:
            inputs, labels = data
            inputs = inputs.squeeze(0).to(device)
            labels = labels.to(device, dtype=torch.long)

            outputs = model(inputs).expand(1, -1, -1)
            loss = criterion(outputs[0], labels[0])
            running_loss += loss.item()

            probs = F.softmax(outputs, dim=2)[0, 0]
            target = int(labels[0][0])
            pred = int(torch.argmax(probs))

            k = min(5, probs.size(0))
            topk_res = torch.topk(probs, k)
            top5_idx = topk_res.indices.tolist()
            top5_val = [round(float(v), 6) for v in topk_res.values.tolist()]

            y_true.append(target)
            y_pred.append(pred)
            top5_list.append(top5_idx)
            top5_probs_list.append(top5_val)

    val_loss = running_loss / len(dataloader) if len(dataloader) > 0 else 0.0
    macro_top1, micro_top1, class_recalls, macro_top5 = compute_metrics(y_true, y_pred, top5_list)
    return val_loss, macro_top1, micro_top1, class_recalls, macro_top5, y_true, y_pred, top5_list, top5_probs_list


def train_one_epoch_siformer(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    pred_correct = 0
    total_samples = 0

    for data in dataloader:
        l_hands, r_hands, bodies, labels = data
        l_hands = l_hands.to(device)
        r_hands = r_hands.to(device)
        bodies = bodies.to(device)
        labels = labels.to(device, dtype=torch.long)

        optimizer.zero_grad()
        outputs = model(l_hands, r_hands, bodies, training=True)
        if outputs.ndim == 1:
            outputs = outputs.unsqueeze(0)

        loss = criterion(outputs, labels.squeeze(1))
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, preds = torch.max(F.softmax(outputs, dim=1), 1)
        pred_correct += torch.sum(preds == labels.view(-1)).item()
        total_samples += labels.size(0)

    train_loss = running_loss / len(dataloader) if len(dataloader) > 0 else 0.0
    train_acc = pred_correct / total_samples if total_samples > 0 else 0.0
    return train_loss, train_acc


def eval_siformer(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    y_true = []
    y_pred = []
    top5_list = []
    top5_probs_list = []
    total_samples = 0

    with torch.no_grad():
        for data in dataloader:
            l_hands, r_hands, bodies, labels = data
            l_hands = l_hands.to(device)
            r_hands = r_hands.to(device)
            bodies = bodies.to(device)
            labels = labels.to(device, dtype=torch.long)

            for j in range(labels.size(0)):
                l_hand = l_hands[j].unsqueeze(0)
                r_hand = r_hands[j].unsqueeze(0)
                body = bodies[j].unsqueeze(0)
                label = labels[j]

                output = model(l_hand, r_hand, body, training=False)
                output = output.unsqueeze(0).expand(1, -1, -1)

                loss = criterion(output[0], label)
                running_loss += loss.item()
                total_samples += 1

                probs = F.softmax(output, dim=2)[0, 0]
                target = int(label[0])
                pred = int(torch.argmax(probs))

                k = min(5, probs.size(0))
                topk_res = torch.topk(probs, k)
                top5_idx = topk_res.indices.tolist()
                top5_val = [round(float(v), 6) for v in topk_res.values.tolist()]

                y_true.append(target)
                y_pred.append(pred)
                top5_list.append(top5_idx)
                top5_probs_list.append(top5_val)

    val_loss = running_loss / total_samples if total_samples > 0 else 0.0
    macro_top1, micro_top1, class_recalls, macro_top5 = compute_metrics(y_true, y_pred, top5_list)
    return val_loss, macro_top1, micro_top1, class_recalls, macro_top5, y_true, y_pred, top5_list, top5_probs_list


def main():
    parser = argparse.ArgumentParser(description="Train SPOTER or SiFormer on WL-BISINDO poses")
    parser.add_argument("--model", type=str, required=True, choices=["spoter", "siformer"])
    parser.add_argument("--split", type=str, required=True, choices=["A", "B1", "B2", "B3", "B4", "B5"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--csv_root", type=str, default="data/csv")
    parser.add_argument("--out_root", type=str, default="results")
    parser.add_argument("--run_id", type=str, default=None, help="Custom run_id (e.g. B4_spoter_s0_ssf)")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--ssf", action="store_true", help="Enable signing-space filter mode")

    args = parser.parse_args()

    # Seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    os.environ["PYTHONHASHSEED"] = str(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True

    g = torch.Generator()
    g.manual_seed(args.seed)

    # Device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    print(f"Using device: {device}")

    # Output directory
    run_id = args.run_id if args.run_id is not None else f"{args.split}_{args.model}_s{args.seed}"
    out_dir = Path(args.out_root) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # Setup environment & imports per model
    if args.model == "spoter":
        loaded_dataset_file = setup_spoter_environment()
        from spoter.spoter_model import SPOTER
        from spoter.gaussian_noise import GaussianNoise
        from datasets.czech_slr_dataset import CzechSLRDataset

        num_classes = 32
        hidden_dim = 108
        batch_size = 1
        lr = 0.001

        model = SPOTER(num_classes=num_classes, hidden_dim=hidden_dim).to(device)
        optimizer = optim.SGD(model.parameters(), lr=lr)
        scheduler = None
        criterion = nn.CrossEntropyLoss()

        config = {
            "model": "spoter",
            "split": args.split,
            "seed": args.seed,
            "epochs": args.epochs,
            "num_classes": num_classes,
            "hidden_dim": hidden_dim,
            "batch_size": batch_size,
            "lr": lr,
            "optimizer": "SGD",
            "optimizer_params": {"lr": lr},
            "scheduler": None,
            "criterion": "CrossEntropyLoss",
            "gaussian_mean": 0,
            "gaussian_std": 0.001,
            "augmentations_train": True,
            "augmentations_prob": 0.5,
            "device": str(device),
            "csv_root": args.csv_root,
            "out_root": args.out_root,
            "czech_slr_dataset_file": loaded_dataset_file
        }

    else:  # siformer
        loaded_dataset_file = setup_siformer_environment()
        from siformer.model import SiFormer
        from siformer.gaussian_noise import GaussianNoise
        from datasets.czech_slr_dataset import CzechSLRDataset

        num_classes = 32
        num_seq_elements = 108
        batch_size = 24
        lr = 0.0005
        attn_type = "prob"
        num_enc_layers = 3
        num_dec_layers = 2
        ia_encoder = True
        ia_decoder = False
        patience = 1

        model = SiFormer(
            num_classes=num_classes,
            num_hid=num_seq_elements,
            attn_type=attn_type,
            num_enc_layers=num_enc_layers,
            num_dec_layers=num_dec_layers,
            device=device,
            IA_encoder=ia_encoder,
            IA_decoder=ia_decoder,
            patience=patience
        ).to(device)

        optimizer = optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=1e-8)
        scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[60, 80], gamma=0.1)
        criterion = nn.CrossEntropyLoss()

        config = {
            "model": "siformer",
            "split": args.split,
            "seed": args.seed,
            "epochs": args.epochs,
            "num_classes": num_classes,
            "num_seq_elements": num_seq_elements,
            "batch_size": batch_size,
            "lr": lr,
            "lr_source": "README WL-BISINDO",
            "attn_type": attn_type,
            "num_enc_layers": num_enc_layers,
            "num_dec_layers": num_dec_layers,
            "IA_encoder": ia_encoder,
            "IA_decoder": ia_decoder,
            "patience": patience,
            "FIM": True,
            "optimizer": "AdamW",
            "optimizer_params": {"lr": lr, "betas": [0.9, 0.999], "weight_decay": 1e-8},
            "scheduler": "MultiStepLR",
            "scheduler_params": {"milestones": [60, 80], "gamma": 0.1},
            "criterion": "CrossEntropyLoss",
            "gaussian_mean": 0,
            "gaussian_std": 0.001,
            "augmentations_train": True,
            "augmentations_prob": 0.5,
            "device": str(device),
            "csv_root": args.csv_root,
            "out_root": args.out_root,
            "czech_slr_dataset_file": loaded_dataset_file
        }

    # Dataset paths
    train_csv = Path(args.csv_root) / args.model / f"{args.split}_train.csv"
    val_csv = Path(args.csv_root) / args.model / f"{args.split}_val.csv"
    test_csv = Path(args.csv_root) / args.model / f"{args.split}_test.csv"

    config["train_csv_path"] = str(train_csv)
    config["val_csv_path"] = str(val_csv)
    config["test_csv_path"] = str(test_csv)

    is_ssf = getattr(args, "ssf", False) or ("csv_ssf" in str(args.csv_root))
    threshold_T = None
    if is_ssf:
        assert "csv_ssf" in str(train_csv), f"Assert failed: SSF mode requires CSV path containing 'csv_ssf', got {train_csv}"
        assert "csv_ssf" in str(val_csv), f"Assert failed: SSF mode requires CSV path containing 'csv_ssf', got {val_csv}"
        assert "csv_ssf" in str(test_csv), f"Assert failed: SSF mode requires CSV path containing 'csv_ssf', got {test_csv}"

        th_candidates = [
            Path(args.csv_root) / "thresholds.json",
            Path(args.csv_root).parent / "thresholds.json",
            Path(args.csv_root).parent / "csv_ssf" / "thresholds.json",
            Path(__file__).resolve().parent.parent / "data" / "csv_ssf" / "thresholds.json",
        ]
        if Path("/kaggle/input").exists():
            th_candidates.extend(Path("/kaggle/input").glob("**/thresholds.json"))

        for cand in th_candidates:
            if cand.is_file():
                try:
                    with open(cand, "r", encoding="utf-8") as f:
                        th_data = json.load(f)
                    if args.split in th_data and "T" in th_data[args.split]:
                        threshold_T = float(th_data[args.split]["T"])
                        break
                except Exception:
                    pass

        assert threshold_T is not None, f"Could not determine threshold T for split {args.split} in SSF mode!"

        config["ssf"] = True
        config["T"] = threshold_T
        config["threshold_T"] = threshold_T

    # Save config.json
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    # Training & validation data (test data is STRICTLY not loaded until training is finished)
    transform = transforms.Compose([GaussianNoise(0, 0.001)])
    train_dataset = CzechSLRDataset(str(train_csv), transform=transform, augmentations=True)
    val_dataset = CzechSLRDataset(str(val_csv))  # no transforms, augmentations=False

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, generator=g)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    start_epoch = 1
    best_val_macro_top1 = -1.0
    best_epoch = 0
    history_rows = []
    total_start_time = time.time()

    # Resume handling
    last_pt_path = out_dir / "last.pt"
    if args.resume and last_pt_path.exists():
        print(f"Resuming training from {last_pt_path}...")
        checkpoint = torch.load(last_pt_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if scheduler and checkpoint.get("scheduler_state_dict"):
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        start_epoch = checkpoint["epoch"] + 1
        best_val_macro_top1 = checkpoint["best_val_macro_top1"]
        best_epoch = checkpoint["best_epoch"]

        if "rng_state" in checkpoint:
            rng = checkpoint["rng_state"]
            torch.set_rng_state(rng["torch"])
            if torch.cuda.is_available() and rng.get("cuda") is not None:
                torch.cuda.set_rng_state_all(rng["cuda"])
            np.random.set_state(rng["numpy"])
            random.setstate(rng["python"])

        if "generator_state" in checkpoint and checkpoint["generator_state"] is not None:
            g.set_state(checkpoint["generator_state"])

        if "history" in checkpoint:
            history_rows = checkpoint["history"]
        elif (out_dir / "history.csv").exists():
            df_hist = pd.read_csv(out_dir / "history.csv")
            history_rows = df_hist.to_dict(orient="records")

        print(f"Resumed successfully at epoch {start_epoch}. Best val macro top-1: {best_val_macro_top1:.4f} (epoch {best_epoch})")

    # Training loop
    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time.time()

        if args.model == "spoter":
            train_loss, train_acc = train_one_epoch_spoter(model, train_loader, criterion, optimizer, device)
            val_loss, val_macro_top1, val_micro_top1, _, _, _, _, _, _ = eval_spoter(model, val_loader, criterion, device)
        else:
            train_loss, train_acc = train_one_epoch_siformer(model, train_loader, criterion, optimizer, device)
            val_loss, val_macro_top1, val_micro_top1, _, _, _, _, _, _ = eval_siformer(model, val_loader, criterion, device)
            if scheduler:
                scheduler.step()

        epoch_duration = round(time.time() - epoch_start, 4)
        current_lr = optimizer.param_groups[0]["lr"]

        print(f"Epoch [{epoch}/{args.epochs}] "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Macro-Top1: {val_macro_top1:.4f} Micro-Top1: {val_micro_top1:.4f} | "
              f"LR: {current_lr:.6f} Time: {epoch_duration:.2f}s")

        history_rows.append({
            "epoch": epoch,
            "train_loss": round(float(train_loss), 6),
            "train_acc": round(float(train_acc), 6),
            "val_loss": round(float(val_loss), 6),
            "val_macro_top1": round(float(val_macro_top1), 6),
            "val_micro_top1": round(float(val_micro_top1), 6),
            "lr": round(float(current_lr), 8),
            "durasi_epoch": epoch_duration
        })

        # Save best.pt strictly when val_macro_top1 > previous best
        if val_macro_top1 > best_val_macro_top1:
            best_val_macro_top1 = val_macro_top1
            best_epoch = epoch
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_macro_top1": val_macro_top1,
                "val_micro_top1": val_micro_top1,
                "val_loss": val_loss
            }, out_dir / "best.pt")
            print(f" -> New best model saved at epoch {epoch} with val macro top-1: {val_macro_top1:.4f}")

        # Save last.pt each epoch
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
            "best_epoch": best_epoch,
            "best_val_macro_top1": best_val_macro_top1,
            "rng_state": {
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "numpy": np.random.get_state(),
                "python": random.getstate()
            },
            "generator_state": g.get_state(),
            "history": history_rows
        }, out_dir / "last.pt")

        # Save history.csv
        df_history = pd.DataFrame(history_rows)
        df_history.to_csv(out_dir / "history.csv", index=False)

    print("\nTraining completed.")
    total_duration = time.time() - total_start_time

    # MARK: TESTING - Load best.pt and evaluate test set ONCE
    print("\n--- Evaluating Test Set with Best Checkpoint ---")
    best_pt_path = out_dir / "best.pt"
    if not best_pt_path.exists():
        raise FileNotFoundError(f"Best checkpoint not found at {best_pt_path}")

    best_ckpt = torch.load(best_pt_path, map_location=device)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model.eval()

    test_csv = Path(args.csv_root) / args.model / f"{args.split}_test.csv"
    test_df = pd.read_csv(test_csv)
    test_dataset = CzechSLRDataset(str(test_csv))
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    if args.model == "spoter":
        _, test_macro_top1, test_micro_top1, class_recalls, macro_top5, y_true, y_pred, top5_list, top5_probs_list = eval_spoter(
            model, test_loader, criterion, device
        )
    else:
        _, test_macro_top1, test_micro_top1, class_recalls, macro_top5, y_true, y_pred, top5_list, top5_probs_list = eval_siformer(
            model, test_loader, criterion, device
        )

    # Save predictions.csv
    pred_records = []
    for i in range(len(test_df)):
        pred_records.append({
            "video_id": str(test_df.iloc[i]["video_id"]),
            "signer_id": int(test_df.iloc[i]["signer_id"]),
            "label": int(test_df.iloc[i]["labels"]),
            "pred_top1": int(y_pred[i]),
            "top5": str(top5_list[i]),
            "skor_softmax_top5": str(top5_probs_list[i])
        })
    df_preds = pd.DataFrame(pred_records)
    df_preds.to_csv(out_dir / "predictions.csv", index=False)

    # Accuracy per signer
    df_preds["correct"] = (df_preds["label"] == df_preds["pred_top1"]).astype(int)
    acc_per_signer = {}
    for signer, grp in df_preds.groupby("signer_id"):
        acc_per_signer[str(signer)] = round(float(grp["correct"].mean()), 6)

    # Recall per class
    recall_per_class = {str(k): round(float(v), 6) for k, v in class_recalls.items()}

    # Environment and GPU info
    cuda_version = getattr(torch.version, "cuda", None)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    gpu_count_visible = torch.cuda.device_count()
    gpus_used = 1 if torch.cuda.is_available() else 0

    # Summary.json
    summary = {
        "run_id": run_id,
        "split": args.split,
        "model": args.model,
        "seed": args.seed,
        "git_commit": get_git_commit(),
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "cuda_version": cuda_version,
        "gpu_name": gpu_name,
        "gpu_count_visible": gpu_count_visible,
        "gpus_used": gpus_used,
        "gpu_usage_note": "Pelatihan memakai 1 GPU" if gpus_used > 0 else "Pelatihan memakai CPU",
        "device": str(device),
        "csv_root": str(args.csv_root),
        "train_csv_path": str(train_csv),
        "val_csv_path": str(val_csv),
        "test_csv_path": str(test_csv),
        "best_epoch": int(best_epoch),
        "val_terbaik": round(float(best_val_macro_top1), 6),
        "test_macro_top1": round(float(test_macro_top1), 6),
        "macro_top5": round(float(macro_top5), 6),
        "micro_top1": round(float(test_micro_top1), 6),
        "recall_per_kelas": recall_per_class,
        "akurasi_per_penutur": acc_per_signer,
        "total_durasi": round(float(total_duration), 2)
    }
    if is_ssf:
        summary["ssf"] = True
        summary["T"] = threshold_T
        summary["threshold_T"] = threshold_T

    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Test Evaluation Summary:")
    print(f"  Best Epoch: {best_epoch}")
    print(f"  Best Val Macro Top-1: {best_val_macro_top1:.4f}")
    print(f"  Test Macro Top-1: {test_macro_top1:.4f}")
    print(f"  Test Macro Top-5: {macro_top5:.4f}")
    print(f"  Test Micro Top-1: {test_micro_top1:.4f}")
    print(f"Output files saved to: {out_dir}")


if __name__ == "__main__":
    main()
