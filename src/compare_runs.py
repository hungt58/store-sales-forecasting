"""Report old/new GRU curves and complete validation scores; no test access."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def compare(reference, candidate):
    reference, candidate = Path(reference), Path(candidate)
    old = json.loads((reference / "metrics.json").read_text())
    new = json.loads((candidate / "metrics.json").read_text())
    old_full = json.loads((reference / "validate_split_with_zeros/metrics.json").read_text())
    new_full = json.loads((candidate / "validate_split_with_zeros/metrics.json").read_text())
    old_checkpoint = torch.load(reference / "best_gru.pt", map_location="cpu", weights_only=False)
    new_checkpoint = torch.load(candidate / "best_gru.pt", map_location="cpu", weights_only=False)
    if old_checkpoint["model_args"] != new_checkpoint["model_args"]:
        raise ValueError("Kiến trúc giữa các lượt chạy không giống nhau")
    if old["input_sha256"] != new["input_sha256"]:
        raise ValueError("Các lượt chạy không dùng cùng dữ liệu huấn luyện/validation")
    if old_full["validation_sha256"] != new_full["validation_sha256"]:
        raise ValueError("Các lượt đánh giá không dùng cùng file validation có zeros")
    curves = {}
    for name, run in (("reference", old), ("candidate", new)):
        curves[name] = [{**epoch, "train_loss_mse": epoch.get("train_loss_mse", epoch["train_log_rmse"]**2)}
                        for epoch in run["history"]]
    selected_new = next(e for e in curves["candidate"] if e["epoch"] == new["best_epoch"])
    old_steps = max(float(s["step"]) for s in old_checkpoint["optimizer_state_dict"]["state"].values())
    new_steps = max(float(s["step"]) for s in new_checkpoint["optimizer_state_dict"]["state"].values())
    a = pd.read_csv(reference / "validate_predictions.csv")
    b = pd.read_csv(candidate / "validate_predictions.csv")
    joined = a[["id", "family", "sales", "gru_log_sales"]].merge(
        b[["id", "gru_log_sales"]], on="id", suffixes=("_old", "_new"), validate="one_to_one")
    if len(joined) != len(a) or len(a) != len(b):
        raise ValueError("Không đủ các dòng validation chung")
    truth = np.log1p(joined.sales)
    joined["old_squared_error"] = (truth-joined.gru_log_sales_old)**2
    joined["new_squared_error"] = (truth-joined.gru_log_sales_new)**2
    family = joined.groupby("family")[["old_squared_error", "new_squared_error"]].mean()
    family["delta_mse"] = family.new_squared_error-family.old_squared_error
    report = {
        "reference": str(reference), "candidate": str(candidate),
        "architecture_unchanged": True, "model_args": old_checkpoint["model_args"],
        "same_input_hashes": True, "history": curves,
        "reference_best_epoch": old["best_epoch"], "candidate_best_epoch": new["best_epoch"],
        "reference_validation_rmsle": old["validation_rmsle"],
        "candidate_validation_rmsle": new["validation_rmsle"],
        "candidate_improved": new["validation_rmsle"] < old["validation_rmsle"],
        "validation_rmsle_delta": new["validation_rmsle"]-old["validation_rmsle"],
        "reference_optimizer_steps_at_best": old_steps,
        "candidate_optimizer_steps_at_best": new_steps,
        "reference_with_zeros": old_full, "candidate_with_zeros": new_full,
        "worst_family_changes": family.sort_values("delta_mse", ascending=False).reset_index().head(8).to_dict("records"),
        "caveat": "Stride, patience, LR and scheduler changed together; this comparison cannot isolate a causal stride effect.",
    }
    (candidate / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
    lines = ["| Cấu hình / dữ liệu | Epoch | Train MSE log1p | GRU RMSLE | Naive RMSLE |",
             "|---|---:|---:|---:|---:|"]
    old_label = (f"Cũ: stride={old['config']['stride']}, lr={old['config']['learning_rate']:g}, "
                 f"patience={old['config']['patience']}")
    new_label = (f"Mới: stride={new['config']['stride']}, lr={new['config']['learning_rate']:g} "
                 f"+ {new['config'].get('lr_scheduler', 'none')}, patience={new['config']['patience']}; best")
    for epoch in curves["reference"]:
        lines.append(f"| {old_label} | {epoch['epoch']} | {epoch['train_loss_mse']:.6f} | {epoch['validation_rmsle']:.6f} | {old['baseline_validation_rmsle']:.6f} |")
    lines.append(f"| {new_label} | {new['best_epoch']} | {selected_new['train_loss_mse']:.6f} | {new['validation_rmsle']:.6f} | {new['baseline_validation_rmsle']:.6f} |")
    for name, full in (("Cũ / validation có zeros", old_full), ("Mới / validation có zeros", new_full)):
        lines.append(f"| {name} | {full['checkpoint_epoch']} | — | {full['gru_rmsle']:.6f} | {full['baseline_rmsle']:.6f} |")
    print("\n".join(lines))
    print(f"Candidate RMSLE delta: {report['validation_rmsle_delta']:+.6f}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args()
    compare(args.reference, args.candidate)
