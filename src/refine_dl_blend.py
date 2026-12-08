"""Refine recent retail forecasts and choose one fully deep-learning submission."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.direct_features import DirectFeaturePanel
from src.ensemble import sales_from_logs
from src.metrics import rmsle
from src.mlp import DirectMLP, DirectMLPDataset, NumericStandardizer, embedding_ids, predict_mlp_batch
from src.predict import align_submission
from src.train_tcn_blend import (
    FIT_END, FIRST_WEIGHTS, HISTORY_COLUMNS, SECOND_WEIGHTS, TCNPanel, WeeklyTCN,
    forecast, mlp_forecast, read_history_after_fit, slice_period, tcn_forecast, tcn_history_frame,
)


SCHOOL = "SCHOOL AND OFFICE SUPPLIES"
KEYS = ["store_nbr", "family"]
RULES = ("gated_original", "gated_tcn_refit", "gated_mlp_refit", "gated_both_refit")


def fit_tcn(frozen, history, raw_dir, cutoff):
    """Adapt the TCN head with completed recent windows before the origin."""
    panel = TCNPanel(history, None, raw_dir, cutoff)
    p = panel.panel
    age = p.dates.get_loc(cutoff) - p.sample_cutoff_indices
    is_retail = np.array([family != SCHOOL for _, family in p.series_keys])
    recent = np.flatnonzero((age <= 150) & is_retail[p.sample_series])
    rng = np.random.default_rng(21)
    torch.manual_seed(21)
    predictor = deepcopy(frozen)
    frozen.eval()
    predictor.eval()
    predictor.head.train()
    for parameter in predictor.parameters():
        parameter.requires_grad_(False)
    for parameter in predictor.head.parameters():
        parameter.requires_grad_(True)
    optimizer = torch.optim.AdamW(predictor.head.parameters(), lr=.00023, weight_decay=.002)
    batches = 0
    for _ in range(2):
        order = rng.permutation(recent)
        for start in range(0, len(order), 768):
            indices = order[start:start+768]
            inputs, target, mask = panel.batch(indices, with_labels=True)
            if not mask.any():
                continue
            with torch.no_grad():
                old = frozen(*inputs)[mask]
            new = predictor(*inputs)[mask]
            loss = (new-target[mask]).square().mean() + .20*(new-old).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite TCN refit loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(predictor.head.parameters(), 1.)
            optimizer.step()
            batches += 1
    predictor.eval()
    return predictor, {"windows": len(recent), "updates": batches, "epochs": 2}


def fit_mlp(saved, history, raw_dir, cutoff):
    """Fine-tune the established direct MLP with recent raw sales and preserved mapping."""
    panel = DirectFeaturePanel(history, history.iloc[:0], raw_dir/"holidays_events.csv", raw_dir/"stores.csv")
    if panel.cutoff != cutoff:
        raise ValueError("MLP training history has the wrong cutoff")
    expected = saved["feature_metadata"]
    if ({str(k): v for k, v in panel.store_to_id.items()} != expected["store_to_id"]
            or panel.family_to_id != expected["family_to_id"]):
        raise ValueError("MLP embedding mapping changed")
    rng = np.random.default_rng(22)
    torch.manual_seed(22)
    n = 360_000
    series = rng.integers(0, len(panel.keys), n)
    origin = rng.integers(panel.cutoff_index-155, panel.cutoff_index-15, n)
    lead = rng.integers(1, 17, n)
    labels = panel.logs[series, origin+lead]
    availability = np.array([family != SCHOOL for _, family in panel.keys])
    ok = np.isfinite(labels) & (origin >= panel.first_observation[series]) & availability[series]
    series, origin, lead, labels = (value[ok] for value in (series, origin, lead, labels))
    if not ((origin + lead) <= panel.cutoff_index).all():
        raise ValueError("MLP fine-tune targets exceed the cutoff")
    scaler = NumericStandardizer.from_state(saved["scaler"])
    numeric, identity = [], []
    for start in range(0, len(labels), 16384):
        sel = slice(start, start+16384)
        features = panel.features(series[sel], origin[sel], lead[sel])
        numeric.append(scaler.transform(features))
        identity.append(embedding_ids(features))
    del panel
    dataset = DirectMLPDataset(np.concatenate(numeric), np.concatenate(identity), labels)
    frozen = DirectMLP(**saved["model_args"])
    frozen.load_state_dict(saved["model_state_dict"])
    frozen.eval()
    model = deepcopy(frozen)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00028, weight_decay=.002)
    batches = 0
    for _ in range(3):
        model.train()
        order = rng.permutation(len(dataset))
        for start in range(0, len(order), 4096):
            batch = dataset[order[start:start+4096]]
            with torch.no_grad():
                prior = predict_mlp_batch(frozen, batch)
            values = predict_mlp_batch(model, batch)
            loss = (values-batch["labels"]).square().mean() + .18*(values-prior).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite MLP refit loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            batches += 1
    return {**saved, "model_state_dict": model.state_dict(),
            "training_cutoff": str(cutoff.date())}, {"rows": len(dataset), "updates": batches, "epochs": 3}


def blend(components, is_school, refined_tcn=None, refined_mlp=None):
    base = np.asarray(FIRST_WEIGHTS) @ components
    updated = components.copy()
    if refined_tcn is not None:
        updated[2] = refined_tcn
    if refined_mlp is not None:
        updated[1] = refined_mlp
    return np.where(is_school, base, np.asarray(SECOND_WEIGHTS) @ updated)


def check(future, predictions):
    target = np.log1p(future.sales.to_numpy())
    is_school = future.family.eq(SCHOOL).to_numpy()
    scores, losses = {}, {}
    for rule, logs in predictions.items():
        err = (target-np.maximum(logs, 0))**2
        losses[rule] = err
        scores[rule] = {"rmsle":rmsle(future.sales, sales_from_logs(logs)),
                        "school_rmsle":float(np.sqrt(err[is_school].mean())),
                        "other_rmsle":float(np.sqrt(err[~is_school].mean()))}
    for rule, ls in losses.items():
        improvement = pd.Series(losses["two_models"]-ls).groupby(future.date.to_numpy()).mean()
        scores[rule]["days_better_than_two_models"] = int((improvement>0).sum())
    return scores


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(reference, output, name, threads, tcn_path):
    torch.set_num_threads(threads)
    raw_dir = reference/"data/raw"
    train = pd.read_csv(reference/"data/train_split.csv", usecols=HISTORY_COLUMNS, parse_dates=["date"])
    observed = pd.read_csv(raw_dir/"train.csv", usecols=HISTORY_COLUMNS, parse_dates=["date"])
    robust = tcn_history_frame(train, observed)
    source = reference/"models/mlp_val"
    protocol = json.loads((source/"protocol.json").read_text())
    gru_path = reference/protocol["gru_reference"]["directory"]/"best_gru.pt"
    mlp_path = source/"best_mlp.pt"
    hashes = {str(p):digest(p) for p in [gru_path, mlp_path, tcn_path, reference/"submission.csv"]}
    gru, mlp, state = (torch.load(p, map_location="cpu", weights_only=False) for p in [gru_path, mlp_path, tcn_path])
    if any(pd.Timestamp(p["training_cutoff"]) != FIT_END for p in (gru, mlp, state)):
        raise ValueError("The frozen checkpoints must end on 2017-07-14")
    tcn = WeeklyTCN(**state["model_args"])
    tcn.load_state_dict(state["model_state_dict"])
    windows = []
    output.mkdir(parents=True, exist_ok=False)
    for start, end in [("2017-07-15","2017-07-30"),("2017-07-31","2017-08-15")]:
        future = slice_period(observed, start, end)
        cutoff = future.date.min()-pd.Timedelta(days=1)
        known = future[["id","date","store_nbr","family","onpromotion"]]
        history = read_history_after_fit(train, observed, cutoff)
        retail = robust.loc[robust.date.le(cutoff)]
        cold = set(zip(future.store_nbr, future.family))-set(zip(train.store_nbr, train.family))
        frozen_forecasts = forecast(history, robust, known, raw_dir, cutoff, gru, mlp, tcn)
        print(f"{start} training refinements", flush=True)
        updated_tcn, tcn_stats = fit_tcn(tcn, retail, raw_dir, cutoff)
        updated_mlp, mlp_stats = fit_mlp(mlp, retail, raw_dir, cutoff)
        c = tcn_forecast(updated_tcn, TCNPanel(retail, known, raw_dir, cutoff), known)
        b = mlp_forecast(updated_mlp, retail, known, raw_dir)
        zero = np.array([k in cold for k in zip(future.store_nbr, future.family)])
        if not (np.equal(b[zero], 0).all() and np.equal(c[zero], 0).all()):
            raise ValueError("57-series zero policy changed")
        school = future.family.eq(SCHOOL).to_numpy()
        outputs = {"two_models":np.asarray(FIRST_WEIGHTS)@frozen_forecasts,
                   "original_three_all":np.asarray(SECOND_WEIGHTS)@frozen_forecasts,
                   "gated_original":blend(frozen_forecasts, school),
                   "gated_tcn_refit":blend(frozen_forecasts, school, refined_tcn=c),
                   "gated_mlp_refit":blend(frozen_forecasts, school, refined_mlp=b),
                   "gated_both_refit":blend(frozen_forecasts, school, refined_tcn=c, refined_mlp=b)}
        row = {"start": start, "end": end, "n": len(future),
               "scores": check(future, outputs), "tcn_training": tcn_stats, "mlp_training": mlp_stats}
        print(json.dumps(row), flush=True)
        windows.append(row)
    qualifying = [rule for rule in RULES if all(
        w["scores"][rule]["rmsle"] < w["scores"]["two_models"]["rmsle"] for w in windows
    )]
    if not qualifying:
        raise ValueError("No qualifying submission. The 16-day windows did not reproduce a gain.")
    def combined_mse(rule):
        return np.mean([w["scores"][rule]["rmsle"]**2 for w in windows])
    selected = min(qualifying, key=combined_mse)
    print(f"Selected {selected}. Forecasting competition dates with histories through 2017-08-15.", flush=True)
    cutoff = pd.Timestamp("2017-08-15")
    history = read_history_after_fit(train, observed, cutoff)
    retail = robust.loc[robust.date.le(cutoff)]
    future = slice_period(pd.read_csv(raw_dir/"test.csv", parse_dates=["date"]), "2017-08-16","2017-08-31")
    stack = forecast(history, robust, future, raw_dir, cutoff, gru, mlp, tcn)
    final_tcn, final_mlp, c, b = None, None, None, None
    if selected in ("gated_tcn_refit", "gated_both_refit"):
        predictor, final_tcn = fit_tcn(tcn, retail, raw_dir, cutoff)
        c = tcn_forecast(predictor, TCNPanel(retail, future, raw_dir, cutoff), future)
        torch.save({"model_state_dict":predictor.state_dict(), "model_args":state["model_args"],
                    "training_cutoff":str(cutoff.date()), "architecture":"WeeklyTCN"}, output/"tcn_refit.pt")
    if selected in ("gated_mlp_refit", "gated_both_refit"):
        predictor, final_mlp = fit_mlp(mlp, retail, raw_dir, cutoff)
        b = mlp_forecast(predictor, retail, future, raw_dir)
        torch.save({k:predictor[k] for k in ["model_state_dict","model_args","training_cutoff",
                  "scaler","feature_metadata"]}, output/"mlp_refit.pt")
    result = blend(stack, future.family.eq(SCHOOL).to_numpy(), refined_tcn=c, refined_mlp=b)
    submission = align_submission(future[["id"]].assign(sales=sales_from_logs(result)),
                                  pd.read_csv(raw_dir/"sample_submission.csv"))
    if len(submission)!=28512 or list(submission.columns)!=["id","sales"]:
        raise ValueError("Invalid submission structure")
    zero_keys = set(zip(future.store_nbr,future.family))-set(zip(train.store_nbr,train.family))
    mask = [k in zero_keys for k in zip(future.store_nbr,future.family)]
    check_by_id = pd.Series(submission.sales.to_numpy(), index=submission.id).reindex(future.id).to_numpy()
    if len(zero_keys)!=57 or sum(mask)!=912 or not np.equal(check_by_id[mask],0).all():
        raise ValueError("Invalid zero policy in final predictions")
    if any(digest(Path(p))!=before for p,before in hashes.items()):
        raise ValueError("A protected original file changed")
    path = output/name
    submission.to_csv(path, index=False)
    verified = pd.read_csv(path)
    np.testing.assert_array_equal(verified.id, submission.id)
    np.testing.assert_allclose(verified.sales, submission.sales, rtol=1e-12, atol=1e-12)
    report = {"selected":selected, "rmsle":float(np.sqrt(combined_mse(selected))),
              "two_model_rmsle":float(np.sqrt(combined_mse("two_models"))),
              "weights_retail":SECOND_WEIGHTS, "weights_school":FIRST_WEIGHTS,
              "validation":windows,"submission_sha256":digest(path),"rows":len(verified),
              "final_tcn_refit":final_tcn,"final_mlp_refit":final_mlp}
    (output/"metrics.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps({"submission":str(path),"selected":selected,"rmsle":report["rmsle"]}), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--reference-root", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--tcn-checkpoint", type=Path, default=Path("outputs/gru_mlp_tcn_raw/tcn.pt"))
    cli.add_argument("--name", default="submission_gru_mlp_tcn.csv")
    cli.add_argument("--threads", type=int, default=4)
    args = cli.parse_args()
    main(args.reference_root, args.output, args.name, args.threads, args.tcn_checkpoint)
