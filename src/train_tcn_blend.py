"""Train a weekly TCN and compare fixed GRU/MLP and GRU/MLP/TCN blends."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from src.dataset import SalesForecastDataset
from src.direct_features import DirectFeaturePanel
from src.ensemble import forecast_raw_logs, make_forecast_dataset, sales_from_logs
from src.metrics import rmsle
from src.mlp import DirectMLP, DirectMLPDataset, NumericStandardizer, embedding_ids, predict_mlp_batch
from src.predict import align_submission


WEEKS = 12
LOOKBACK = 7 * WEEKS
HORIZON = 16
BATCH = 512
SEED = 42
FIT_END = pd.Timestamp("2017-07-14")
TUNE_END = pd.Timestamp("2017-06-28")
FIRST_WEIGHTS = (0.80, 0.20, 0.00)
SECOND_WEIGHTS = (0.72, 0.18, 0.10)
HISTORY_COLUMNS = ["id", "date", "store_nbr", "family", "sales", "onpromotion"]


class CausalBlock(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.pad = 2 * dilation
        self.conv = nn.Conv1d(channels, channels, 3, dilation=dilation)
        self.norm = nn.LayerNorm(channels)
        self.dropout = nn.Dropout(.10)

    def forward(self, x):
        h = self.conv(F.pad(x, (self.pad, 0))).transpose(1, 2)
        h = self.dropout(F.gelu(self.norm(h))).transpose(1, 2)
        return x + h


class WeeklyTCN(nn.Module):
    """Encode 12 weeks on the weekly axis, with individual days as channels."""

    def __init__(self, n_stores, n_families, channels=24):
        super().__init__()
        self.store = nn.Embedding(n_stores, 8)
        self.family = nn.Embedding(n_families, 8)
        self.horizon = nn.Embedding(HORIZON, 4)
        self.encoder = nn.Sequential(
            nn.Conv1d(28, channels, 1),
            *(CausalBlock(channels, d) for d in (1, 2, 4)),
        )
        # 18 known future variables and 15 history summaries per day.
        self.head = nn.Sequential(
            nn.Linear(2 * channels + 16 + 4 + 18 + 15, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(.10),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, weekly, known, stats, anchor, store_id, family_id):
        enc = self.encoder(weekly)
        context = torch.cat([enc[:, :, -1], enc[:, :, -4:].mean(dim=-1),
                             self.store(store_id), self.family(family_id)], dim=1)
        days = self.horizon.weight[None, :, :].expand(len(weekly), -1, -1)
        decoder = torch.cat([context[:, None, :].expand(-1, HORIZON, -1),
                             days, known, stats], dim=-1)
        correction = .8 * torch.tanh(self.head(decoder).squeeze(-1) / .8)
        return anchor + correction


def observed_mean(values, mask):
    return (values * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1)


class TCNPanel:
    """Batch the existing sales panel without per-sample Python overhead."""

    def __init__(self, history, known_future, data, cutoff, stride=4):
        pieces = [history[HISTORY_COLUMNS]]
        if known_future is not None:
            keys = ["store_nbr", "family"]
            trained_keys = pd.MultiIndex.from_frame(history[keys].drop_duplicates())
            modeled = pd.MultiIndex.from_frame(known_future[keys]).isin(trained_keys)
            pieces.append(known_future.loc[modeled, ["id", "date", *keys, "onpromotion"]])
        frame = pd.concat(pieces, ignore_index=True)
        self.panel = SalesForecastDataset(
            frame, data / "holidays_events.csv", data / "stores.csv",
            cutoffs=[cutoff] if known_future is not None else None,
            lookback=LOOKBACK, horizon=HORIZON, stride=stride,
        )
        p = self.panel
        self.logs = p._log_sales.astype(np.float32)
        self.stores = np.array([p.store_to_id[k[0]] for k in p.series_keys])
        self.families = np.array([p.family_to_id[k[1]] for k in p.series_keys])
        self.fit_cutoff = cutoff
        if known_future is None:
            stop = p.dates.get_loc(cutoff)
            if (p.sample_cutoff_indices + HORIZON > stop).any():
                raise ValueError("Training target exceeds cutoff")

    def batch(self, indexes, with_labels=False):
        p = self.panel
        s = p.sample_series[indexes]
        origin = p.sample_cutoff_indices[indexes]
        past = origin[:, None] + np.arange(1 - LOOKBACK, 1)
        lead = np.arange(1, HORIZON + 1)
        future = origin[:, None] + lead
        y = self.logs[s[:, None], past]
        mask = p._sales_mask[s[:, None], past]
        recent = [observed_mean(y[:, -w:], mask[:, -w:]) for w in (7, 14, 28, 56, LOOKBACK)]
        level = recent[2][:, None].astype(np.float32)
        centered = (y-level)*mask
        past_promo = p._log_promotion[s[:, None], past]
        past_promo_mask = p._promotion_mask[s[:, None], past]
        weekly = np.concatenate(
            [v.reshape(len(s), WEEKS, 7) for v in (centered, mask, past_promo / 3, past_promo_mask)],
            axis=2,
        ).transpose(0, 2, 1)

        match = origin[:, None, None] - ((-lead) % 7)[None, :, None] - 7*np.arange(4)
        same_weekday = self.logs[s[:, None, None], match]
        same_mask = p._sales_mask[s[:, None, None], match]
        same = (same_weekday*same_mask).sum(axis=2) / np.maximum(same_mask.sum(axis=2), 1)
        same = np.where(same_mask.any(axis=2), same, level)
        anchor = (.60*same + .40*level).astype(np.float32)

        def daily(v):
            return np.broadcast_to(v[:, None], (len(s), HORIZON))

        spread = np.sqrt(observed_mean(centered**2, mask))
        stats = np.stack([
            *[daily(v) for v in recent],
            daily(spread), daily(mask.mean(axis=1)),
            daily(((y > 0) & mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1)),
            daily(observed_mean(past_promo, mask))/3,
            same, same-anchor,
            *[np.where(same_mask[:, :, i], same_weekday[:, :, i], same)-anchor for i in range(4)],
        ], axis=2)
        cal = p._calendar[future].copy()
        dow = np.eye(7, dtype=np.float32)[cal[:, :, 0].astype(int)]
        cal[:, :, 1] /= 31
        promos = (p._log_promotion[s[:, None], future] / 3)[:, :, None]
        holidays = p._holidays[p._series_store_positions[s, None], future]
        promo_known = p._promotion_mask[s[:, None], future][:, :, None]
        known = np.concatenate([promos, promo_known, cal[:, :, 1:], holidays, dow], axis=2)

        continuous = [weekly, known, stats, anchor]
        inputs = [torch.from_numpy(v.astype(np.float32, copy=False)) for v in continuous]
        inputs.extend([torch.from_numpy(self.stores[s]), torch.from_numpy(self.families[s])])
        if not with_labels:
            if p._sales_mask[s[:, None], future].any():
                raise ValueError("Forecast contains target labels")
            return inputs
        labels = self.logs[s[:, None], future]
        valid = p._sales_mask[s[:, None], future]
        return inputs, torch.from_numpy(labels), torch.from_numpy(valid)

    def model_args(self):
        return dict(n_stores=len(self.panel.store_to_id), n_families=len(self.panel.family_to_id))


def new_fit(history, data, cutoff, epochs, schedule_epochs, validation=None):
    started = time.perf_counter()
    torch.manual_seed(SEED)
    generator = np.random.default_rng(SEED)
    train = TCNPanel(history, None, data, cutoff)
    model = WeeklyTCN(**train.model_args())
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=schedule_epochs, eta_min=.00025)
    age = train.panel.dates.get_loc(cutoff) - train.panel.sample_cutoff_indices
    weights = (.5 + .5 * np.exp(-age/180)).astype(np.float32)
    future_panel = None
    if validation is not None:
        future_panel = TCNPanel(history, validation, data, cutoff)
        initial = tcn_forecast(model, future_panel, validation)
        print(f"Inner TCN seasonal anchor RMSLE={rmsle(validation.sales, sales_from_logs(initial)):.8f}", flush=True)
    records = []
    for epoch in range(1, epochs+1):
        total, targets = 0., 0
        model.train()
        order = generator.permutation(len(train.panel))
        for first in range(0, len(order), BATCH):
            indices = order[first:first+BATCH]
            inputs, labels, valid = train.batch(indices, with_labels=True)
            count = int(valid.sum())
            if count == 0:
                continue
            opt.zero_grad(set_to_none=True)
            errors = (model(*inputs) - labels).square()
            importance = torch.from_numpy(weights[indices, None]) * valid
            loss = (errors * importance).sum() / importance.sum()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite TCN loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            total += float(loss.detach()) * count
            targets += count
        record = {"epoch": epoch, "train_mse": total/targets,
                  "elapsed_seconds": round(time.perf_counter()-started, 2)}
        if validation is not None:
            logs = tcn_forecast(model, future_panel, validation)
            record["rmsle"] = rmsle(validation.sales, sales_from_logs(logs))
        records.append(record)
        print(json.dumps(record), flush=True)
        schedule.step()
    return model, records


@torch.no_grad()
def tcn_forecast(model, panel, future):
    model.eval()
    out = []
    for start in range(0, len(panel.panel), BATCH):
        indices = np.arange(start, min(start+BATCH, len(panel.panel)))
        out.append(model(*panel.batch(indices)).numpy())
    dates = panel.fit_cutoff + pd.to_timedelta(np.arange(1, HORIZON+1), unit="D")
    index = pd.MultiIndex.from_tuples(
        [(store, family, date) for store, family in panel.panel.series_keys for date in dates],
        names=["store_nbr", "family", "date"],
    )
    keys = pd.MultiIndex.from_frame(future[["store_nbr", "family", "date"]])
    logs = pd.Series(np.concatenate(out).ravel(), index=index).reindex(keys)
    model_series = pd.MultiIndex.from_frame(future[["store_nbr", "family"]]).isin(panel.panel.series_keys)
    if logs[model_series].isna().any():
        raise ValueError("Incomplete TCN forecast")
    logs = logs.fillna(0).to_numpy(dtype=np.float64)
    if not np.isfinite(logs).all():
        raise ValueError("Nonfinite TCN forecast")
    return logs


def slice_period(data, start, end):
    f = data.loc[data.date.between(start, end)].copy()
    if len(f) != 28512 or not f.id.is_unique or f.date.nunique() != HORIZON:
        raise ValueError("Evaluation needs a complete 16-day panel")
    return f.sort_values("id").reset_index(drop=True)


@torch.no_grad()
def mlp_forecast(saved, history, future, raw_dir):
    panel = DirectFeaturePanel(history, future, raw_dir/"holidays_events.csv", raw_dir/"stores.csv")
    expected = saved["feature_metadata"]
    if {str(k): v for k, v in panel.store_to_id.items()} != expected["store_to_id"]:
        raise ValueError("MLP store mapping differs")
    if panel.family_to_id != expected["family_to_id"]:
        raise ValueError("MLP family mapping differs")
    rows, x = panel.validation_rows(future)
    scaler = NumericStandardizer.from_state(saved["scaler"])
    dataset = DirectMLPDataset(scaler.transform(x), embedding_ids(x), np.zeros(len(x), dtype=np.float32))
    model = DirectMLP(**saved["model_args"])
    model.load_state_dict(saved["model_state_dict"])
    model.eval()
    log = predict_mlp_batch(model, dataset[np.arange(len(dataset))]).numpy()
    return future.id.map(pd.Series(log, index=rows.id)).fillna(0).to_numpy(dtype=np.float64)


def forecast(history, tcn_history, future, raw_dir, cutoff, gru, mlp, tcn):
    known = future[["id", "date", "store_nbr", "family", "onpromotion"]].copy()
    cold = set(zip(known.store_nbr, known.family)) - set(zip(history.store_nbr, history.family))
    if len(cold) != 57:
        raise ValueError(f"Expected 57 cold series, observed {len(cold)}")
    for model in (gru, mlp):
        if pd.Timestamp(model["training_cutoff"]) != FIT_END or FIT_END > cutoff:
            raise ValueError("Wrong frozen baseline checkpoint")
    gr = make_forecast_dataset(history, known, gru, cutoff, cold, raw_dir)
    a = forecast_raw_logs(gru, gr, known, cold).raw_log_prediction.to_numpy()
    b = mlp_forecast(mlp, history, known, raw_dir)
    tp = TCNPanel(tcn_history.loc[tcn_history.date.le(cutoff)], known, raw_dir, cutoff)
    c = tcn_forecast(tcn, tp, known)
    stack = np.stack([a, b, c])
    cold_mask = np.array([key in cold for key in zip(known.store_nbr, known.family)])
    if not np.isfinite(stack).all() or not (stack[:, cold_mask] == 0).all():
        raise ValueError("Invalid model forecasts or zero-series rule")
    return stack


def check_window(future, components):
    predictions = dict(
        gru=components[0], mlp=components[1], tcn=components[2],
        gru_mlp=np.asarray(FIRST_WEIGHTS)@components,
        gru_mlp_tcn=np.asarray(SECOND_WEIGHTS)@components,
    )
    scores = {name:rmsle(future.sales, sales_from_logs(values)) for name, values in predictions.items()}
    y = np.log1p(future.sales.to_numpy())
    e0 = (y-np.maximum(0, predictions["gru_mlp"]))**2
    e1 = (y-np.maximum(0, predictions["gru_mlp_tcn"]))**2
    gain = pd.Series(e0-e1).groupby(future.date.to_numpy()).mean()
    return {"start": str(future.date.min().date()), "end": str(future.date.max().date()),
            "rows": len(future), "rmsle": scores, "days_improved": int((gain>0).sum())}


def read_history_after_fit(train, observed, cutoff):
    more = observed.loc[observed.date.gt(FIT_END) & observed.date.le(cutoff)]
    keys = pd.MultiIndex.from_frame(train[["store_nbr", "family"]].drop_duplicates())
    more = more.loc[pd.MultiIndex.from_frame(more[["store_nbr", "family"]]).isin(keys)]
    return pd.concat([train, more], ignore_index=True)


def tcn_history_frame(train, observed):
    """Keep observed zeros after store opening for the same 1,725 series."""
    start = observed.loc[observed.sales.gt(0)].groupby("store_nbr").date.min()
    keys = train[["store_nbr", "family"]].drop_duplicates()
    recent = observed.loc[observed.date.ge(train.date.min())]
    recent = recent.loc[recent.date.ge(recent.store_nbr.map(start))]
    return recent.merge(keys, on=["store_nbr", "family"], validate="many_to_one")


def main(reference, output, epochs, threads, evaluate_only=False):
    torch.set_num_threads(threads)
    raw_dir = reference/"data/raw"
    train = pd.read_csv(reference/"data/train_split.csv", usecols=HISTORY_COLUMNS, parse_dates=["date"])
    if train.date.max() != FIT_END:
        raise ValueError("Unexpected training cutoff")
    observed = pd.read_csv(raw_dir/"train.csv", usecols=HISTORY_COLUMNS, parse_dates=["date"])
    tcn_history = tcn_history_frame(train, observed)
    tuning = slice_period(observed, "2017-06-29", "2017-07-14")
    val = slice_period(observed, "2017-07-15", "2017-07-30")
    holdout = slice_period(observed, "2017-07-31", "2017-08-15")
    source = reference/"models/mlp_val"
    protocol = json.loads((source/"protocol.json").read_text())
    gru = torch.load(reference/protocol["gru_reference"]["directory"]/"best_gru.pt", map_location="cpu", weights_only=False)
    mlp = torch.load(source/"best_mlp.pt", map_location="cpu", weights_only=False)
    # Compare to the exact archived baseline at its original forecast origin.
    reference_predictions = pd.read_csv(source/"validation_predictions.csv").set_index("id").loc[val.id]
    np.testing.assert_allclose(reference_predictions.sales, val.sales, rtol=0, atol=1e-9)
    checkpoint = output/"tcn.pt"
    if evaluate_only:
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if (pd.Timestamp(state["training_cutoff"]) != FIT_END or state["weeks"] != WEEKS
                or state["horizon"] != HORIZON):
            raise ValueError("Incompatible TCN checkpoint")
        tcn = WeeklyTCN(**state["model_args"])
        tcn.load_state_dict(state["model_state_dict"])
        inner, final = state.get("inner_validation"), state.get("tcn_refit")
        best_epoch = state.get("trained_epochs")
    else:
        output.mkdir(parents=True, exist_ok=False)
        print("TCN epoch selection, fit through 2017-06-28", flush=True)
        _, inner = new_fit(tcn_history[tcn_history.date.le(TUNE_END)], raw_dir, TUNE_END,
                           epochs, epochs, validation=tuning)
        best_epoch = min(inner, key=lambda x: x["rmsle"])["epoch"]
        print(f"Refit TCN through 2017-07-14 for {best_epoch} epochs", flush=True)
        tcn, final = new_fit(tcn_history[tcn_history.date.le(FIT_END)], raw_dir, FIT_END, best_epoch, epochs)
        checkpoint_meta = {"n_stores": tcn.store.num_embeddings, "n_families": tcn.family.num_embeddings}
        torch.save({"model_args": checkpoint_meta, "model_state_dict": tcn.state_dict(),
                    "training_cutoff": str(FIT_END.date()), "weeks": WEEKS, "horizon": HORIZON,
                    "inner_validation": inner, "tcn_refit": final, "trained_epochs": best_epoch},
                   checkpoint)
    components_val = forecast(train, tcn_history, val, raw_dir, FIT_END, gru, mlp, tcn)
    np.testing.assert_allclose(components_val[:2], reference_predictions[
        ["gru_raw_log_prediction", "mlp_raw_log_prediction"]].to_numpy().T, atol=3e-5, rtol=0)
    holdout_cutoff = pd.Timestamp("2017-07-30")
    second_history = read_history_after_fit(train, observed, holdout_cutoff)
    components_holdout = forecast(second_history, tcn_history, holdout, raw_dir, holdout_cutoff, gru, mlp, tcn)
    evaluations = [check_window(val, components_val), check_window(holdout, components_holdout)]
    for result in evaluations:
        print(json.dumps(result), flush=True)
    passes = all(row["rmsle"]["gru_mlp_tcn"] < row["rmsle"]["gru_mlp"] for row in evaluations)
    result = {"weights_gru_mlp": FIRST_WEIGHTS, "weights_gru_mlp_tcn": SECOND_WEIGHTS,
              "training_cutoff": str(FIT_END.date()), "inner_validation": inner, "tcn_refit": final,
              "trained_epochs": best_epoch, "validation": evaluations, "beats_on_both_windows": passes,
              "tcn_training_history": "observed raw rows after store opening for the original 1,725 model series"}
    if passes:
        cutoff = pd.Timestamp("2017-08-15")
        known = slice_period(pd.read_csv(raw_dir/"test.csv", parse_dates=["date"]), "2017-08-16", "2017-08-31")
        history = read_history_after_fit(train, observed, cutoff)
        logs = np.asarray(SECOND_WEIGHTS)@forecast(history, tcn_history, known, raw_dir, cutoff, gru, mlp, tcn)
        raw = known[["id"]].assign(sales=sales_from_logs(logs))
        sub = align_submission(raw, pd.read_csv(raw_dir/"sample_submission.csv"))
        if len(sub) != 28512 or list(sub.columns) != ["id", "sales"]:
            raise ValueError("Invalid submission")
        path = output/"submission_gru_mlp_tcn.csv"
        sub.to_csv(path, index=False)
        saved = pd.read_csv(path)
        np.testing.assert_array_equal(saved.id, sub.id)
        np.testing.assert_allclose(saved.sales, sub.sales, rtol=1e-12, atol=1e-12)
        result["submission"] = path.name
    (output/"metrics.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--evaluate-only", action="store_true", help="Score an existing completed TCN checkpoint")
    args = parser.parse_args()
    main(args.reference_root, args.output, args.epochs, args.threads, args.evaluate_only)
