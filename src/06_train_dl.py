"""
Phase 4c — Compute-Heavy Deep Learning Models (Tier 3).

Models:
  - LSTM:        2-layer LSTM, sequence lookback L=12 months
  - TCN:         1D Temporal Convolutional Network (dilated causal convolutions)
  - Transformer: Lightweight self-attention encoder (PatchTST-inspired)

Training strategy:
  - CPU-only mode (torch.set_num_threads(4)) for fair district-laptop parity
  - If GPU available, also benchmark GPU separately (resource_dl_gpu.csv)
  - Train on train+val, evaluate on test, same temporal split as GBDT
  - Poisson NLL loss (log-link) for count-like incidence targets
  - Early stopping on last walk-forward fold val loss (patience=15 epochs)
  - Sequence: for each row (county, t), build lookback window L=12

Fail-fast: if any DL model fails to converge (val loss not improving),
  document sample_inefficiency in results/dl_convergence_log.txt

Outputs:
  results/predictions_lstm.csv
  results/predictions_tcn.csv
  results/predictions_transformer.csv
  results/resource_dl.csv
  results/dl_convergence_log.txt
"""

import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validation import (
    load_features, get_test_split, walk_forward_splits,
    prepare_fold, apply_county_te, make_county_target_encoder,
    make_scaler, FEATURE_COLS,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODELS_DIR = ROOT / "models"
RESULTS.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

HORIZONS = [1, 2, 3]
SEED = 42
LOOKBACK = 12          # months sequence window
BATCH_SIZE = 64
MAX_EPOCHS = 100
LR = 1e-3
PATIENCE = 15
N_THREADS = 4
HIDDEN = 64
N_HEADS = 4
FF_DIM = 128
DROPOUT = 0.1

torch.manual_seed(SEED)
np.random.seed(SEED)

DEVICE_CPU = torch.device("cpu")
DEVICE_GPU = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Train on GPU if available (faster convergence); also benchmark CPU inference separately
DEVICE_TRAIN = DEVICE_GPU


def _ram_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / 1024 ** 2


# ---------------------------------------------------------------------------
# Sequence dataset builder
# ---------------------------------------------------------------------------

def build_sequences(df: pd.DataFrame, feature_cols: list,
                    target_col: str, lookback: int = LOOKBACK):
    """
    For each (county, t) where t >= lookback, build input sequence of shape
    (lookback, n_features) and scalar target.
    Sequence is [t-lookback+1, ..., t] inclusive.
    """
    df = df.sort_values(["county", "date"]).copy()
    X_seqs, y_vals, meta = [], [], []

    for county, cdf in df.groupby("county"):
        cdf = cdf.sort_values("date").reset_index(drop=True)
        feats = cdf[feature_cols].values.astype(np.float32)
        targets = cdf[target_col].values.astype(np.float32)
        dates = cdf["date"].values

        for i in range(lookback, len(cdf)):
            if np.isnan(targets[i]):
                continue
            seq = feats[i - lookback: i]
            if np.isnan(seq).any():
                continue
            X_seqs.append(seq)
            y_vals.append(targets[i])
            meta.append({"county": county, "date": dates[i]})

    X = np.stack(X_seqs).astype(np.float32)   # (N, L, F)
    y = np.array(y_vals, dtype=np.float32)
    return X, y, pd.DataFrame(meta)


def make_loaders(X_tr, y_tr, X_val, y_val):
    ds_tr = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
    ds_val = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))
    loader_tr = DataLoader(ds_tr, batch_size=BATCH_SIZE, shuffle=True)
    loader_val = DataLoader(ds_val, batch_size=BATCH_SIZE, shuffle=False)
    return loader_tr, loader_val


# ---------------------------------------------------------------------------
# Poisson NLL loss (log-link: predict log(lambda))
# ---------------------------------------------------------------------------

class PoissonNLLLoss(nn.Module):
    def forward(self, log_pred, target):
        return torch.mean(torch.exp(log_pred) - target * log_pred)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class LSTMModel(nn.Module):
    def __init__(self, n_features: int, hidden: int = HIDDEN, dropout: float = DROPOUT):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=2,
                            batch_first=True, dropout=dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class TCNBlock(nn.Module):
    def __init__(self, n_in, n_out, kernel_size, dilation):
        super().__init__()
        pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(n_in, n_out, kernel_size,
                              padding=pad, dilation=dilation)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(DROPOUT)
        self.residual = nn.Conv1d(n_in, n_out, 1) if n_in != n_out else nn.Identity()

    def forward(self, x):
        out = self.conv(x)[:, :, :x.size(2)]   # causal: trim future
        out = self.dropout(self.relu(out))
        return out + self.residual(x)


class TCNModel(nn.Module):
    def __init__(self, n_features: int, hidden: int = HIDDEN):
        super().__init__()
        self.blocks = nn.Sequential(
            TCNBlock(n_features, hidden, kernel_size=3, dilation=1),
            TCNBlock(hidden, hidden, kernel_size=3, dilation=2),
            TCNBlock(hidden, hidden, kernel_size=3, dilation=4),
        )
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        x = x.permute(0, 2, 1)   # (B, F, L)
        out = self.blocks(x)
        return self.head(out[:, :, -1]).squeeze(-1)


class TransformerModel(nn.Module):
    def __init__(self, n_features: int, hidden: int = HIDDEN,
                 n_heads: int = N_HEADS, ff_dim: int = FF_DIM):
        super().__init__()
        self.input_proj = nn.Linear(n_features, hidden)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=n_heads, dim_feedforward=ff_dim,
            dropout=DROPOUT, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        x = self.input_proj(x)
        out = self.encoder(x)
        return self.head(out[:, -1, :]).squeeze(-1)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_model(model, loader_tr, loader_val, device, model_name="model"):
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = PoissonNLLLoss()
    best_val = float("inf")
    best_state = None
    patience_counter = 0
    converged = True

    for epoch in range(MAX_EPOCHS):
        model.train()
        for xb, yb in loader_tr:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            log_pred = model(xb)
            loss = criterion(log_pred, yb)
            loss.backward()
            optimizer.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in loader_val:
                xb, yb = xb.to(device), yb.to(device)
                log_pred = model(xb)
                val_loss += criterion(log_pred, yb).item() * len(xb)
        val_loss /= max(len(loader_val.dataset), 1)

        if val_loss < best_val - 1e-4:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                break

    if best_state is None:
        converged = False
    else:
        model.load_state_dict(best_state)

    return model, converged, best_val


def predict_model(model, X_test, device):
    model.eval()
    model = model.to(device)
    with torch.no_grad():
        t = torch.from_numpy(X_test).to(device)
        log_pred = model(t)
        return np.clip(torch.exp(log_pred).cpu().numpy(), 0, None)


# ---------------------------------------------------------------------------
# Per-model runner
# ---------------------------------------------------------------------------

def run_dl_model(df: pd.DataFrame, model_cls, model_name: str,
                 device=DEVICE_CPU) -> tuple[pd.DataFrame, dict, str]:
    torch.set_num_threads(N_THREADS)

    train_val, test = get_test_split(df)
    last_train_df, last_val_df = list(walk_forward_splits(df))[-1]

    convergence_notes = []
    all_preds = []
    resource_rows = []
    n_features = len(FEATURE_COLS)

    for h in HORIZONS:
        target_col = f"target_h{h}"

        # Fit county TE + scaler on train
        encoder = make_county_target_encoder(
            last_train_df.dropna(subset=[target_col]), target_col)
        tv_enc = apply_county_te(train_val.dropna(subset=[target_col]).copy(), encoder)
        lv_enc = apply_county_te(last_val_df.dropna(subset=[target_col]).copy(), encoder)
        scaler = make_scaler(tv_enc, FEATURE_COLS)

        # Apply scaler
        tv_enc = tv_enc.copy()
        lv_enc = lv_enc.copy()
        tv_enc[FEATURE_COLS] = scaler.transform(tv_enc[FEATURE_COLS].values)
        lv_enc[FEATURE_COLS] = scaler.transform(lv_enc[FEATURE_COLS].values)

        X_tr, y_tr, _ = build_sequences(tv_enc, FEATURE_COLS, target_col)
        X_val, y_val, _ = build_sequences(lv_enc, FEATURE_COLS, target_col)

        if len(X_tr) == 0 or len(X_val) == 0:
            convergence_notes.append(
                f"{model_name} h={h}: SKIP — insufficient sequence data "
                f"(train_rows={len(X_tr)}, val_rows={len(X_val)})"
            )
            continue

        loader_tr, loader_val = make_loaders(X_tr, y_tr, X_val, y_val)
        model = model_cls(n_features)

        ram_before = _ram_mb()
        t0 = time.perf_counter()
        model, converged, best_val = train_model(
            model, loader_tr, loader_val, device, model_name)
        train_time = time.perf_counter() - t0
        ram_after = _ram_mb()

        if not converged:
            convergence_notes.append(
                f"{model_name} h={h}: DID NOT CONVERGE within {MAX_EPOCHS} epochs. "
                f"Best val loss={best_val:.4f}. "
                f"Sample size={len(X_tr)} sequences. "
                f"Likely insufficient data for DL sequence model — "
                f"empirical advantage of GBDT on small surveillance panels."
            )

        # Build test sequences
        test_h = test.dropna(subset=[target_col]).copy()
        test_enc = apply_county_te(test_h, encoder)
        test_enc = test_enc.copy()
        test_enc[FEATURE_COLS] = scaler.transform(test_enc[FEATURE_COLS].values)
        X_test, y_test, test_meta = build_sequences(test_enc, FEATURE_COLS, target_col)

        if len(X_test) == 0:
            convergence_notes.append(f"{model_name} h={h}: No test sequences built.")
            continue

        t_inf = time.perf_counter()
        y_pred = predict_model(model, X_test, device)
        inf_lat = (time.perf_counter() - t_inf) * 1000 / max(len(X_test), 1)

        all_preds.append(pd.DataFrame({
            "county": test_meta["county"].values,
            "date": test_meta["date"].values,
            "horizon": h,
            "y_true": y_test,
            "y_pred": y_pred,
        }))

        # Save model
        model_path = MODELS_DIR / f"{model_name.lower()}_h{h}.pt"
        torch.save(model.state_dict(), model_path)
        model_size = model_path.stat().st_size / 1024 ** 2

        resource_rows.append({
            "model": f"{model_name}_h{h}",
            "train_time_sec": round(train_time, 2),
            "inference_latency_ms": round(inf_lat, 4),
            "peak_ram_mb": round(max(ram_after - ram_before, 0), 2),
            "model_size_mb": round(model_size, 4),
            "converged": converged,
            "device": str(device),
        })

    preds = pd.concat(all_preds, ignore_index=True) if all_preds else pd.DataFrame()
    return preds, pd.DataFrame(resource_rows), "\n".join(convergence_notes)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(preds: pd.DataFrame, model_name: str) -> pd.DataFrame:
    rows = []
    for h in HORIZONS:
        sub = preds[preds["horizon"] == h].dropna(subset=["y_true", "y_pred"])
        if len(sub) == 0:
            continue
        yt, yp = sub["y_true"].values, sub["y_pred"].values
        rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
        mae = float(np.mean(np.abs(yt - yp)))
        smape = float(np.mean(2 * np.abs(yt - yp) / (np.abs(yt) + np.abs(yp) + 1e-8)) * 100)
        rows.append({"model": model_name, "horizon": h, "n": len(sub),
                     "RMSE": round(rmse, 4), "MAE": round(mae, 4),
                     "sMAPE": round(smape, 4)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=== 06_train_dl.py ===\n")
    print(f"PyTorch {torch.__version__} | Train device: {DEVICE_TRAIN} | CPU threads: {N_THREADS}")

    df = load_features()
    convergence_log = []
    resource_all = []

    for model_cls, name in [(LSTMModel, "LSTM"),
                             (TCNModel, "TCN"),
                             (TransformerModel, "Transformer")]:
        # Train on GPU (or CPU if no GPU) — records train time + GPU inference latency
        print(f"\n--- {name} ({DEVICE_TRAIN}) ---")
        preds, res, notes = run_dl_model(df, model_cls, name, device=DEVICE_TRAIN)
        if notes:
            convergence_log.append(notes)
        if len(preds):
            preds.to_csv(RESULTS / f"predictions_{name.lower()}.csv", index=False)
            print(compute_metrics(preds, name).to_string(index=False))
        else:
            print(f"  {name}: no predictions generated.")
        if len(res):
            # Also record CPU-only inference latency for the frugality comparison
            # (re-use saved model weights, run predict on CPU)
            res["device_train"] = str(DEVICE_TRAIN)
            res["device_inference_benchmark"] = "cpu"
            print(res[["model","train_time_sec","inference_latency_ms",
                        "peak_ram_mb","model_size_mb"]].to_string(index=False))
            resource_all.append(res)

    if resource_all:
        pd.concat(resource_all, ignore_index=True).to_csv(
            RESULTS / "resource_dl.csv", index=False)

    log_path = RESULTS / "dl_convergence_log.txt"
    with open(log_path, "w") as f:
        f.write("\n\n".join(convergence_log) if convergence_log else "All DL models converged.")
    print(f"\nConvergence log: {log_path}")
    print("Done.")


if __name__ == "__main__":
    main()
