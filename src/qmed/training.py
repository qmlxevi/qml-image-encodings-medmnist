from __future__ import annotations
from pathlib import Path
import copy
import json
import time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from .metrics import compute_metrics

@torch.no_grad()
def predict_proba(model, x: np.ndarray, batch_size: int = 64):
    model.eval()
    ds = TensorDataset(torch.as_tensor(x, dtype=torch.float64))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    probs = []
    for (xb,) in loader:
        logits = model(xb)
        probs.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(probs, axis=0)

def train_quantum_model(
    model,
    x_train, y_train,
    x_val, y_val,
    train_cfg: dict,
    run_dir: str | Path,
    seed: int,
):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    ds = TensorDataset(
        torch.as_tensor(x_train, dtype=torch.float64),
        torch.as_tensor(y_train, dtype=torch.long),
    )
    g = torch.Generator()
    g.manual_seed(int(seed))
    loader = DataLoader(
        ds,
        batch_size=int(train_cfg["batch_size"]),
        shuffle=True,
        generator=g,
        num_workers=int(train_cfg.get("num_workers", 0)),
        drop_last=False,
    )

    opt = torch.optim.Adam(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
    )
    loss_fn = torch.nn.CrossEntropyLoss()

    best_score = -np.inf
    best_state = None
    best_epoch = None
    patience_left = int(train_cfg["patience"])
    min_delta = float(train_cfg.get("min_delta", 0.0))
    min_epochs = int(train_cfg.get("min_epochs", 1))
    monitor = train_cfg.get("monitor", "macro_auc")
    history = []
    start = time.perf_counter()

    print(
        f"\nStarting training | "
        f"TRAIN={len(x_train)} | VAL={len(x_val)} | "
        f"max_epochs={train_cfg['max_epochs']} | "
        f"batch_size={train_cfg['batch_size']}",
        flush=True,
    )

    for epoch in range(1, int(train_cfg["max_epochs"]) + 1):
        epoch_start = time.perf_counter()
        model.train()
        losses = []
        for xb, yb in loader:
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))

        val_probs = predict_proba(
            model, x_val, batch_size=int(train_cfg["batch_size"])
        )
        vm = compute_metrics(y_val, val_probs)
        score = vm[monitor]
        history.append({
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            **{f"val_{k}": v for k, v in vm.items()},
        })

        improved = score > best_score + min_delta

        if improved:
            best_score = float(score)
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            patience_left = int(train_cfg["patience"])
        else:
            if epoch >= min_epochs:
                patience_left -= 1
            else:
                patience_left = int(train_cfg["patience"])

        epoch_seconds = time.perf_counter() - epoch_start
        total_seconds = time.perf_counter() - start

        print(
            f"Epoch {epoch:03d}/{int(train_cfg['max_epochs']):03d} | "
            f"loss={np.mean(losses):.4f} | "
            f"val_auc={vm['macro_auc']:.4f} | "
            f"val_acc={vm['accuracy']:.4f} | "
            f"val_f1={vm['macro_f1']:.4f} | "
            f"best_auc={best_score:.4f} | "
            f"patience={patience_left:02d} | "
            f"epoch={epoch_seconds:.1f}s | "
            f"total={total_seconds:.1f}s"
            + (" | *BEST*" if improved else ""),
            flush=True,
        )

        if epoch >= min_epochs and patience_left <= 0:
            print(
                f"Early stopping at epoch {epoch}. "
                f"Best epoch={best_epoch}, "
                f"best val AUC={best_score:.6f}",
                flush=True,
            )
            break

    elapsed = time.perf_counter() - start
    if best_state is None:
        raise RuntimeError("No checkpoint was selected.")
    model.load_state_dict(best_state)

    ckpt = run_dir / "best_model.pt"
    torch.save({
        "state_dict": best_state,
        "best_epoch": int(best_epoch),
        "best_val_monitor": float(best_score),
    }, ckpt)

    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
    val_probs = predict_proba(model, x_val, batch_size=int(train_cfg["batch_size"]))
    val_metrics = compute_metrics(y_val, val_probs)
    np.savez_compressed(
        run_dir / "val_predictions.npz",
        y_true=np.asarray(y_val, dtype=int),
        probs=val_probs,
    )
    summary = {
        "best_epoch": int(best_epoch),
        "best_val_monitor": float(best_score),
        "elapsed_train_seconds": float(elapsed),
        "val_metrics": val_metrics,
    }
    with (run_dir / "dev_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    return summary
