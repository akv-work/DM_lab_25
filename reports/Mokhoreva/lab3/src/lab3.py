import copy
import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score,
                             recall_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings("ignore")

HIDDEN = [64, 32, 16]        
PRETRAIN_EPOCHS = 50         
HEAD_EPOCHS = 30             
FINETUNE_EPOCHS = 100       
BATCH_SIZE = 32
LR_PRETRAIN = 1e-3
LR_TRAIN = 1e-3
N_RUNS = 5                   
TEST_SIZE = 0.2
WINE_TASK = "multiclass"         
WINE_THRESHOLD = 6           
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_raisin():
    for fn in ("Raisin_Dataset.xlsx", "Raisin_Dataset.csv"):
        if os.path.exists(fn):
            df = pd.read_excel(fn) if fn.endswith("xlsx") else pd.read_csv(fn)
            return df.drop(columns=["Class"]), df["Class"]
    from ucimlrepo import fetch_ucirepo
    ds = fetch_ucirepo(id=850)
    return ds.data.features, ds.data.targets.iloc[:, 0]


def load_wine_white():
    if os.path.exists("winequality-white.csv"):
        df = pd.read_csv("winequality-white.csv", sep=";")
        return df.drop(columns=["quality"]), df["quality"]
    from ucimlrepo import fetch_ucirepo
    ds = fetch_ucirepo(id=186)
    X, y = ds.data.features, ds.data.targets.iloc[:, 0]
    if "color" in ds.data.original.columns:
        mask = (ds.data.original["color"] == "white").values
        X, y = X[mask], y[mask]
    return X, y


class MLP(nn.Module):
    def __init__(self, in_dim, hidden, out_dim):
        super().__init__()
        dims = [in_dim] + hidden
        self.hidden_layers = nn.ModuleList(
            [nn.Linear(dims[i], dims[i + 1]) for i in range(len(hidden))])
        self.out = nn.Linear(dims[-1], out_dim)
        self.act = nn.ReLU()

    def forward(self, x):
        for layer in self.hidden_layers:
            x = self.act(layer(x))
        return self.out(x)


def batches(X, y=None, batch_size=BATCH_SIZE, shuffle=True):
    idx = torch.randperm(len(X)) if shuffle else torch.arange(len(X))
    for i in range(0, len(X), batch_size):
        b = idx[i:i + batch_size].to(X.device)
        yield (X[b], y[b]) if y is not None else X[b]


def pretrain_with_autoencoders(model, X_train):
    act = nn.ReLU()
    inp = X_train.clone()
    for k, layer in enumerate(model.hidden_layers):
        in_dim, out_dim = layer.in_features, layer.out_features
        encoder = copy.deepcopy(layer)
        decoder = nn.Linear(out_dim, in_dim).to(DEVICE)
        opt = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()),
                               lr=LR_PRETRAIN)
        mse = nn.MSELoss()
        total = 0.0
        for ep in range(PRETRAIN_EPOCHS):
            total = 0.0
            for xb in batches(inp):
                opt.zero_grad()
                rec = decoder(act(encoder(xb)))
                loss = mse(rec, xb)
                loss.backward()
                opt.step()
                total += loss.item() * len(xb)
        print(f"    AE слой {k + 1} ({in_dim}->{out_dim}): "
              f"reconstruction MSE = {total / len(inp):.5f}")
        layer.load_state_dict(encoder.state_dict())      
        with torch.no_grad():
            inp = act(encoder(inp))                       
    return model


def set_frozen(model, frozen):
    for p in model.hidden_layers.parameters():
        p.requires_grad = not frozen
    for p in model.out.parameters():
        p.requires_grad = True


def train(model, X_tr, y_tr, X_te, y_te, task, epochs, freeze_hidden=False):
    set_frozen(model, freeze_hidden)
    params = model.out.parameters() if freeze_hidden else model.parameters()
    opt = torch.optim.Adam(params, lr=LR_TRAIN)
    cls = task == "classification"
    loss_fn = nn.CrossEntropyLoss() if cls else nn.MSELoss()
    history = {"loss": [], "test_metric": []}

    for ep in range(epochs):
        model.train()
        total = 0.0
        for xb, yb in batches(X_tr, y_tr):
            opt.zero_grad()
            out = model(xb)
            loss = loss_fn(out, yb) if cls else loss_fn(out.squeeze(1), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        history["loss"].append(total / len(X_tr))

        model.eval()
        with torch.no_grad():
            out = model(X_te)
            if cls:
                history["test_metric"].append((out.argmax(1) == y_te).float().mean().item())
            else:
                history["test_metric"].append(loss_fn(out.squeeze(1), y_te).item())
    set_frozen(model, False)
    return history


def evaluate(model, X_te, y_te, task, y_scaler=None):
    model.eval()
    with torch.no_grad():
        out = model(X_te).cpu()
    if task == "classification":
        pred = out.argmax(1).numpy()
        true = y_te.cpu().numpy()
        binary = len(np.unique(true)) == 2
        avg = "binary" if binary else "macro"
        return {
            "accuracy": accuracy_score(true, pred),
            "precision": precision_score(true, pred, average=avg, zero_division=0),
            "recall": recall_score(true, pred, average=avg, zero_division=0),
            "f1": f1_score(true, pred, average=avg, zero_division=0),
            "confusion_matrix": confusion_matrix(true, pred).tolist(),
        }
    pred = y_scaler.inverse_transform(out.numpy()).ravel()
    true = y_scaler.inverse_transform(y_te.cpu().numpy().reshape(-1, 1)).ravel()
    return {
        "MAPE_%": float(np.mean(np.abs((true - pred) / true)) * 100),
        "MAE": mean_absolute_error(true, pred),
        "RMSE": float(np.sqrt(mean_squared_error(true, pred))),
        "R2": r2_score(true, pred),
    }


def plot_curves(name, task, h_base, h_pre, prefix):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(h_base["loss"], label="Без предобучения")
    axes[0].plot(h_pre["loss"], label="С предобучением")
    axes[0].set_xlabel("Эпоха")
    axes[0].set_ylabel("Cross-entropy (train)" if task == "classification" else "MSE (train)")
    axes[0].set_title(f"{name}: функция потерь")
    axes[0].legend()
    axes[1].plot(h_base["test_metric"], label="Без предобучения")
    axes[1].plot(h_pre["test_metric"], label="С предобучением")
    axes[1].set_xlabel("Эпоха")
    axes[1].set_ylabel("Accuracy (test)" if task == "classification" else "MSE (test, норм.)")
    axes[1].set_title(f"{name}: качество на тесте")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(f"{prefix}_curves.png", dpi=150)
    plt.close(fig)


def plot_confusions(name, cm_base, cm_pre, class_names, prefix):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, cm, title in ((axes[0], cm_base, "Без предобучения"),
                          (axes[1], cm_pre, "С предобучением")):
        ConfusionMatrixDisplay(np.array(cm), display_labels=class_names).plot(
            ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(f"{name}: {title}")
    plt.tight_layout()
    plt.savefig(f"{prefix}_confusion.png", dpi=150)
    plt.close(fig)


def run_experiment(name, X, y, task, class_names=None, prefix="lab3"):
    print(f"\n{'=' * 70}\nДатасет: {name} | задача: {task} | объектов: {len(X)}, признаков: {X.shape[1]}")
    X = X.values.astype(np.float32)
    n_classes = 1
    y_scaler = None
    if task == "classification":
        y = np.asarray(y)
        n_classes = len(np.unique(y))
        strat = y if np.bincount(y).min() >= 2 else None
    else:
        y = np.asarray(y).astype(np.float32)
        strat = None

    results = {"without_pretraining": [], "with_pretraining": []}
    first_hist = None
    for run in range(N_RUNS):
        seed = 42 + run
        print(f"\n  --- запуск {run + 1}/{N_RUNS} (seed={seed}) ---")
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=seed, stratify=strat)
        sc = StandardScaler().fit(X_tr)
        X_tr, X_te = sc.transform(X_tr), sc.transform(X_te)
        if task == "regression":
            y_scaler = StandardScaler().fit(y_tr.reshape(-1, 1))
            y_tr = y_scaler.transform(y_tr.reshape(-1, 1)).ravel()
            y_te = y_scaler.transform(y_te.reshape(-1, 1)).ravel()

        X_tr_t = torch.tensor(X_tr, dtype=torch.float32, device=DEVICE)
        X_te_t = torch.tensor(X_te, dtype=torch.float32, device=DEVICE)
        ytype = torch.long if task == "classification" else torch.float32
        y_tr_t = torch.tensor(y_tr, dtype=ytype, device=DEVICE)
        y_te_t = torch.tensor(y_te, dtype=ytype, device=DEVICE)

        torch.manual_seed(seed)
        m1 = MLP(X_tr.shape[1], HIDDEN, n_classes).to(DEVICE)
        h1 = train(m1, X_tr_t, y_tr_t, X_te_t, y_te_t, task, FINETUNE_EPOCHS)
        r1 = evaluate(m1, X_te_t, y_te_t, task, y_scaler)

        torch.manual_seed(seed)
        m2 = MLP(X_tr.shape[1], HIDDEN, n_classes).to(DEVICE)
        m2 = pretrain_with_autoencoders(m2, X_tr_t)
        train(m2, X_tr_t, y_tr_t, X_te_t, y_te_t, task, HEAD_EPOCHS, freeze_hidden=True)
        h2 = train(m2, X_tr_t, y_tr_t, X_te_t, y_te_t, task, FINETUNE_EPOCHS)
        r2 = evaluate(m2, X_te_t, y_te_t, task, y_scaler)

        results["without_pretraining"].append(r1)
        results["with_pretraining"].append(r2)
        if run == 0:
            first_hist = (h1, h2)
        print("  без предобучения:", {k: round(v, 4) for k, v in r1.items() if k != "confusion_matrix"})
        print("  с предобучением :", {k: round(v, 4) for k, v in r2.items() if k != "confusion_matrix"})

    plot_curves(name, task, first_hist[0], first_hist[1], prefix)
    if task == "classification":
        names = class_names or [str(i) for i in range(n_classes)]
        plot_confusions(name, results["without_pretraining"][0]["confusion_matrix"],
                        results["with_pretraining"][0]["confusion_matrix"], names, prefix)
    print(f"\n  Графики сохранены: {prefix}_curves.png"
          + (f", {prefix}_confusion.png" if task == "classification" else ""))

    summary = {}
    for mode, runs in results.items():
        keys = [k for k in runs[0] if k != "confusion_matrix"]
        summary[mode] = {k: (float(np.mean([r[k] for r in runs])),
                             float(np.std([r[k] for r in runs]))) for k in keys}
        if task == "classification":
            summary[mode]["confusion_matrix_first_run"] = runs[0]["confusion_matrix"]

    print(f"\n>>> ИТОГ [{name}] (среднее ± std по {N_RUNS} запускам):")
    for mode, s in summary.items():
        print(f"  {mode}:")
        for k, v in s.items():
            if k == "confusion_matrix_first_run":
                print(f"    confusion matrix (запуск 1):\n{np.array(v)}")
            else:
                print(f"    {k}: {v[0]:.4f} ± {v[1]:.4f}")
    return summary


def main():
    print("Устройство:", DEVICE)
    all_results = {}

    Xr, yr = load_raisin()
    le = LabelEncoder().fit(yr)
    all_results["Raisin"] = run_experiment(
        "Raisin", Xr, le.transform(yr), "classification",
        class_names=list(le.classes_), prefix="lab3_raisin")

    Xw, yw = load_wine_white()
    if WINE_TASK == "binary":
        yw_bin = (np.asarray(yw) >= WINE_THRESHOLD).astype(int)   
        print(f"\nWine: бинаризация quality >= {WINE_THRESHOLD}: "
              f"класс 0 = {(yw_bin == 0).sum()}, класс 1 = {(yw_bin == 1).sum()}")
        all_results["WineQuality_white"] = run_experiment(
            "Wine Quality (white)", Xw, yw_bin, "classification",
            class_names=[f"<{WINE_THRESHOLD}", f">={WINE_THRESHOLD}"], prefix="lab3_wine")
    elif WINE_TASK == "multiclass":
        lew = LabelEncoder().fit(yw)
        all_results["WineQuality_white"] = run_experiment(
            "Wine Quality (white)", Xw, lew.transform(yw), "classification",
            class_names=[str(c) for c in lew.classes_], prefix="lab3_wine")
    else:
        all_results["WineQuality_white"] = run_experiment(
            "Wine Quality (white)", Xw, yw, "regression", prefix="lab3_wine")

    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print("\nРезультаты сохранены в results.json")


if __name__ == "__main__":
    main()