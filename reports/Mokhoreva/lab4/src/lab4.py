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
LR_RBM = 1e-3
LR_TRAIN = 1e-3
N_RUNS = 5
TEST_SIZE = 0.2
WINE_TASK = "multiclass"
WINE_THRESHOLD = 6
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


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


class RBM(nn.Module):
    def __init__(self, n_vis, n_hid, gaussian_visible, generator=None):
        super().__init__()
        self.W = nn.Parameter(torch.randn(n_vis, n_hid) * 0.01)
        self.vbias = nn.Parameter(torch.zeros(n_vis))
        self.hbias = nn.Parameter(torch.zeros(n_hid))
        self.gaussian_visible = gaussian_visible
        self.generator = generator

    def ph_given_v(self, v):
        return torch.sigmoid(v @ self.W + self.hbias)

    def v_mean_given_h(self, h):
        mean = h @ self.W.t() + self.vbias
        if self.gaussian_visible:
            return mean
        return torch.sigmoid(mean)

    def cd1(self, v0):
        ph0 = self.ph_given_v(v0)
        h0 = torch.bernoulli(ph0, generator=self.generator)
        v1 = self.v_mean_given_h(h0)
        ph1 = self.ph_given_v(v1)
        n = v0.shape[0]
        self.W.data += LR_RBM * (v0.t() @ ph0 - v1.t() @ ph1) / n
        self.vbias.data += LR_RBM * (v0 - v1).mean(0)
        self.hbias.data += LR_RBM * (ph0 - ph1).mean(0)
        return torch.mean((v0 - v1) ** 2).item()


def batches(X, y=None, batch_size=BATCH_SIZE, shuffle=True, generator=None):
    if shuffle:
        idx = torch.randperm(len(X), generator=generator)
    else:
        idx = torch.arange(len(X))
    for i in range(0, len(X), batch_size):
        b = idx[i:i + batch_size].to(X.device)
        yield (X[b], y[b]) if y is not None else X[b]


def pretrain_with_autoencoders(model, X_train, generator=None):
    act = nn.ReLU()
    inp = X_train.clone()
    for k, layer in enumerate(model.hidden_layers):
        in_dim, out_dim = layer.in_features, layer.out_features
        encoder = copy.deepcopy(layer)
        decoder = nn.Linear(out_dim, in_dim).to(DEVICE)
        opt = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()),
                               lr=LR_PRETRAIN)
        mse = nn.MSELoss()
        total_all = 0.0
        for ep in range(PRETRAIN_EPOCHS):
            ep_total = 0.0
            for xb in batches(inp, generator=generator):
                opt.zero_grad()
                rec = decoder(act(encoder(xb)))
                loss = mse(rec, xb)
                loss.backward()
                opt.step()
                ep_total += loss.item() * len(xb)
            total_all += ep_total / len(inp)
        print(f"    AE слой {k + 1} ({in_dim}->{out_dim}): "
              f"reconstruction MSE (среднее по {PRETRAIN_EPOCHS} эпохам) = "
              f"{total_all / PRETRAIN_EPOCHS:.5f}")
        layer.load_state_dict(encoder.state_dict())
        with torch.no_grad():
            inp = act(encoder(inp))
    return model


def pretrain_with_rbm(model, X_train, generator=None):
    inp = X_train.clone()
    gaussian = True
    for k, layer in enumerate(model.hidden_layers):
        in_dim, out_dim = layer.in_features, layer.out_features
        rbm = RBM(in_dim, out_dim, gaussian, generator=generator).to(DEVICE)
        with torch.no_grad():
            if gaussian:
                rbm.vbias.copy_(inp.mean(0))
            else:
                mean = inp.mean(0).clamp(0.01, 0.99)
                rbm.vbias.copy_(torch.log(mean / (1 - mean)))
        total_all = 0.0
        for ep in range(PRETRAIN_EPOCHS):
            ep_total = 0.0
            for xb in batches(inp, generator=generator):
                ep_total += rbm.cd1(xb) * len(xb)
            total_all += ep_total / len(inp)
        kind = "Gaussian-Bernoulli" if gaussian else "Bernoulli-Bernoulli"
        print(f"    RBM слой {k + 1} ({in_dim}->{out_dim}, {kind}): "
              f"reconstruction MSE (среднее по {PRETRAIN_EPOCHS} эпохам) = "
              f"{total_all / PRETRAIN_EPOCHS:.5f}")
        with torch.no_grad():
            layer.weight.copy_(rbm.W.t())
            layer.bias.copy_(rbm.hbias)
            inp = rbm.ph_given_v(inp - rbm.vbias)
        gaussian = False
    return model


def set_frozen(model, frozen):
    for p in model.hidden_layers.parameters():
        p.requires_grad = not frozen
    for p in model.out.parameters():
        p.requires_grad = True


def train(model, X_tr, y_tr, X_te, y_te, task, epochs, freeze_hidden=False,
          generator=None):
    set_frozen(model, freeze_hidden)
    params = model.out.parameters() if freeze_hidden else model.parameters()
    opt = torch.optim.Adam(params, lr=LR_TRAIN)
    cls = task == "classification"
    loss_fn = nn.CrossEntropyLoss() if cls else nn.MSELoss()
    history = {"loss": [], "test_metric": []}

    for ep in range(epochs):
        model.train()
        total = 0.0
        for xb, yb in batches(X_tr, y_tr, generator=generator):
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
    return history


def evaluate(model, X_te, y_te, task, y_scaler=None, n_classes=None):
    model.eval()
    with torch.no_grad():
        out = model(X_te).cpu()
    if task == "classification":
        pred = out.argmax(1).numpy()
        true = y_te.cpu().numpy()
        binary = len(np.unique(true)) == 2
        labels = list(range(n_classes)) if n_classes is not None else None
        return {
            "Accuracy": accuracy_score(true, pred),
            "F1 (macro)": f1_score(true, pred, average="macro", zero_division=0),
            "F1 (weighted)": f1_score(true, pred, average="weighted", zero_division=0),
            "Precision": precision_score(true, pred, average="macro", zero_division=0),
            "Recall": recall_score(true, pred, average="macro", zero_division=0),
            "confusion_matrix": confusion_matrix(true, pred, labels=labels).tolist(),
        }
    pred = y_scaler.inverse_transform(out.numpy()).ravel()
    true = y_scaler.inverse_transform(y_te.cpu().numpy().reshape(-1, 1)).ravel()
    mask = true != 0
    mape = float(np.mean(np.abs((true[mask] - pred[mask]) / true[mask])) * 100) \
        if mask.any() else float("nan")
    return {
        "MAE": mean_absolute_error(true, pred),
        "RMSE": float(np.sqrt(mean_squared_error(true, pred))),
        "R2": r2_score(true, pred),
        "MAPE_%": mape,
    }


MODES = (
    ("without_pretraining", "Без предобучения"),
    ("with_autoencoder", "С предобучением AE"),
    ("with_rbm", "С предобучением RBM"),
)


def plot_curves(name, task, histories, prefix):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for key, label in MODES:
        axes[0].plot(histories[key]["loss"], label=label)
        axes[1].plot(histories[key]["test_metric"], label=label)
    axes[0].set_xlabel("Эпоха")
    axes[0].set_ylabel("Cross-entropy (train)" if task == "classification" else "MSE (train)")
    axes[0].set_title(f"{name}: функция потерь")
    axes[0].legend()
    axes[1].set_xlabel("Эпоха")
    axes[1].set_ylabel("Accuracy (test)" if task == "classification" else "MSE (test, норм.)")
    axes[1].set_title(f"{name}: качество на тесте")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(f"{prefix}_curves.png", dpi=150)
    plt.close(fig)


def plot_confusions(name, cms, class_names, prefix):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (key, label) in zip(axes, MODES):
        ConfusionMatrixDisplay(np.array(cms[key]), display_labels=class_names).plot(
            ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(f"{name}: {label}")
    plt.tight_layout()
    plt.savefig(f"{prefix}_confusion.png", dpi=150)
    plt.close(fig)


def print_summary_table(name, task, summary, prefix):
    """Печатает и сохраняет сводную таблицу в формате скриншота."""
    if task == "classification":
        metrics = ["Accuracy", "F1 (macro)", "F1 (weighted)"]
    else:
        metrics = ["MAE", "RMSE", "R2", "MAPE_%"]

    cols = [label for _, label in MODES]
    rows = []
    for m in metrics:
        row = [m]
        for key, _ in MODES:
            mean, std = summary[key][m]
            row.append(f"{mean:.4f}")
        rows.append(row)

    df = pd.DataFrame(rows, columns=["Метрика"] + cols).set_index("Метрика")
    print(f"\n  Сводная таблица [{name}]:")
    print(df.to_string())
    csv_path = f"{prefix}_summary.csv"
    df.to_csv(csv_path, encoding="utf-8-sig")
    print(f"  Таблица сохранена: {csv_path}")


def run_experiment(name, X, y, task, class_names=None, prefix="lab4"):
    print(f"\n{'=' * 70}\nДатасет: {name} | задача: {task} | объектов: {len(X)}, признаков: {X.shape[1]}")
    X = X.values.astype(np.float32)
    n_classes = 1
    y_scaler = None
    if task == "classification":
        y = np.asarray(y)
        n_classes = len(np.unique(y))
        counts = np.bincount(y)
        strat = y if counts.min() >= 2 else None
        if strat is None:
            present = np.unique(y)
            class_names = (class_names or [str(c) for c in present])
            class_names = [class_names[c] if c < len(class_names) else str(c)
                           for c in present]
            print(f"  [warn] стратификация отключена: классы {present.tolist()}, "
                  f"class_names={class_names}")
    else:
        y = np.asarray(y).astype(np.float32)
        strat = None

    results = {key: [] for key, _ in MODES}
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

        # без предобучения
        set_seed(seed)
        gen1 = torch.Generator(device=DEVICE).manual_seed(seed)
        m1 = MLP(X_tr.shape[1], HIDDEN, n_classes).to(DEVICE)
        h1 = train(m1, X_tr_t, y_tr_t, X_te_t, y_te_t, task, FINETUNE_EPOCHS,
                   generator=gen1)
        r1 = evaluate(m1, X_te_t, y_te_t, task, y_scaler, n_classes)

        # AE
        set_seed(seed)
        gen2 = torch.Generator(device=DEVICE).manual_seed(seed)
        m2 = MLP(X_tr.shape[1], HIDDEN, n_classes).to(DEVICE)
        m2 = pretrain_with_autoencoders(m2, X_tr_t, generator=gen2)
        train(m2, X_tr_t, y_tr_t, X_te_t, y_te_t, task, HEAD_EPOCHS,
              freeze_hidden=True, generator=gen2)
        set_frozen(m2, False)
        h2 = train(m2, X_tr_t, y_tr_t, X_te_t, y_te_t, task, FINETUNE_EPOCHS,
                   generator=gen2)
        r2 = evaluate(m2, X_te_t, y_te_t, task, y_scaler, n_classes)

        # RBM
        set_seed(seed)
        gen3 = torch.Generator(device=DEVICE).manual_seed(seed)
        m3 = MLP(X_tr.shape[1], HIDDEN, n_classes).to(DEVICE)
        m3 = pretrain_with_rbm(m3, X_tr_t, generator=gen3)
        train(m3, X_tr_t, y_tr_t, X_te_t, y_te_t, task, HEAD_EPOCHS,
              freeze_hidden=True, generator=gen3)
        set_frozen(m3, False)
        h3 = train(m3, X_tr_t, y_tr_t, X_te_t, y_te_t, task, FINETUNE_EPOCHS,
                   generator=gen3)
        r3 = evaluate(m3, X_te_t, y_te_t, task, y_scaler, n_classes)

        run_metrics = {
            "without_pretraining": r1,
            "with_autoencoder": r2,
            "with_rbm": r3,
        }
        for key, _ in MODES:
            results[key].append(run_metrics[key])
        if run == 0:
            first_hist = {
                "without_pretraining": h1,
                "with_autoencoder": h2,
                "with_rbm": h3,
            }
        for key, label in MODES:
            r = run_metrics[key]
            print(f"  {label}:",
                  {k: round(v, 4) for k, v in r.items() if k != "confusion_matrix"})

    plot_curves(name, task, first_hist, prefix)
    if task == "classification":
        names = class_names or [str(i) for i in range(n_classes)]
        plot_confusions(
            name,
            {key: results[key][0]["confusion_matrix"] for key, _ in MODES},
            names,
            prefix,
        )
    print(f"\n  Графики сохранены: {prefix}_curves.png"
          + (f", {prefix}_confusion.png" if task == "classification" else ""))

    summary = {}
    for key, _ in MODES:
        runs = results[key]
        keys = [k for k in runs[0] if k != "confusion_matrix"]
        summary[key] = {k: (float(np.mean([r[k] for r in runs])),
                            float(np.std([r[k] for r in runs]))) for k in keys}
        if task == "classification":
            summary[key]["confusion_matrix_first_run"] = runs[0]["confusion_matrix"]

    print(f"\n>>> ИТОГ [{name}] (среднее ± std по {N_RUNS} запускам):")
    for key, label in MODES:
        print(f"  {label}:")
        for k, v in summary[key].items():
            if k == "confusion_matrix_first_run":
                print(f"    confusion matrix (запуск 1):\n{np.array(v)}")
            else:
                print(f"    {k}: {v[0]:.4f} ± {v[1]:.4f}")

    # NEW: сводная таблица в формате отчёта
    print_summary_table(name, task, summary, prefix)

    return summary


def main():
    print("Устройство:", DEVICE)
    all_results = {}

    Xr, yr = load_raisin()
    le = LabelEncoder().fit(yr)
    all_results["Raisin"] = run_experiment(
        "Raisin", Xr, le.transform(yr), "classification",
        class_names=list(le.classes_), prefix="lab4_raisin")

    Xw, yw = load_wine_white()
    if WINE_TASK == "binary":
        yw_bin = (np.asarray(yw) >= WINE_THRESHOLD).astype(int)
        print(f"\nWine: бинаризация quality >= {WINE_THRESHOLD}: "
              f"класс 0 = {(yw_bin == 0).sum()}, класс 1 = {(yw_bin == 1).sum()}")
        all_results["WineQuality_white"] = run_experiment(
            "Wine Quality (white)", Xw, yw_bin, "classification",
            class_names=[f"<{WINE_THRESHOLD}", f">={WINE_THRESHOLD}"], prefix="lab4_wine")
    elif WINE_TASK == "multiclass":
        lew = LabelEncoder().fit(yw)
        all_results["WineQuality_white"] = run_experiment(
            "Wine Quality (white)", Xw, lew.transform(yw), "classification",
            class_names=[str(c) for c in lew.classes_], prefix="lab4_wine")
    else:
        all_results["WineQuality_white"] = run_experiment(
            "Wine Quality (white)", Xw, yw, "regression", prefix="lab4_wine")

    with open("lab4_results.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print("\nРезультаты сохранены в lab4_results.json")


if __name__ == "__main__":
    main()