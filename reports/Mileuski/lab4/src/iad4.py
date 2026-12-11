import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

tf.get_logger().setLevel("ERROR")

from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score, f1_score, mean_absolute_error,
    mean_squared_error, r2_score,
)

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical

warnings.filterwarnings("ignore")

OUT = Path(__file__).parent
HIDDEN = [64, 32, 16]

AE_EPOCHS = 50
RBM_EPOCHS = 100
FT_EPOCHS = 100

BATCH = 64
LR = 1e-3
RBM_LR = 0.1

SEEDS = [0, 1, 2, 3, 4]
MODES = ["Без предобучения", "Автоэнкодер", "RBM"]


# ----------------------------------------------------------------------
# Загрузка данных
# ----------------------------------------------------------------------
def load_raisin():
    print("Загрузка Raisin (UCI id=850, вариант 9)...")
    ds = fetch_ucirepo(id=850)
    X = ds.data.features.to_numpy(dtype=np.float32)
    y = ds.data.targets["Class"].to_numpy()
    return X, y, "classification"


def load_wine():
    print("Загрузка Wine Quality White (ЛР №2)...")
    url = ("https://archive.ics.uci.edu/ml/"
           "machine-learning-databases/wine-quality/winequality-white.csv")
    df = pd.read_csv(url, sep=";")
    X = df.drop(columns=["quality"]).to_numpy(dtype=np.float32)
    y = df["quality"].to_numpy(dtype=np.float32)
    return X, y, "regression"


# ----------------------------------------------------------------------
# Подготовка выборок
# ----------------------------------------------------------------------
def prepare(X, y, kind, seed, scale="standard"):
    if kind == "classification":
        y = LabelEncoder().fit_transform(y)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=seed,
        stratify=y if kind == "classification" else None,
    )

    sc = StandardScaler() if scale == "standard" else MinMaxScaler()
    X_tr = sc.fit_transform(X_tr).astype(np.float32)
    X_te = sc.transform(X_te).astype(np.float32)

    if kind == "classification":
        n = len(np.unique(y))
        y_tr = to_categorical(y_tr, n)
        y_te = to_categorical(y_te, n)
    else:
        y_tr = y_tr.reshape(-1, 1).astype(np.float32)
        y_te = y_te.reshape(-1, 1).astype(np.float32)

    return X_tr, X_te, y_tr, y_te


# ----------------------------------------------------------------------
# MLP
# ----------------------------------------------------------------------
def build_mlp(in_dim, out_dim, activation="relu"):
    inp = Input(shape=(in_dim,))
    x = Dense(HIDDEN[0], activation=activation)(inp)
    x = Dense(HIDDEN[1], activation=activation)(x)
    x = Dense(HIDDEN[2], activation=activation)(x)
    out = Dense(out_dim,
                activation="softmax" if out_dim > 1 else "linear")(x)
    return Model(inp, out)


# ----------------------------------------------------------------------
# Автоэнкодер
# ----------------------------------------------------------------------
def pretrain_autoencoder(X_tr):
    in_dim = X_tr.shape[1]
    inp = Input(shape=(in_dim,))
    e1 = Dense(HIDDEN[0], activation="relu")(inp)
    e2 = Dense(HIDDEN[1], activation="relu")(e1)
    e3 = Dense(HIDDEN[2], activation="relu")(e2)
    d1 = Dense(HIDDEN[1], activation="relu")(e3)
    d2 = Dense(HIDDEN[0], activation="relu")(d1)
    d3 = Dense(in_dim, activation="linear")(d2)
    ae = Model(inp, d3)
    ae.compile(optimizer=Adam(LR), loss="mse")
    ae.fit(X_tr, X_tr, epochs=AE_EPOCHS, batch_size=BATCH,
           shuffle=True, verbose=0)
    return [ae.layers[1].get_weights(),
            ae.layers[2].get_weights(),
            ae.layers[3].get_weights()]


# ----------------------------------------------------------------------
# RBM (Bernoulli–Bernoulli, CD-1)
# ----------------------------------------------------------------------
def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def train_rbm(X, n_hidden, epochs=RBM_EPOCHS, lr=RBM_LR, seed=42):
    n, nv = X.shape
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 0.01, size=(nv, n_hidden)).astype(np.float32)
    bv = np.zeros(nv, dtype=np.float32)
    bh = np.zeros(n_hidden, dtype=np.float32)

    for _ in range(epochs):
        idx = rng.permutation(n)
        for s in range(0, n, BATCH):
            v0 = X[idx[s:s + BATCH]]
            ph0 = _sigmoid(v0 @ W + bh)
            h0 = (rng.random(ph0.shape) < ph0).astype(np.float32)
            v1 = _sigmoid(h0 @ W.T + bv)
            v1_bin = (rng.random(v1.shape) < v1).astype(np.float32)
            ph1 = _sigmoid(v1_bin @ W + bh)

            bs = len(v0)
            W += lr * (v0.T @ ph0 - v1_bin.T @ ph1) / bs
            bv += lr * np.mean(v0 - v1_bin, axis=0)
            bh += lr * np.mean(ph0 - ph1, axis=0)
    return W, bh


def pretrain_rbm(X_tr):
    v = X_tr.astype(np.float32).copy()
    weights = []
    for i, h in enumerate(HIDDEN):
        print(f"  RBM слой {i+1}: {v.shape[1]} -> {h}")
        W, bh = train_rbm(v, h)
        weights.append([W.copy(), bh.copy()])
        v = _sigmoid(v @ W + bh).astype(np.float32)
    return weights


def _rescale(W, b):
    fan_in, fan_out = W.shape
    target_std = np.sqrt(2.0 / (fan_in + fan_out))
    norms = np.linalg.norm(W, axis=0, keepdims=True) + 1e-8
    return (W * (target_std * np.sqrt(fan_in) / norms)).astype(np.float32), b


def apply_weights(model, weights, rescale=False):
    for i, (W, b) in enumerate(weights):
        if rescale:
            W, b = _rescale(W, b)
        model.layers[i + 1].set_weights([W, b])


# ----------------------------------------------------------------------
# Обучение и метрики
# ----------------------------------------------------------------------
def train_model(model, X_tr, y_tr, X_te, y_te, kind):
    loss = "categorical_crossentropy" if kind == "classification" else "mse"
    metrics = ["accuracy"] if kind == "classification" else ["mae"]
    model.compile(optimizer=Adam(LR), loss=loss, metrics=metrics)
    h = model.fit(X_tr, y_tr, epochs=FT_EPOCHS, batch_size=BATCH,
                  validation_data=(X_te, y_te), verbose=0, shuffle=True)
    return model.predict(X_te, verbose=0), h.history["val_loss"]


def metrics_of(y_te, pred, kind):
    if kind == "classification":
        yt = np.argmax(y_te, axis=1)
        yp = np.argmax(pred, axis=1)
        return {"accuracy": accuracy_score(yt, yp),
                "f1_macro": f1_score(yt, yp, average="macro")}
    yt = y_te.flatten(); yp = pred.flatten()
    return {"MAE": mean_absolute_error(yt, yp),
            "RMSE": float(np.sqrt(mean_squared_error(yt, yp))),
            "R2": r2_score(yt, yp)}


# ----------------------------------------------------------------------
# Графики
# ----------------------------------------------------------------------
def save_loss_plot(name, histories):
    plt.figure(figsize=(10, 5))
    for mode in MODES:
        plt.plot(histories[mode], label=mode, linewidth=2)
    plt.title(f"{name}: изменение ошибки на тестовой выборке")
    plt.xlabel("Эпоха"); plt.ylabel("Validation Loss")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(OUT / f"{name.lower().replace(' ', '_')}_loss.png", dpi=150)
    plt.close()


def save_prediction_plot(name, kind, data):
    if kind != "regression":
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, mode in zip(axes, MODES):
        yt = data[mode]["y_true"]; yp = data[mode]["y_pred"]
        ax.scatter(yt, yp, alpha=0.5)
        lo = min(yt.min(), yp.min()); hi = max(yt.max(), yp.max())
        ax.plot([lo, hi], [lo, hi], "r--")
        ax.set_title(mode); ax.set_xlabel("Истинное"); ax.set_ylabel("Предсказанное")
        ax.grid(alpha=0.3)
    plt.suptitle(f"{name}: реальные и предсказанные значения")
    plt.tight_layout()
    plt.savefig(OUT / f"{name.lower().replace(' ', '_')}_predictions.png", dpi=150)
    plt.close()


# ----------------------------------------------------------------------
# Основной цикл
# ----------------------------------------------------------------------
def run_dataset(name, X, y, kind):
    print("\n" + "=" * 65)
    print(f"ДАТАСЕТ: {name}")
    print("=" * 65)
    rows = []
    last_hist, last_pred = {}, {}
    out_dim = len(np.unique(y)) if kind == "classification" else 1

    for seed in SEEDS:
        print(f"\nЗапуск с seed = {seed}")
        tf.keras.utils.set_random_seed(seed)

        Xs_tr, Xs_te, ys_tr, ys_te = prepare(X, y, kind, seed, "standard")
        Xm_tr, Xm_te, ym_tr, ym_te = prepare(X, y, kind, seed, "minmax")

        ae_w = pretrain_autoencoder(Xs_tr)
        rbm_w = pretrain_rbm(Xm_tr)

        for mode in MODES:
            print(f"\nМетод: {mode}")
            tf.keras.utils.set_random_seed(seed)

            if mode == "RBM":
                model = build_mlp(Xm_tr.shape[1], out_dim, activation="sigmoid")
                apply_weights(model, rbm_w, rescale=True)
                pred, hist = train_model(model, Xm_tr, ym_tr, Xm_te, ym_te, kind)
                m = metrics_of(ym_te, pred, kind)
                y_true_last = ym_te
            else:
                model = build_mlp(Xs_tr.shape[1], out_dim, activation="relu")
                if mode == "Автоэнкодер":
                    apply_weights(model, ae_w, rescale=False)
                pred, hist = train_model(model, Xs_tr, ys_tr, Xs_te, ys_te, kind)
                m = metrics_of(ys_te, pred, kind)
                y_true_last = ys_te

            rows.append({"dataset": name, "seed": seed, "mode": mode, **m})
            print("Результаты:", ", ".join(f"{k} = {v:.4f}" for k, v in m.items()))

            if seed == SEEDS[-1]:
                last_hist[mode] = hist
                if kind == "regression":
                    last_pred[mode] = {"y_true": y_true_last.flatten(),
                                       "y_pred": pred.flatten()}

    results = pd.DataFrame(rows)
    metric_cols = (["accuracy", "f1_macro"] if kind == "classification"
                   else ["MAE", "RMSE", "R2"])
    summary = results.groupby("mode")[metric_cols].agg(["mean", "std"]).reindex(MODES)

    print("\nИТОГОВЫЕ РЕЗУЛЬТАТЫ:")
    print(summary.round(4).to_string())

    base = name.lower().replace(" ", "_")
    results.to_csv(OUT / f"{base}_results.csv", index=False)
    summary.to_csv(OUT / f"{base}_summary.csv")
    save_loss_plot(name, last_hist)
    save_prediction_plot(name, kind, last_pred)
    return results, summary


if __name__ == "__main__":
    all_res = []

    X_r, y_r, k_r = load_raisin()
    print("Размерность Raisin:", X_r.shape)
    print("Классы Raisin:", np.unique(y_r))
    res_r, sum_r = run_dataset("Raisin", X_r, y_r, k_r)
    all_res.append(res_r)

    X_w, y_w, k_w = load_wine()
    print("\nРазмерность Wine Quality:", X_w.shape)
    print("Уникальные quality:", np.unique(y_w))
    res_w, sum_w = run_dataset("Wine Quality", X_w, y_w, k_w)
    all_res.append(res_w)

    pd.concat(all_res, ignore_index=True).to_csv(
        OUT / "lab4_all_results.csv", index=False)

    print("\n" + "=" * 65)
    print("ЛАБОРАТОРНАЯ РАБОТА №4 ЗАВЕРШЕНА")
    print("=" * 65)
    for f in sorted(OUT.glob("*")):
        if f.is_file() and f.suffix in (".csv", ".png"):
            print(" -", f.name)