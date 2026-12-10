
import os
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Устройство: {DEVICE}")

CSV_PATH = 'energydata_complete.csv'
if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(
        f"Не найден файл {CSV_PATH}. Скачайте датасет с "
        "https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction"
    )

df = pd.read_csv(CSV_PATH)
print(f"Исходный размер: {df.shape}")

df = df.drop(columns=['date', 'rv1', 'rv2'])

y = df['Appliances'].values.reshape(-1, 1).astype(np.float32)
X = df.drop(columns=['Appliances']).values.astype(np.float32)

scaler = StandardScaler()
X = scaler.fit_transform(X)

print(f"Признаков: {X.shape[1]}, объектов: {X.shape[0]}")

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.2, random_state=SEED
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=SEED
)

def to_t(arr):
    return torch.tensor(arr, dtype=torch.float32)

X_train_t, y_train_t = to_t(X_train), to_t(y_train)
X_val_t, y_val_t = to_t(X_val), to_t(y_val)
X_test_t, y_test_t = to_t(X_test), to_t(y_test)

BATCH_SIZE = 64
train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(TensorDataset(X_val_t, y_val_t), batch_size=BATCH_SIZE)
test_loader = DataLoader(TensorDataset(X_test_t, y_test_t), batch_size=BATCH_SIZE)

INPUT_DIM = X_train.shape[1]
HIDDEN_DIMS = [128, 64, 32, 16]

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dims):
        super().__init__()
        self.linears = nn.ModuleList()
        prev = input_dim
        for h in hidden_dims:
            self.linears.append(nn.Linear(prev, h))
            prev = h
        self.out = nn.Linear(prev, 1)

    def forward(self, x):
        for lin in self.linears:
            x = torch.relu(lin(x))
        return self.out(x)


def train_model(model, train_loader, val_loader,
                epochs=50, lr=1e-3, patience=10, verbose=True):
    model.to(DEVICE)
    crit = nn.MSELoss()
    opt = optim.Adam(model.parameters(), lr=lr)

    best_val = float('inf')
    best_state = copy.deepcopy(model.state_dict())
    bad_epochs = 0
    hist_train, hist_val = [], []

    for epoch in range(1, epochs + 1):
        model.train()
        run = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            run += loss.item() * xb.size(0)
        run /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                val_loss += crit(model(xb), yb).item() * xb.size(0)
        val_loss /= len(val_loader.dataset)

        hist_train.append(run)
        hist_val.append(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1

        if verbose and epoch % 5 == 0:
            print(f"  эпоха {epoch:3d} | train MSE {run:.3f} | val MSE {val_loss:.3f}")

        if bad_epochs >= patience:
            if verbose:
                print(f"  Early stopping на эпохе {epoch} (patience={patience})")
            break

    model.load_state_dict(best_state)
    return model, hist_train, hist_val


def evaluate(model, loader):
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for xb, yb in loader:
            preds.append(model(xb.to(DEVICE)).cpu().numpy())
            trues.append(yb.numpy())
    preds = np.vstack(preds)
    trues = np.vstack(trues)

    mae = mean_absolute_error(trues, preds)
    rmse = float(np.sqrt(mean_squared_error(trues, preds)))
    r2 = r2_score(trues, preds)

    mask = trues != 0
    mape = float(np.mean(np.abs((trues[mask] - preds[mask]) / trues[mask])) * 100)

    return {'MAE': mae, 'RMSE': rmse, 'MAPE': mape, 'R2': r2}, preds, trues


print("\n" + "=" * 60)
print("БАЗОВАЯ МОДЕЛЬ (без предобучения)")
print("=" * 60)

baseline_model = MLP(INPUT_DIM, HIDDEN_DIMS)
baseline_model, base_tr, base_val = train_model(
    baseline_model, train_loader, val_loader,
    epochs=50, lr=1e-3, patience=10
)
base_metrics, base_preds, base_trues = evaluate(baseline_model, test_loader)
print("Метрики baseline:", {k: round(v, 3) for k, v in base_metrics.items()})


print("\n" + "=" * 60)
print("ПРЕДОБУЧЕНИЕ АВТОЭНКОДЕРАМИ")
print("=" * 60)

class Autoencoder(nn.Module):
    def __init__(self, in_dim, hidden_dim):
        super().__init__()
        self.encoder = nn.Linear(in_dim, hidden_dim)
        self.decoder = nn.Linear(hidden_dim, in_dim)

    def forward(self, x):
        h = torch.relu(self.encoder(x))
        return self.decoder(h)


def train_autoencoder(ae, loader, epochs=30, lr=1e-3):
    ae.to(DEVICE)
    crit = nn.MSELoss()
    opt = optim.Adam(ae.parameters(), lr=lr)
    losses = []
    for ep in range(1, epochs + 1):
        run = 0.0
        for xb, _ in loader:
            xb = xb.to(DEVICE)
            opt.zero_grad()
            loss = crit(ae(xb), xb)
            loss.backward()
            opt.step()
            run += loss.item() * xb.size(0)
        run /= len(loader.dataset)
        losses.append(run)
        if ep % 10 == 0:
            print(f"    эпоха {ep:2d} | reconstruction loss {run:.4f}")
    return ae, losses


pretrained_model = MLP(INPUT_DIM, HIDDEN_DIMS)
current_data = X_train_t.clone()
ae_histories = []

for i, h in enumerate(HIDDEN_DIMS):
    in_dim = current_data.shape[1]
    print(f"\n--- Автоэнкодер {i+1}/{len(HIDDEN_DIMS)}: {in_dim} -> {h} ---")

    ae = Autoencoder(in_dim, h)
    dummy_y = torch.zeros(len(current_data))
    ae_loader = DataLoader(
        TensorDataset(current_data, dummy_y),
        batch_size=BATCH_SIZE, shuffle=True
    )
    ae, losses = train_autoencoder(ae, ae_loader, epochs=30, lr=1e-3)
    ae_histories.append(losses)

    with torch.no_grad():
        pretrained_model.linears[i].weight.copy_(ae.encoder.weight.cpu())
        pretrained_model.linears[i].bias.copy_(ae.encoder.bias.cpu())
        current_data = torch.relu(ae.encoder(current_data.to(DEVICE))).cpu().detach()

print("\nВеса успешно перенесены в MLP.")


print("\n" + "=" * 60)
print("FINE-TUNING ПРЕДОБУЧЕННОЙ МОДЕЛИ")
print("=" * 60)

pretrained_model, pre_tr, pre_val = train_model(
    pretrained_model, train_loader, val_loader,
    epochs=50, lr=5e-4, patience=10
)
pre_metrics, pre_preds, pre_trues = evaluate(pretrained_model, test_loader)
print("Метрики pretrained:", {k: round(v, 3) for k, v in pre_metrics.items()})


print("\n" + "=" * 60)
print("СРАВНЕНИЕ НА ТЕСТОВОЙ ВЫБОРКЕ")
print("=" * 60)
print(f"{'Модель':<15}{'MAE':>10}{'RMSE':>10}{'MAPE,%':>10}{'R²':>10}")
print("-" * 55)
for name, m in [("Baseline", base_metrics), ("Pretrained", pre_metrics)]:
    print(f"{name:<15}{m['MAE']:>10.2f}{m['RMSE']:>10.2f}"
          f"{m['MAPE']:>10.2f}{m['R2']:>10.4f}")


fig, axes = plt.subplots(1, 3, figsize=(16, 4))

ax = axes[0]
ax.plot(base_tr, label='baseline train', linestyle='--')
ax.plot(base_val, label='baseline val', linestyle='--')
ax.plot(pre_tr, label='pretrained train')
ax.plot(pre_val, label='pretrained val')
ax.set_xlabel('эпоха')
ax.set_ylabel('MSE')
ax.set_title('Кривые обучения MLP')
ax.legend()
ax.grid(True, alpha=0.3)

ax = axes[1]
for i, losses in enumerate(ae_histories):
    ax.plot(losses, label=f'AE {i+1} ({HIDDEN_DIMS[i]})')
ax.set_xlabel('эпоха')
ax.set_ylabel('reconstruction MSE')
ax.set_title('Обучение автоэнкодеров')
ax.legend()
ax.grid(True, alpha=0.3)

ax = axes[2]
n = 100
ax.plot(base_trues[:n], label='истина', color='black', linewidth=1.5)
ax.plot(base_preds[:n], label='baseline', alpha=0.7)
ax.plot(pre_preds[:n], label='pretrained', alpha=0.7)
ax.set_xlabel('пример')
ax.set_ylabel('Appliances, Wh')
ax.set_title('Предсказания (первые 100)')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('lab3_variant10_results.png', dpi=150)
plt.show()

print("\nГрафик сохранён в lab3_variant10_results.png")
