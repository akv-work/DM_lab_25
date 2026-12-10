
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
        f"Нет файла {CSV_PATH}. Скачайте с "
        "https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction"
    )

df = pd.read_csv(CSV_PATH)
df = df.drop(columns=['date', 'rv1', 'rv2'])

y = df['Appliances'].values.reshape(-1, 1).astype(np.float32)
X = df.drop(columns=['Appliances']).values.astype(np.float32)

scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=SEED)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=SEED)

def to_t(a):
    return torch.tensor(a, dtype=torch.float32)

X_train_t, y_train_t = to_t(X_train), to_t(y_train)
X_val_t, y_val_t = to_t(X_val), to_t(y_val)
X_test_t, y_test_t = to_t(X_test), to_t(y_test)

BATCH_SIZE = 64
train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(TensorDataset(X_val_t, y_val_t), batch_size=BATCH_SIZE)
test_loader = DataLoader(TensorDataset(X_test_t, y_test_t), batch_size=BATCH_SIZE)

INPUT_DIM = X_train.shape[1]
HIDDEN_DIMS = [128, 64, 32, 16]
print(f"Признаков: {INPUT_DIM}, скрытые слои: {HIDDEN_DIMS}")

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
    bad = 0
    hist_tr, hist_va = [], []

    for ep in range(1, epochs + 1):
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
        vl = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                vl += crit(model(xb), yb).item() * xb.size(0)
        vl /= len(val_loader.dataset)
        hist_tr.append(run)
        hist_va.append(vl)

        if vl < best_val:
            best_val = vl
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1

        if verbose and ep % 5 == 0:
            print(f"  эпоха {ep:3d} | train MSE {run:.3f} | val MSE {vl:.3f}")

        if bad >= patience:
            if verbose:
                print(f"  Early stopping на эпохе {ep}")
            break

    model.load_state_dict(best_state)
    return model, hist_tr, hist_va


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
print("1) БАЗОВАЯ МОДЕЛЬ — без предобучения")
print("=" * 60)

base_model = MLP(INPUT_DIM, HIDDEN_DIMS)
base_model, base_tr, base_va = train_model(
    base_model, train_loader, val_loader,
    epochs=50, lr=1e-3, patience=10
)
base_metrics, base_preds, base_trues = evaluate(base_model, test_loader)
print("Baseline:", {k: round(v, 3) for k, v in base_metrics.items()})


print("\n" + "=" * 60)
print("2) ПРЕДОБУЧЕНИЕ АВТОЭНКОДЕРАМИ")
print("=" * 60)

class Autoencoder(nn.Module):
    def __init__(self, in_dim, hidden_dim):
        super().__init__()
        self.encoder = nn.Linear(in_dim, hidden_dim)
        self.decoder = nn.Linear(hidden_dim, in_dim)

    def forward(self, x):
        return self.decoder(torch.relu(self.encoder(x)))


def train_ae(ae, loader, epochs=30, lr=1e-3):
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
            print(f"    AE эпоха {ep:2d} | recon {run:.4f}")
    return ae, losses


ae_model = MLP(INPUT_DIM, HIDDEN_DIMS)
current = X_train_t.clone()
ae_hists = []

for i, h in enumerate(HIDDEN_DIMS):
    in_dim = current.shape[1]
    print(f"\n--- AE {i+1}: {in_dim} -> {h} ---")
    ae = Autoencoder(in_dim, h)
    loader = DataLoader(
        TensorDataset(current, torch.zeros(len(current))),
        batch_size=BATCH_SIZE, shuffle=True
    )
    ae, losses = train_ae(ae, loader, epochs=30, lr=1e-3)
    ae_hists.append(losses)
    with torch.no_grad():
        ae_model.linears[i].weight.copy_(ae.encoder.weight.cpu())
        ae_model.linears[i].bias.copy_(ae.encoder.bias.cpu())
        current = torch.relu(ae.encoder(current.to(DEVICE))).cpu().detach()

print("\nFine-tuning AE-модели...")
ae_model, ae_tr, ae_va = train_model(
    ae_model, train_loader, val_loader,
    epochs=50, lr=5e-4, patience=10
)
ae_metrics, ae_preds, ae_trues = evaluate(ae_model, test_loader)
print("AE-pretrained:", {k: round(v, 3) for k, v in ae_metrics.items()})


print("\n" + "=" * 60)
print("3) ПРЕДОБУЧЕНИЕ СТЕКОМ RBM")
print("=" * 60)

class RBM(nn.Module):
    def __init__(self, n_visible, n_hidden, gaussian_visible=False):
        super().__init__()
        self.gaussian_visible = gaussian_visible
        self.W = nn.Parameter(torch.randn(n_visible, n_hidden) * 0.01)
        self.b_hidden = nn.Parameter(torch.zeros(n_hidden))
        self.b_visible = nn.Parameter(torch.zeros(n_visible))

    def sample_h(self, v):
        p = torch.sigmoid(v @ self.W + self.b_hidden)
        return torch.bernoulli(p), p

    def sample_v(self, h):
        if self.gaussian_visible:
            mean = h @ self.W.t() + self.b_visible
            return mean + torch.randn_like(mean), mean
        p = torch.sigmoid(h @ self.W.t() + self.b_visible)
        return torch.bernoulli(p), p

    def cd1(self, v0, lr=0.01):
        h0, p_h0 = self.sample_h(v0)
        v1, _ = self.sample_v(h0)
        if self.gaussian_visible:
            p_h1 = torch.sigmoid(v1 @ self.W + self.b_hidden)
        else:
            _, p_h1 = self.sample_h(v1)

        with torch.no_grad():
            N = v0.size(0)
            self.W += lr * (v0.t() @ p_h0 - v1.t() @ p_h1) / N
            self.b_hidden += lr * (p_h0.sum(0) - p_h1.sum(0)) / N
            self.b_visible += lr * (v0.sum(0) - v1.sum(0)) / N
        return (v0.t() @ p_h0 - v1.t() @ p_h1).norm().item()

    def transform(self, v):
        with torch.no_grad():
            _, p = self.sample_h(v)
            return p


def train_rbm(rbm, loader, epochs=20, lr=0.01):
    rbm.to(DEVICE)
    losses = []
    for ep in range(1, epochs + 1):
        run = 0.0
        for xb, _ in loader:
            xb = xb.to(DEVICE)
            run += rbm.cd1(xb, lr=lr) * xb.size(0)
        run /= len(loader.dataset)
        losses.append(run)
        if ep % 5 == 0:
            print(f"    RBM эпоха {ep:2d} | ΔW {run:.4f}")
    return rbm, losses


rbm_model = MLP(INPUT_DIM, HIDDEN_DIMS)
current = X_train_t.clone()
rbm_hists = []

for i, h in enumerate(HIDDEN_DIMS):
    in_dim = current.shape[1]
    gaussian = (i == 0)
    kind = "GB-RBM" if gaussian else "BB-RBM"
    print(f"\n--- RBM {i+1}: {in_dim} -> {h} ({kind}) ---")

    rbm = RBM(in_dim, h, gaussian_visible=gaussian)
    loader = DataLoader(
        TensorDataset(current, torch.zeros(len(current))),
        batch_size=BATCH_SIZE, shuffle=True
    )
    lr_rbm = 1e-3 if gaussian else 1e-2
    rbm, losses = train_rbm(rbm, loader, epochs=20, lr=lr_rbm)
    rbm_hists.append(losses)

    with torch.no_grad():
        rbm_model.linears[i].weight.copy_(rbm.W.t().cpu())
        rbm_model.linears[i].bias.copy_(rbm.b_hidden.cpu())
        current = rbm.transform(current.to(DEVICE)).cpu()

print("\nFine-tuning RBM-модели...")
rbm_model, rbm_tr, rbm_va = train_model(
    rbm_model, train_loader, val_loader,
    epochs=50, lr=5e-4, patience=10
)
rbm_metrics, rbm_preds, rbm_trues = evaluate(rbm_model, test_loader)
print("RBM-pretrained:", {k: round(v, 3) for k, v in rbm_metrics.items()})


print("\n" + "=" * 60)
print("СРАВНЕНИЕ НА ТЕСТОВОЙ ВЫБОРКЕ")
print("=" * 60)
print(f"{'Модель':<25}{'MAE':>10}{'RMSE':>10}{'MAPE,%':>10}{'R²':>10}")
print("-" * 65)
for name, m in [
    ("Без предобучения", base_metrics),
    ("Автоэнкодер (ЛР3)", ae_metrics),
    ("RBM (ЛР4)", rbm_metrics)
]:
    print(f"{name:<25}{m['MAE']:>10.2f}{m['RMSE']:>10.2f}"
          f"{m['MAPE']:>10.2f}{m['R2']:>10.4f}")


fig, axes = plt.subplots(1, 3, figsize=(18, 4))

ax = axes[0]
ax.plot(base_tr, ls='--', label='baseline train')
ax.plot(base_va, ls='--', label='baseline val')
ax.plot(ae_tr, label='AE train')
ax.plot(ae_va, label='AE val')
ax.plot(rbm_tr, label='RBM train')
ax.plot(rbm_va, label='RBM val')
ax.set_xlabel('эпоха')
ax.set_ylabel('MSE')
ax.set_title('Кривые fine-tuning')
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
for i, losses in enumerate(ae_hists):
    ax.plot(losses, label=f'AE {i+1}', alpha=0.7)
ax.set_xlabel('эпоха')
ax.set_ylabel('recon MSE')
ax.set_title('Автоэнкодеры (ЛР3)')
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[2]
for i, losses in enumerate(rbm_hists):
    ax.plot(losses, label=f'RBM {i+1}', alpha=0.7)
ax.set_xlabel('эпоха')
ax.set_ylabel('||ΔW|| (CD-1)')
ax.set_title('RBM (ЛР4)')
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('lab4_variant10_results.png', dpi=150)
print("\nГрафик сохранён в lab4_variant10_results.png")
