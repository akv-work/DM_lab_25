import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_percentage_error, f1_score, confusion_matrix, ConfusionMatrixDisplay

torch.manual_seed(42)

class Autoencoder(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.enc = nn.Linear(in_dim, out_dim)
        self.dec = nn.Linear(out_dim, in_dim)
        self.act = nn.ReLU()

    def forward(self, x):
        return self.dec(self.act(self.enc(x)))

    def get_features(self, x):
        return self.act(self.enc(x))

class RBM:
    def __init__(self, in_dim, out_dim):
        self.W = torch.randn(in_dim, out_dim) * 0.1
        self.bv = torch.zeros(in_dim)
        self.bh = torch.zeros(out_dim)

    def forward(self, x):
        return torch.sigmoid(x @ self.W + self.bh)

    def backward(self, h):
        return torch.sigmoid(h @ self.W.T + self.bv)

    def train(self, data, epochs=25, batch_size=128, lr=0.05):
        for _ in range(epochs):
            perm = torch.randperm(data.size(0))
            for i in range(0, data.size(0), batch_size):
                v0 = data[perm[i:i + batch_size]]
                ph0 = self.forward(v0)
                h0 = (ph0 > torch.rand_like(ph0)).float()
                v1 = self.backward(h0)
                ph1 = self.forward(v1)
                self.W += lr * (v0.T @ ph0 - v1.T @ ph1) / v0.size(0)
                self.bv += lr * (v0 - v1).mean(dim=0)
                self.bh += lr * (ph0 - ph1).mean(dim=0)

class DeepNet(nn.Module):
    def __init__(self, in_dim, h1, h2, h3, out_dim):
        super().__init__()
        self.enc1 = nn.Linear(in_dim, h1)
        self.enc2 = nn.Linear(h1, h2)
        self.enc3 = nn.Linear(h2, h3)
        self.out = nn.Linear(h3, out_dim)
        self.act = nn.ReLU()

    def forward(self, x):
        x = self.act(self.enc1(x))
        x = self.act(self.enc2(x))
        x = self.act(self.enc3(x))
        return self.out(x)

def train_ae(ae, data, epochs=100, lr=0.01):
    optimizer = optim.Adam(ae.parameters(), lr=lr)
    criterion = nn.MSELoss()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = criterion(ae(data), data)
        loss.backward()
        optimizer.step()
    return ae

def train_net(net, X, y, epochs=150, lr=0.005, is_cls=False):
    optimizer = optim.Adam(net.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss() if is_cls else nn.MSELoss()
    history = []
    for _ in range(epochs):
        optimizer.zero_grad()
        out = net(X)
        if not is_cls:
            out = out.squeeze()
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        history.append(loss.item())
    return net, history

def pretrain_and_eval(X_train, y_train, X_test, y_test, in_dim, out_dim, is_cls):
    epochs = 200 if is_cls else 150

    net_no = DeepNet(in_dim, 128, 64, 32, out_dim)
    net_no, hist_no = train_net(net_no, X_train, y_train, epochs=epochs, is_cls=is_cls)

    ae1 = train_ae(Autoencoder(in_dim, 128), X_train)
    h1_ae = ae1.get_features(X_train).detach()
    ae2 = train_ae(Autoencoder(128, 64), h1_ae)
    h2_ae = ae2.get_features(h1_ae).detach()
    ae3 = train_ae(Autoencoder(64, 32), h2_ae)

    net_ae = DeepNet(in_dim, 128, 64, 32, out_dim)
    net_ae.enc1.weight.data, net_ae.enc1.bias.data = ae1.enc.weight.data.clone(), ae1.enc.bias.data.clone()
    net_ae.enc2.weight.data, net_ae.enc2.bias.data = ae2.enc.weight.data.clone(), ae2.enc.bias.data.clone()
    net_ae.enc3.weight.data, net_ae.enc3.bias.data = ae3.enc.weight.data.clone(), ae3.enc.bias.data.clone()
    net_ae, hist_ae = train_net(net_ae, X_train, y_train, epochs=epochs, is_cls=is_cls)

    rbm1 = RBM(in_dim, 128)
    rbm1.train(X_train)
    h1_rbm = rbm1.forward(X_train)
    rbm2 = RBM(128, 64)
    rbm2.train(h1_rbm)
    h2_rbm = rbm2.forward(h1_rbm)
    rbm3 = RBM(64, 32)
    rbm3.train(h2_rbm)

    net_rbm = DeepNet(in_dim, 128, 64, 32, out_dim)
    net_rbm.enc1.weight.data, net_rbm.enc1.bias.data = rbm1.W.T.clone(), rbm1.bh.clone()
    net_rbm.enc2.weight.data, net_rbm.enc2.bias.data = rbm2.W.T.clone(), rbm2.bh.clone()
    net_rbm.enc3.weight.data, net_rbm.enc3.bias.data = rbm3.W.T.clone(), rbm3.bh.clone()
    net_rbm, hist_rbm = train_net(net_rbm, X_train, y_train, epochs=epochs, is_cls=is_cls)

    with torch.no_grad():
        if is_cls:
            p_no = torch.argmax(net_no(X_test), dim=1).numpy()
            p_ae = torch.argmax(net_ae(X_test), dim=1).numpy()
            p_rbm = torch.argmax(net_rbm(X_test), dim=1).numpy()
            m_no = f1_score(y_test, p_no, average='macro')
            m_ae = f1_score(y_test, p_ae, average='macro')
            m_rbm = f1_score(y_test, p_rbm, average='macro')
            return (hist_no, hist_ae, hist_rbm), (m_no, m_ae, m_rbm), (p_no, p_ae, p_rbm)
        else:
            p_no = net_no(X_test).numpy().squeeze()
            p_ae = net_ae(X_test).numpy().squeeze()
            p_rbm = net_rbm(X_test).numpy().squeeze()
            m_no = mean_absolute_percentage_error(y_test, p_no)
            m_ae = mean_absolute_percentage_error(y_test, p_ae)
            m_rbm = mean_absolute_percentage_error(y_test, p_rbm)
            return (hist_no, hist_ae, hist_rbm), (m_no, m_ae, m_rbm), None

df_e = pd.read_csv("https://archive.ics.uci.edu/ml/machine-learning-databases/00374/energydata_complete.csv").drop(columns=['date'])
X_e = MinMaxScaler().fit_transform(df_e.drop(columns=['Appliances']).values)
y_e = df_e['Appliances'].values
X_tr_e, X_te_e, y_tr_e, y_te_e = train_test_split(X_e, y_e, test_size=0.2, random_state=42)

hists_e, (mape_no, mape_ae, mape_rbm), _ = pretrain_and_eval(
    torch.tensor(X_tr_e, dtype=torch.float32),
    torch.tensor(y_tr_e, dtype=torch.float32),
    torch.tensor(X_te_e, dtype=torch.float32),
    y_te_e, 27, 1, False
)

df_d = pd.read_csv("https://archive.ics.uci.edu/ml/machine-learning-databases/optdigits/optdigits.tra", header=None)
X_d = MinMaxScaler().fit_transform(df_d.iloc[:, :-1].values)
y_d = df_d.iloc[:, -1].values
X_tr_d, X_te_d, y_tr_d, y_te_d = train_test_split(X_d, y_d, test_size=0.2, random_state=42)

hists_d, (f1_no, f1_ae, f1_rbm), preds_d = pretrain_and_eval(
    torch.tensor(X_tr_d, dtype=torch.float32),
    torch.tensor(y_tr_d, dtype=torch.long),
    torch.tensor(X_te_d, dtype=torch.float32),
    y_te_d, 64, 10, True
)

print(f"Регрессия (Appliances) | MAPE без ПТ: {mape_no:.4f} | Autoencoder: {mape_ae:.4f} | RBM: {mape_rbm:.4f}")
print(f"Классификация (Digits) | F1 без ПТ: {f1_no:.4f} | Autoencoder: {f1_ae:.4f} | RBM: {f1_rbm:.4f}")

fig1, axs1 = plt.subplots(1, 2, figsize=(14, 5))
axs1[0].plot(hists_e[0], label=f'Без ПТ (MAPE={mape_no:.2f})', color='red')
axs1[0].plot(hists_e[1], label=f'Autoencoder (MAPE={mape_ae:.2f})', color='green')
axs1[0].plot(hists_e[2], label=f'RBM (MAPE={mape_rbm:.2f})', color='blue')
axs1[0].set_title('Регрессия (Appliances): MSE Loss')
axs1[0].set_xlabel('Эпохи')
axs1[0].set_ylabel('MSE')
axs1[0].legend()

axs1[1].plot(hists_d[0], label=f'Без ПТ (F1={f1_no:.3f})', color='red')
axs1[1].plot(hists_d[1], label=f'Autoencoder (F1={f1_ae:.3f})', color='green')
axs1[1].plot(hists_d[2], label=f'RBM (F1={f1_rbm:.3f})', color='blue')
axs1[1].set_title('Классификация (Optdigits): CrossEntropy Loss')
axs1[1].set_xlabel('Эпохи')
axs1[1].set_ylabel('Loss')
axs1[1].legend()
fig1.tight_layout()

fig2, axs2 = plt.subplots(1, 3, figsize=(16, 5))
titles = ['Без предобучения', 'Autoencoder', 'RBM']
cmaps = ['Reds', 'Greens', 'Blues']
for i in range(3):
    cm = confusion_matrix(y_te_d, preds_d[i])
    ConfusionMatrixDisplay(cm).plot(ax=axs2[i], cmap=cmaps[i], colorbar=False)
    axs2[i].set_title(titles[i])
fig2.tight_layout()

plt.show()