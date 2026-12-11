import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.metrics import accuracy_score, precision_score, confusion_matrix, ConfusionMatrixDisplay
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

df = pd.read_csv('adult.csv', na_values='?')
for col in df.columns:
    df[col] = df[col].fillna(df[col].mode()[0])

y = (df['income'] == '>50K').astype(int)
X = pd.get_dummies(df.drop(columns=['income']), drop_first=True).astype(float)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

models = {
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    'AdaBoost': AdaBoostClassifier(n_estimators=100, random_state=42),
    'XGBoost': XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss'),
    'CatBoost': CatBoostClassifier(iterations=200, random_seed=42, verbose=0)
}

names = []
precs = []
accs = []
preds = []

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    names.append(name)
    precs.append(prec)
    accs.append(acc)
    preds.append(y_pred)
    print(f"{name:15s} | Precision (>50K): {prec:.4f} | Accuracy: {acc:.4f}")

x = np.arange(len(names))
w = 0.35

fig1, ax = plt.subplots(figsize=(11, 5))
b1 = ax.bar(x - w/2, precs, w, label='Precision (>50K)', color='royalblue')
b2 = ax.bar(x + w/2, accs, w, label='Accuracy', color='mediumseagreen')
ax.set_xticks(x)
ax.set_xticklabels(names)
ax.set_ylim(0, 1.05)
ax.set_title('Сравнение моделей (Adult Census Income)')
ax.legend()
for b in b1:
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.01, f'{b.get_height():.3f}', ha='center')
for b in b2:
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.01, f'{b.get_height():.3f}', ha='center')
fig1.tight_layout()

fig2, axs = plt.subplots(2, 3, figsize=(15, 9))
for i, name in enumerate(names):
    cm = confusion_matrix(y_test, preds[i])
    ConfusionMatrixDisplay(cm, display_labels=['<=50K', '>50K']).plot(ax=axs.flat[i], cmap='Blues', colorbar=False)
    axs.flat[i].set_title(name)
axs.flat[5].axis('off')
fig2.tight_layout()

plt.show()