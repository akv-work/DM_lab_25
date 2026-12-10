import os
import pandas as pd
import numpy as np
import time
import warnings
warnings.filterwarnings('ignore')

import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
DATA_FILE  = "glass.data"          # ← поставьте реальное имя вашего файла
DATA_PATH  = os.path.join(SCRIPT_DIR, DATA_FILE)

col_names = ['Id', 'RI', 'Na', 'Mg', 'Al', 'Si', 'K', 'Ca', 'Ba', 'Fe', 'Type']
df = pd.read_csv(DATA_PATH, header=None, names=col_names)

print("Первые 5 строк датасета:")
print(df.head())
print("\nИнформация о датасете:")
print(df.info())
print("\nРаспределение классов:")
print(df['Type'].value_counts().sort_index())

if 'Id' in df.columns:
    df = df.drop(columns=['Id'])

print("\nПропуски по колонкам:")
print(df.isna().sum()[df.isna().sum() > 0] if df.isna().any().any() else "Пропусков нет.")

numeric_cols = df.select_dtypes(include=[np.number]).columns
for col in numeric_cols:
    if df[col].isna().any():
        df[col] = df[col].fillna(df[col].median())

target_column = 'Type'
X = df.drop(columns=[target_column])
y = df[target_column].astype(int)

print(f"\nПризнаки: {X.columns.tolist()}")
print(f"Целевая переменная: {target_column}, классы: {sorted(y.unique())}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nРазмер обучающей выборки: {X_train.shape}")
print(f"Размер тестовой выборки:  {X_test.shape}")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42, n_estimators=200),
    "AdaBoost": AdaBoostClassifier(random_state=42, n_estimators=100),
    "XGBoost": XGBClassifier(
        random_state=42,
        n_estimators=200,
        use_label_encoder=False,
        eval_metric='mlogloss',
        num_class=y.nunique(),
        objective='multi:softmax'
    ),
    "CatBoost": CatBoostClassifier(
        random_state=42,
        verbose=0,
        loss_function='MultiClass',
        iterations=300
    )
}

classes_sorted = sorted(y.unique())
label_map = {c: i for i, c in enumerate(classes_sorted)}
inv_map = {i: c for c, i in label_map.items()}
y_train_enc = y_train.map(label_map)
y_test_enc = y_test.map(label_map)

def plot_confusion_matrix(y_true, y_pred, labels, title):
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=labels, yticklabels=labels,
           title=title,
           ylabel='Истинный класс',
           xlabel='Предсказанный класс')

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")

    fig.tight_layout()
    plt.show()


results = {}

for name, model in models.items():
    print(f"\n{'='*60}")
    print(f"Модель: {name}")
    start = time.time()
    model.fit(X_train_scaled, y_train_enc)
    train_time = time.time() - start

    y_pred_enc = model.predict(X_test_scaled)
    y_pred = np.array([inv_map[int(p)] for p in np.ravel(y_pred_enc)])

    acc = accuracy_score(y_test, y_pred)
    results[name] = (acc, train_time)

    print(f"Время обучения: {train_time:.2f} сек")
    print(f"Accuracy: {acc:.4f}")
    
    print("\nМатрица ошибок (текст):")
    print(confusion_matrix(y_test, y_pred, labels=classes_sorted))
    
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, labels=classes_sorted, zero_division=0))

    plot_confusion_matrix(y_test, y_pred, classes_sorted, f'Матрица ошибок: {name}')

print("\n" + "="*60)
print("Сравнение моделей:")
for name, (acc, t) in sorted(results.items(), key=lambda x: x[1][0], reverse=True):
    print(f"{name:15s} | Accuracy = {acc:.4f} | Время обучения = {t:.2f} с")

best = max(results, key=lambda k: results[k][0])
print(f"\nЛучшая модель: {best} (Accuracy = {results[best][0]:.4f})")