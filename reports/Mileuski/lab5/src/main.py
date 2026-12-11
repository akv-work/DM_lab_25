
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier


# ==========================================
# 1. Загрузка датасета Glass Identification
# ==========================================

data_path = Path(__file__).parent / "glass.csv"
data = pd.read_csv(data_path)

X = data.drop("Type", axis=1)
y = data["Type"]

print("Датасет Glass Identification")
print("Объектов:", len(X), "| признаков:", X.shape[1])
print("Названия признаков:", list(X.columns))
print("Классы:", np.unique(y))

print("\nКоличество объектов каждого класса:")
print(y.value_counts().sort_index())


# ==========================================
# 2. Разделение на обучающую и тестовую выборки
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)


# ==========================================
# 3. Стандартизация данных
# ==========================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("\nРазбиение 70/30, stratify, random_state=42")
print(f"Обучающая выборка: {X_train.shape}")
print(f"Тестовая выборка: {X_test.shape}")


# ==========================================
# 4. Подготовка классов для XGBoost
# ==========================================

label_encoder = LabelEncoder()

y_train_encoded = label_encoder.fit_transform(y_train)


# ==========================================
# 5. Создание моделей
# ==========================================

models = {
    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        random_state=42
    ),

    "AdaBoost": AdaBoostClassifier(
        random_state=42
    ),

    "CatBoost": CatBoostClassifier(
        verbose=0,
        random_state=42,
        allow_writing_files=False
    ),

    "XGBoost": XGBClassifier(
        random_state=42,
        eval_metric="mlogloss",
        objective="multi:softprob",
        num_class=len(label_encoder.classes_),
        n_jobs=1
    )
}


# ==========================================
# 6. Обучение и оценка моделей
# ==========================================

rows = []
preds = {}

for name, model in models.items():

    if name == "XGBoost":

        model.fit(X_train, y_train_encoded)

        pred_encoded = model.predict(X_test)

        pred = label_encoder.inverse_transform(
            pred_encoded.astype(int)
        )

    else:

        model.fit(X_train, y_train)

        pred = model.predict(X_test)

    preds[name] = pred

    acc = accuracy_score(y_test, pred)

    rows.append((name, acc))

    print("\n" + "=" * 60)
    print(f"Отчёт ({name}):")
    print("=" * 60)

    print(
        classification_report(
            y_test,
            pred,
            labels=label_encoder.classes_,
            zero_division=0
        )
    )

    print(f"Accuracy: {acc:.4f}")


# ==========================================
# 7. Сравнение моделей
# ==========================================

best_name, best_acc = max(
    rows,
    key=lambda row: row[1]
)

print("\n" + "=" * 60)
print("СРАВНЕНИЕ МОДЕЛЕЙ")
print("=" * 60)

for name, acc in sorted(
    rows,
    key=lambda row: row[1],
    reverse=True
):
    print(f"{name}: Accuracy = {acc:.4f}")

print(
    f"\nЛучшая модель: {best_name} "
    f"(Accuracy = {best_acc:.4f})"
)


# ==========================================
# 8. Построение графиков
# ==========================================

names = [row[0] for row in rows]
accuracies = [row[1] for row in rows]

plt.style.use("seaborn-v0_8-whitegrid")

fig, (ax1, ax2) = plt.subplots(
    1, 2,
    figsize=(16, 6)
)

fig.suptitle(
    "Сравнение моделей классификации стекла",
    fontsize=16,
    fontweight="bold"
)


# Диаграмма точности моделей

x = np.arange(len(names))

bars = ax1.bar(
    x,
    accuracies,
    color="#4C72B0",
    edgecolor="white"
)

for bar, value in zip(bars, accuracies):

    ax1.text(
        bar.get_x() + bar.get_width() / 2,
        value + 0.01,
        f"{value:.4f}",
        ha="center",
        va="bottom",
        fontsize=9
    )

ax1.set_xticks(x)
ax1.set_xticklabels(names, rotation=15)
ax1.set_ylim(0, 1.05)
ax1.set_ylabel("Accuracy")
ax1.set_title("Общая точность по моделям")


# Матрица ошибок лучшей модели

ConfusionMatrixDisplay.from_predictions(
    y_test,
    preds[best_name],
    labels=label_encoder.classes_,
    ax=ax2,
    cmap="Blues",
    colorbar=False
)

ax2.set_title(f"Матрица ошибок: {best_name}")


# Сохранение графиков

plt.tight_layout(rect=[0, 0, 1, 0.94])

output_path = Path(__file__).parent / "glass_comparison.png"

plt.savefig(
    output_path,
    dpi=150,
    bbox_inches="tight"
)

print(f"\nГрафики сохранены в файл: {output_path}")

plt.show()
