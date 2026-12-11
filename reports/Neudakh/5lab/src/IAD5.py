
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, classification_report
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

SEED = 42
np.random.seed(SEED)

df = pd.read_csv('adult.csv')

df = df.replace('?', np.nan)
miss = df.isnull().sum()
print("Пропуски по столбцам (до обработки):")
print(miss[miss > 0])
print(f"Размер до dropna: {df.shape}")

df = df.dropna().reset_index(drop=True)
print(f"Размер после dropna: {df.shape}")

df['income'] = (df['income'].str.strip() == '>50K').astype(int)
print(f"Доля класса >50K: {df['income'].mean():.3f}")

X = df.drop(columns=['income'])
y = df['income']

cat_cols = X.select_dtypes(include=['object']).columns.tolist()
num_cols = X.select_dtypes(exclude=['object']).columns.tolist()
print(f"Категориальных признаков: {len(cat_cols)}")
print(f"Числовых признаков: {len(num_cols)}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)
print(f"Train: {X_train.shape}, Test: {X_test.shape}")

enc = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
X_train_enc = pd.DataFrame(enc.fit_transform(X_train), columns=X_train.columns)
X_test_enc = pd.DataFrame(enc.transform(X_test), columns=X_test.columns)


def run_model(name, model, Xtr, Xte, cat_features=None):
    t0 = time.time()
    if cat_features is not None:
        model.fit(Xtr, y_train, cat_features=cat_features)
    else:
        model.fit(Xtr, y_train)
    train_time = time.time() - t0

    pred = model.predict(Xte)
    pred = np.array(pred).ravel().astype(int)

    precision = precision_score(y_test, pred, pos_label=1, zero_division=0)
    recall = recall_score(y_test, pred, pos_label=1, zero_division=0)
    f1 = f1_score(y_test, pred, pos_label=1, zero_division=0)
    cm = confusion_matrix(y_test, pred)

    print(f"\n{'='*60}")
    print(f"{name}")
    print(f"{'='*60}")
    print(f"Время обучения: {train_time:.2f} с")
    print(f"Precision (>50K): {precision:.4f}")
    print(f"Recall    (>50K): {recall:.4f}")
    print(f"F1        (>50K): {f1:.4f}")
    print("Confusion matrix:")
    print(cm)
    print("\nClassification report:")
    print(classification_report(y_test, pred, target_names=['<=50K', '>50K'], digits=4))

    return {
        'name': name, 'precision': precision, 'recall': recall,
        'f1': f1, 'time': train_time, 'model': model, 'cm': cm
    }


results = []

dt = DecisionTreeClassifier(max_depth=10, random_state=SEED)
results.append(run_model("Decision Tree", dt, X_train_enc, X_test_enc))

rf = RandomForestClassifier(n_estimators=200, max_depth=20, n_jobs=-1, random_state=SEED)
results.append(run_model("Random Forest", rf, X_train_enc, X_test_enc))

ada = AdaBoostClassifier(n_estimators=100, learning_rate=0.5, random_state=SEED)
results.append(run_model("AdaBoost", ada, X_train_enc, X_test_enc))

xgb = XGBClassifier(
    n_estimators=300, learning_rate=0.1, max_depth=6,
    subsample=0.9, colsample_bytree=0.9,
    eval_metric='logloss', n_jobs=-1, random_state=SEED
)
results.append(run_model("XGBoost", xgb, X_train_enc, X_test_enc))

cat = CatBoostClassifier(
    iterations=500, learning_rate=0.05, depth=6,
    verbose=0, random_seed=SEED, allow_writing_files=False
)
results.append(run_model("CatBoost", cat, X_train, X_test, cat_features=cat_cols))


print("\n" + "=" * 70)
print("ИТОГОВОЕ СРАВНЕНИЕ (сортировка по precision для >50K)")
print("=" * 70)
print(f"{'Модель':<18}{'Precision':>12}{'Recall':>10}{'F1':>10}{'Время, с':>12}")
print("-" * 62)
for r in sorted(results, key=lambda x: x['precision'], reverse=True):
    print(f"{r['name']:<18}{r['precision']:>12.4f}{r['recall']:>10.4f}"
          f"{r['f1']:>10.4f}{r['time']:>12.2f}")


fig, axes = plt.subplots(1, 2, figsize=(15, 5))

ax = axes[0]
names = [r['name'] for r in results]
x = np.arange(len(names))
width = 0.27
ax.bar(x - width, [r['precision'] for r in results], width, label='Precision')
ax.bar(x, [r['recall'] for r in results], width, label='Recall')
ax.bar(x + width, [r['f1'] for r in results], width, label='F1')
ax.set_xticks(x)
ax.set_xticklabels(names, rotation=20, ha='right')
ax.set_ylabel('Значение метрики')
ax.set_title('Метрики для класса ">50K"')
ax.set_ylim(0, 1)
ax.legend()
ax.grid(axis='y', alpha=0.3)

best = max(results, key=lambda r: r['precision'])
ax = axes[1]
cm = best['cm']
im = ax.imshow(cm, cmap='Blues')
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(['<=50K', '>50K'])
ax.set_yticklabels(['<=50K', '>50K'])
ax.set_xlabel('Предсказано')
ax.set_ylabel('Истина')
ax.set_title(f'Confusion matrix — {best["name"]} (лучший по precision)')
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                color='white' if cm[i, j] > cm.max() / 2 else 'black')
plt.colorbar(im, ax=ax)

plt.tight_layout()
plt.savefig('lab5_variant10_results.png', dpi=150)
print("\nГрафик сохранён в lab5_variant10_results.png")


print("\n" + "=" * 60)
print(f"ТОП-10 ВАЖНЫХ ПРИЗНАКОВ — {best['name']}")
print("=" * 60)
model = best['model']
if hasattr(model, 'feature_importances_'):
    fi = pd.Series(model.feature_importances_, index=X_train.columns)
    print(fi.sort_values(ascending=False).head(10))
