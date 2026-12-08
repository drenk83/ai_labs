"""Классификатор тем Reuters: LSTM."""

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import keras
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

num_words = 5000
maxlen = 120
embed_dim = 32
batch_size = 128
epochs = 4
learning_rate = 0.001
baseline_units = 64
comparison_units = [8, 16, 24, 32, 40, 48, 56, 80, 96, 128]
units_list = sorted([baseline_units, *comparison_units])

os.makedirs("figures", exist_ok=True)

(x_train, y_train), (x_test, y_test) = keras.datasets.reuters.load_data(
    num_words=num_words, test_split=0.2, seed=113
)
x_train = keras.utils.pad_sequences(
    x_train, maxlen=maxlen, padding="pre", truncating="pre"
)
x_test = keras.utils.pad_sequences(
    x_test, maxlen=maxlen, padding="pre", truncating="pre"
)
y_train = np.array(y_train)
y_test = np.array(y_test)
n_classes = int(max(y_train.max(), y_test.max())) + 1

if hasattr(keras.datasets.reuters, "get_label_names"):
    names = list(keras.datasets.reuters.get_label_names())
else:
    names = []
    for label in range(n_classes):
        names.append(str(label))

print("Словарь:", num_words)
print("Длина последовательности:", maxlen)
print("Обучающая выборка:", len(y_train))
print("Тестовая выборка:", len(y_test))
print("Классов:", n_classes)

counts = np.bincount(y_train, minlength=n_classes)
majority = int(np.argmax(counts))
majority_acc = float(np.mean(y_test == majority))
print("Самый частый класс в обучении:", majority, names[majority], int(counts[majority]))
print("Accuracy постоянного ответа этим классом:", round(majority_acc, 4))

# Схема базовой сети. Ширина LSTM на рисунке — 64.
fig, ax = plt.subplots(figsize=(10, 2.6))
ax.set_xlim(0, 12)
ax.set_ylim(0, 3)
ax.axis("off")
scheme_boxes = [
    (0.2, "Индексы\nслов"),
    (3.2, "Embedding\n32"),
    (6.2, "LSTM\n64"),
    (9.2, "Dense\n46, softmax"),
]
for left, text in scheme_boxes:
    box = FancyBboxPatch(
        (left, 0.7),
        2.2,
        1.5,
        boxstyle="round,pad=0.05,rounding_size=0.15",
        fill=False,
        linewidth=1.4,
    )
    ax.add_patch(box)
    ax.text(left + 1.1, 1.45, text, ha="center", va="center", fontsize=11)
for left in (2.4, 5.4, 8.4):
    arrow = FancyArrowPatch(
        (left, 1.45),
        (left + 0.8, 1.45),
        arrowstyle="-|>",
        mutation_scale=14,
        linewidth=1.3,
    )
    ax.add_patch(arrow)
fig.tight_layout()
scheme_path = os.path.join("figures", "scheme.png")
fig.savefig(scheme_path, dpi=150)
plt.close(fig)

table_units = []
table_acc = []
table_precision = []
table_recall = []
table_f1 = []
table_specificity = []
table_auc = []
table_auc_micro = []
roc_by_width = {}

baseline_matrix = None
baseline_loss = None
baseline_train_acc = None
y_bin = label_binarize(y_test, classes=list(range(n_classes)))

for index, units in enumerate(units_list):
    print()
    print("Опыт", index + 1, "из", len(units_list), ", нейронов", units, flush=True)

    # Одинаковое зерно перед инициализацией каждой модели.
    keras.utils.set_random_seed(22)

    model = keras.Sequential()
    model.add(keras.Input(shape=(maxlen,)))
    model.add(
        keras.layers.Embedding(
            input_dim=num_words, output_dim=embed_dim, mask_zero=True
        )
    )
    model.add(keras.layers.LSTM(units, activation="tanh", recurrent_activation="sigmoid"))
    model.add(keras.layers.Dense(n_classes, activation="softmax"))
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    if units == baseline_units:
        model.summary()

    history = model.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        verbose=2,
    )

    proba = model.predict(x_test, batch_size=batch_size, verbose=0)
    proba = np.array(proba, dtype=np.float64)
    row_sums = proba.sum(axis=1, keepdims=True)
    proba = proba / row_sums
    pred = np.argmax(proba, axis=1)

    acc = accuracy_score(y_test, pred)
    precision = precision_score(y_test, pred, average="weighted", zero_division=0)
    recall = recall_score(y_test, pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, pred, average="weighted", zero_division=0)

    matrix = confusion_matrix(y_test, pred, labels=list(range(n_classes)))
    total = int(matrix.sum())
    spec_sum = 0.0
    support_sum = 0
    for label in range(n_classes):
        tp = int(matrix[label, label])
        row = int(matrix[label, :].sum())
        col = int(matrix[:, label].sum())
        fn = row - tp
        fp = col - tp
        tn = total - tp - fn - fp
        if tn + fp == 0:
            spec = 0.0
        else:
            spec = tn / (tn + fp)
        spec_sum += spec * row
        support_sum += row
    specificity = spec_sum / support_sum

    support = y_bin.sum(axis=0)
    evaluable = np.flatnonzero((support > 0) & (support < len(y_test)))
    class_auc = [roc_auc_score(y_bin[:, label], proba[:, label]) for label in evaluable]
    auc_weighted = np.average(class_auc, weights=support[evaluable])
    auc_macro = np.mean(class_auc)
    fpr, tpr, _ = roc_curve(y_bin.ravel(), proba.ravel())
    auc_micro = auc(fpr, tpr)
    roc_by_width[units] = (fpr, tpr, auc_micro)

    print("Accuracy:", round(float(acc), 4))
    print("Precision:", round(float(precision), 4))
    print("Recall:", round(float(recall), 4))
    print("F-мера:", round(float(f1), 4))
    print("Специфичность:", round(float(specificity), 4))
    print("AUC weighted:", round(float(auc_weighted), 4))
    print("AUC macro:", round(float(auc_macro), 4))
    print("AUC micro:", round(float(auc_micro), 4))

    if units == baseline_units:
        print("Потери по эпохам:", [round(float(v), 4) for v in history.history["loss"]])
        print(
            "Accuracy обучения по эпохам:",
            [round(float(v), 4) for v in history.history["accuracy"]],
        )
        pairs = []
        for true_label in range(n_classes):
            for pred_label in range(n_classes):
                count = int(matrix[true_label, pred_label])
                if true_label != pred_label and count > 0:
                    pairs.append((count, true_label, pred_label))
        pairs.sort(reverse=True)
        print("Частые путаницы, истинная тема -> предсказанная, число:")
        for count, true_label, pred_label in pairs[:5]:
            print(names[true_label], "->", names[pred_label], count)
        baseline_matrix = matrix.copy()
        baseline_loss = list(history.history["loss"])
        baseline_train_acc = list(history.history["accuracy"])

    table_units.append(units)
    table_acc.append(float(acc))
    table_precision.append(float(precision))
    table_recall.append(float(recall))
    table_f1.append(float(f1))
    table_specificity.append(float(specificity))
    table_auc.append(float(auc_weighted))
    table_auc_micro.append(float(auc_micro))

print()
print("Базовая модель и десять изменений. AUC weighted — взвешенный one-vs-rest.")
print("Нейронов  Accuracy  Precision  Recall  F-мера  Специф.  AUC weighted  AUC micro")
for i in range(len(table_units)):
    print(
        table_units[i],
        round(table_acc[i], 4),
        round(table_precision[i], 4),
        round(table_recall[i], 4),
        round(table_f1[i], 4),
        round(table_specificity[i], 4),
        round(table_auc[i], 4),
        round(table_auc_micro[i], 4),
    )

fig, ax = plt.subplots(figsize=(8, 6))
image = ax.imshow(baseline_matrix, cmap="Blues")
ax.set_xlabel("Предсказанная тема")
ax.set_ylabel("Истинная тема")
ax.set_title("Матрица ошибок, LSTM 64")
fig.colorbar(image, ax=ax)
fig.tight_layout()
confusion_path = os.path.join("figures", "confusion.png")
fig.savefig(confusion_path, dpi=150)
plt.close(fig)

fpr, tpr, roc_auc_micro = roc_by_width[baseline_units]

fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(fpr, tpr, label="micro-average, AUC " + str(round(float(roc_auc_micro), 4)))
ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="случайный классификатор")
ax.set_xlabel("FPR")
ax.set_ylabel("TPR")
ax.set_title("ROC, LSTM 64")
ax.legend(loc="lower right")
fig.tight_layout()
roc_path = os.path.join("figures", "roc.png")
fig.savefig(roc_path, dpi=150)
plt.close(fig)
print("AUC micro:", round(float(roc_auc_micro), 4))

fig, ax = plt.subplots(figsize=(8, 6))
for units in comparison_units:
    fpr, tpr, area = roc_by_width[units]
    ax.plot(fpr, tpr, label=f"{units}: {area:.3f}")
ax.plot([0, 1], [0, 1], linestyle="--", color="gray", alpha=0.5)
ax.set(xlabel="FPR", ylabel="TPR", title="Micro-ROC для десяти изменённых моделей")
ax.legend(title="Нейроны: AUC micro", loc="lower right", ncol=2)
fig.tight_layout()
roc_experiments_path = os.path.join("figures", "roc_experiments.png")
fig.savefig(roc_experiments_path, dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(table_units, table_acc, marker="o", label="Accuracy")
ax.plot(table_units, table_precision, marker="o", label="Precision")
ax.plot(table_units, table_recall, marker="o", label="Recall")
ax.plot(table_units, table_f1, marker="o", label="F-мера")
ax.plot(table_units, table_specificity, marker="o", label="Специфичность")
ax.plot(table_units, table_auc, marker="o", label="AUC")
ax.set_xlabel("Число нейронов LSTM")
ax.set_ylabel("Значение метрики")
ax.set_title("Зависимость метрик от ширины LSTM")
ax.set_xticks(table_units)
ax.legend()
fig.tight_layout()
metrics_path = os.path.join("figures", "metrics.png")
fig.savefig(metrics_path, dpi=150)
plt.close(fig)

print("Сохранено:", scheme_path)
print("Сохранено:", confusion_path)
print("Сохранено:", roc_path)
print("Сохранено:", roc_experiments_path)
print("Сохранено:", metrics_path)
print("Потери базовой модели по эпохам:", [round(float(v), 4) for v in baseline_loss])
print(
    "Accuracy обучения базовой модели по эпохам:",
    [round(float(v), 4) for v in baseline_train_acc],
)
