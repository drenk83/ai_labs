import math
import os
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

if not os.path.exists("input.csv"):
    print("Сначала запусти: python3 fuzzy_system.py")
    raise SystemExit(1)

df_full = pd.read_csv("input.csv")
names = ["очень низкий", "низкий", "средний", "высокий", "очень высокий"]
X = df_full[["detection", "awareness", "value"]].to_numpy(dtype=float)
labels_true = list(df_full["label"])
n = len(X)
k = 5
m = 1.7
max_iter = 100

print("Строк:", n)
print("Признаки: detection, awareness, value")
print("Классы:")
for name in names:
    print(name, labels_true.count(name))


def centers_from(membership):
    # центр = сумма (u^m * точка) / сумма (u^m)
    centers = np.zeros((k, 3))
    for j in range(k):
        denom = 0.0
        for i in range(n):
            weight = membership[i, j] ** m
            denom += weight
            for d in range(3):
                centers[j, d] += weight * X[i, d]
        if denom == 0:
            continue
        for d in range(3):
            centers[j, d] = centers[j, d] / denom
    return centers


def membership_from(centers):
    power = 2.0 / (m - 1.0)
    membership = np.zeros((n, k))
    for i in range(n):
        dist = []
        for j in range(k):
            dist.append(math.sqrt(float(np.sum((X[i] - centers[j]) ** 2))))
        if 0 in dist:
            coincident = np.asarray(dist) == 0
            membership[i, coincident] = 1 / coincident.sum()
            continue
        for j in range(k):
            total = 0.0
            for c in range(k):
                total += (dist[j] / dist[c]) ** power
            membership[i, j] = 1.0 / total
    return membership


def cluster_ids(membership):
    ids = []
    for i in range(n):
        ids.append(int(np.argmax(membership[i])))
    return ids


def accuracy(ids):
    counts = np.zeros((len(names), k), dtype=int)
    class_indices = {name: index for index, name in enumerate(names)}
    for label, cluster in zip(labels_true, ids, strict=True):
        counts[class_indices[label], cluster] += 1

    classes, clusters = linear_sum_assignment(counts, maximize=True)
    matching = [-1] * len(names)
    for label, cluster in zip(classes, clusters, strict=True):
        if counts[label, cluster] > 0:
            matching[label] = int(cluster)
    return counts[classes, clusters].sum() / n, matching


def run(start):
    centers = np.array(start, dtype=float)
    for _ in range(max_iter):
        centers = centers_from(membership_from(centers))
    return cluster_ids(membership_from(centers)), centers


def show(title, start, extra=""):
    print()
    print(title)
    if extra:
        print(extra)
    print("Стартовые центры:")
    for row in np.round(np.array(start, dtype=float), 2):
        print(row.tolist())
    ids, centers = run(start)
    acc, majors = accuracy(ids)
    sizes = [ids.count(j) for j in range(k)]
    print("Точность:", round(acc, 4), "(" + str(round(acc * n)) + " из " + str(n) + ")")
    print("Кластер класса:", majors)
    print("Размеры кластеров:", sizes)
    print("Итоговые центры:")
    for row in np.round(centers, 2):
        print(row.tolist())
    return ids, centers


# 1. Все центры в одной точке. Расстояния равны, кластеры не расходятся.
zeros = []
for j in range(k):
    zeros.append([0.0, 0.0, 0.0])
show("1. Центры в нуле", zeros)

# 2. Чуть разнесённые центры около нуля.
np.random.seed(22)
mean = [0.0, 0.0, 0.0]
cov = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
gauss = []
for j in range(k):
    gauss.append(list(np.random.multivariate_normal(mean, cov)))
show("2. Центры из нормального распределения", gauss)

# 3. Пять случайных строк набора. Этот запуск рисуем.
random.seed(22)
picked = random.sample(range(n), k)
from_rows = []
picked_ids = []
for index in picked:
    from_rows.append(list(X[index]))
    picked_ids.append(int(df_full.iloc[index]["id"]))
ids, centers = show("3. Центры — случайные строки набора", from_rows, "id выбранных строк: " + str(picked_ids))

colors = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#B279A2"]
xs = X[:, 0]
ys = X[:, 2]
os.makedirs("figures", exist_ok=True)


plt.figure(figsize=(8, 6))
for j in range(k):
    px = []
    py = []
    for i in range(n):
        if ids[i] == j:
            px.append(xs[i])
            py.append(ys[i])
    plt.scatter(px, py, c=colors[j], label="кластер " + str(j), s=36)
plt.scatter(centers[:, 0], centers[:, 2], c="black", marker="X", s=120, label="центры", zorder=3)
plt.xlabel("Эффективность выявления кибератак")
plt.ylabel("Ценность информационных ресурсов")
plt.title("Кластеры C-средних")
plt.grid(True, alpha=0.4)
plt.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
plt.tight_layout()
path = os.path.join("figures", "clusters.png")
plt.savefig(path, dpi=150, bbox_inches="tight")
plt.close()
print("Сохранено:", path)

plt.figure(figsize=(8, 6))
for t in range(5):
    px = []
    py = []
    for i in range(n):
        if labels_true[i] == names[t]:
            px.append(xs[i])
            py.append(ys[i])
    plt.scatter(px, py, c=colors[t], label=names[t], s=36)
plt.xlabel("Эффективность выявления кибератак")
plt.ylabel("Ценность информационных ресурсов")
plt.title("Классы набора")
plt.grid(True, alpha=0.4)
plt.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
plt.tight_layout()
path = os.path.join("figures", "labels.png")
plt.savefig(path, dpi=150, bbox_inches="tight")
plt.close()
print("Сохранено:", path)
