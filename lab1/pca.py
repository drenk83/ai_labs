"""Снижение размерности Iris до двух главных компонент."""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

iris = load_iris()
X = iris.data
y = iris.target

names = []
for name in iris.target_names:
    names.append(str(name))

print("Признаки:", list(iris.feature_names))
print("Метки:", names)
print("Размерность:", X.shape)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=2)
components = pca.fit_transform(X_scaled)

print("Доля дисперсии, компонента 1:", round(pca.explained_variance_ratio_[0], 4))
print("Доля дисперсии, компонента 2:", round(pca.explained_variance_ratio_[1], 4))
print("Суммарно:", round(pca.explained_variance_ratio_.sum(), 4))
print("Веса признаков. Строка — компонента, столбец — признак:")
print(pca.components_)

colors = ["#4C78A8", "#F58518", "#54A24B"]
plt.figure(figsize=(8, 6))
for class_id in range(len(names)):
    xs = []
    ys = []
    for i in range(len(y)):
        if y[i] == class_id:
            xs.append(components[i, 0])
            ys.append(components[i, 1])
    plt.scatter(xs, ys, c=colors[class_id], edgecolors="black", label=names[class_id])

plt.xlabel("Главная компонента 1")
plt.ylabel("Главная компонента 2")
plt.title("Метод главных компонент для набора Iris")
plt.legend()
plt.tight_layout()

folder = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(folder, exist_ok=True)
path = os.path.join(folder, "pca.png")
plt.savefig(path, dpi=150)
plt.close()
print("Сохранено:", path)
