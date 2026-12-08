"""Классификатор Iris: логистическая регрессия."""
import os

import matplotlib

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

iris = load_iris()
X = iris.data
y = iris.target

names = []
for name in iris.target_names:
    names.append(str(name))

print("Признаки:", list(iris.feature_names))
print("Метки:", names)
print("Размерность:", X.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=109, stratify=y
)
print("Обучающая выборка:", len(y_train))
print("Тестовая выборка:", len(y_test))

# 1. Базовая модель, без масштабирования
model = LogisticRegression(C=1.0, max_iter=1000)
model.fit(X_train, y_train)
pred = model.predict(X_test)
print()
print("1. Базовая модель, C=1, без масштабирования")
print("Accuracy:", round(accuracy_score(y_test, pred), 4))
print("Матрица ошибок:")
print(confusion_matrix(y_test, pred))
print("Коэффициенты (строка — класс, столбец — признак):")
print(model.coef_)
print("Свободные члены:", model.intercept_)

# 2. Те же данные, но признаки приведены к одному масштабу
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LogisticRegression(C=1.0, max_iter=1000)
model.fit(X_train_scaled, y_train)
pred = model.predict(X_test_scaled)
print()
print("2. StandardScaler + C=1")
print("Accuracy:", round(accuracy_score(y_test, pred), 4))
print("Матрица ошибок:")
print(confusion_matrix(y_test, pred))

# 3. C подбираем только по обучающей выборке
print()
print("3. Подбор C, 5 блоков на обучающей выборке")
best_c = None
best_score = -1
for c in [0.01, 0.1, 1.0, 10.0, 100.0]:
    model = LogisticRegression(C=c, max_iter=1000)
    scores = cross_val_score(model, X_train_scaled, y_train, cv=5)
    mean_score = scores.mean()
    print("C =", c, " CV Accuracy =", round(mean_score, 4))
    if mean_score > best_score:
        best_score = mean_score
        best_c = c

model = LogisticRegression(C=best_c, max_iter=1000)
model.fit(X_train_scaled, y_train)
pred = model.predict(X_test_scaled)
print("Выбрано C =", best_c)
print("Accuracy на тесте:", round(accuracy_score(y_test, pred), 4))
print("Матрица ошибок:")
print(confusion_matrix(y_test, pred))

# 4. Квадраты и произведения исходных признаков
poly = PolynomialFeatures(degree=2, include_bias=False)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)
poly_scaler = StandardScaler()
X_train_poly = poly_scaler.fit_transform(X_train_poly)
X_test_poly = poly_scaler.transform(X_test_poly)

model = LogisticRegression(C=1.0, max_iter=1000)
model.fit(X_train_poly, y_train)
pred = model.predict(X_test_poly)
print()
print("4. Полиномы степени 2 + StandardScaler, C=1")
print("Accuracy:", round(accuracy_score(y_test, pred), 4))
print("Матрица ошибок:")
print(confusion_matrix(y_test, pred))

