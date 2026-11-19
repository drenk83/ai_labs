"""Просмотр набора Iris: сводка и примеры строк."""

from sklearn.datasets import load_iris

iris = load_iris()
X = iris.data
y = iris.target
names = iris.target_names

print("Набор: Iris plants")
print("Размерность:", X.shape)
print("Признаки:", list(iris.feature_names))
label_names = []
for name in names:
    label_names.append(str(name))
print("Метки:", label_names)
print()

print("Объектов по классам:")
for class_id in range(len(names)):
    count = 0
    for label in y:
        if label == class_id:
            count += 1
    print(names[class_id], count)

print()
print("Примеры, по два объекта каждого класса:")
print("id  sepal_len  sepal_wid  petal_len  petal_wid  label")
for class_id in range(len(names)):
    shown = 0
    for i in range(len(y)):
        if y[i] != class_id:
            continue
        row = X[i]
        print(i, row[0], row[1], row[2], row[3], names[class_id])
        shown += 1
        if shown == 2:
            break
