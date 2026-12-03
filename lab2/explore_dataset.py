"""Набор Reuters: размер, длины текстов, баланс тем."""

import numpy as np
import keras

num_words = 5000
maxlen = 120

(x_train, y_train), (x_test, y_test) = keras.datasets.reuters.load_data(
    num_words=num_words, test_split=0.2, seed=113
)
y_train = np.array(y_train)
y_test = np.array(y_test)

if hasattr(keras.datasets.reuters, "get_label_names"):
    names = list(keras.datasets.reuters.get_label_names())
else:
    names = []
    for label in range(46):
        names.append(str(label))

print("Признак: номер слова в тексте")
print("0 — дополнение длины, 1 — начало, 2 — редкое слово, с 3 — слова словаря")
print("Словарь, слов:", num_words)
print("Тем:", len(names))
print("Обучающая выборка:", len(y_train))
print("Тестовая выборка:", len(y_test))
print("Всего:", len(y_train) + len(y_test))

lengths = []
for text in x_train:
    lengths.append(len(text))
for text in x_test:
    lengths.append(len(text))
lengths = np.array(lengths)

print("Длина, минимум:", int(lengths.min()))
print("Длина, медиана:", float(np.median(lengths)))
print("Длина, среднее:", round(float(lengths.mean()), 2))
print("Длина, максимум:", int(lengths.max()))
longer = int((lengths > maxlen).sum())
print("Длиннее", maxlen, ":", longer, "из", len(lengths))

y_all = np.concatenate([y_train, y_test])
rows = []
for label in range(len(names)):
    count = int((y_all == label).sum())
    rows.append((count, label))
rows.sort(reverse=True)

print()
print("Тема, объектов, доля. Сначала самые крупные классы.")
for count, label in rows:
    share = count / len(y_all)
    print(label, names[label], count, round(share, 4))

word_index = keras.datasets.reuters.get_word_index()
reverse = {}
for word, index in word_index.items():
    reverse[index + 3] = word
reverse[0] = "pad"
reverse[1] = "start"
reverse[2] = "oov"

sample = x_train[0]
words = []
for index in sample[:40]:
    words.append(reverse.get(index, "?"))

print()
print("Пример, длина:", len(sample))
print("Метка:", int(y_train[0]), names[int(y_train[0])])
print("Первые 40 слов:")
print(" ".join(words))
