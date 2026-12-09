Министерство науки и высшего образования Российской Федерации

Санкт-Петербургский политехнический университет Петра Великого

Институт компьютерных наук и кибербезопасности

Высшая школа кибербезопасности

# ОТЧЁТ ПО ЛАБОРАТОРНОЙ РАБОТЕ № 2

«Искусственные нейронные сети. Оценка качества вычислительных моделей интеллекта»

по дисциплине «Основы искусственного интеллекта»

Выполнил студент гр. 5131001/30501 Чупров Е. А.

Проверил ассистент Михайлова А. А.

Санкт-Петербург

2026

## Содержание

1 Формулировка задания

2 Теоретические сведения

2.1 Нейрон и сеть LSTM

2.2 Метрики качества

3 Результаты работы

3.1 Набор данных

3.2 Конфигурация сети

3.3 Начальные метрики

3.4 Десять опытов

4 Выводы

Контрольные вопросы

Приложение А. Листинг просмотра набора

Приложение Б. Листинг сети LSTM

## 1 Формулировка задания

Цель работы — знакомство с ассоциативным выводом на знаниях с помощью нейросетевых моделей, приобретение навыков построения и эксплуатации искусственных нейросетей и оценки качества моделей интеллекта.

Номер в списке 22. В приложении 2 шесть вариантов: 22 = 6 × 3 + 4, остаток 4, поэтому вариант 4. Сеть — LSTM, набор — Reuters.

1. Описать LSTM формально и графически, назвать преимущества и недостатки.
2. Описать набор: состав, признаки, метки, размерность, баланс классов.
3. Построить сеть на этом наборе.
4. Снять Accuracy, Precision, Recall, F-меру, специфичность, ROC и AUC.
5. Изменить гиперпараметр и повторить оценку на десяти опытах. Построить диаграмму зависимости метрик от этого гиперпараметра.

Меняется только число нейронов LSTM. Базовая ширина 64 задана заранее и входит в те же десять точек.

## 2 Теоретические сведения

### 2.1 Нейрон и сеть LSTM

Искусственный нейрон считает функцию активации от взвешенной суммы входов:

y = f(w · x + b).

Веса w и смещение b подбираются обучением. Вид f и число нейронов задаются до обучения, это гиперпараметры.

LSTM — рекуррентный слой для последовательности. На каждом слове у ячейки есть память c и три вентиля. Все три — сигмоиды от текущего слова и прошлого скрытого состояния. Вентиль забывания решает, какую часть старой памяти оставить. Входной вентиль решает, какую долю нового кандидата записать. Кандидат считается через tanh. Выходной вентиль решает, какую часть обновлённой памяти отдать наружу как скрытое состояние. Скрытое состояние тоже проходит через tanh.

Пусть `xₜ` — эмбеддинг слова, `hₜ₋₁` — прошлое скрытое состояние, `cₜ₋₁` — прошлая память, а `zₜ = [hₜ₋₁, xₜ]`. На каждом шаге ячейка вычисляет:

- Вентиль забывания `fₜ = σ(Wf zₜ + bf)`.
- Входной вентиль `iₜ = σ(Wi zₜ + bi)`.
- Кандидат в память `gₜ = tanh(Wg zₜ + bg)`.
- Выходной вентиль `oₜ = σ(Wo zₜ + bo)`.
- Память `cₜ = fₜ ⊙ cₜ₋₁ + iₜ ⊙ gₜ` и скрытое состояние `hₜ = oₜ ⊙ tanh(cₜ)`.

Здесь `σ` — сигмоида, `⊙` — покомпонентное умножение. Вероятности 46 тем вычисляет `softmax(Wy hₜ + by)` по последнему скрытому состоянию, полученному для текста.

Память позволяет донести слово из начала фразы до её конца. Обычный полносвязный слой по мешку слов этого не делает: ему всё равно, стояло слово раньше или позже.

В базовой сети четыре блока. Номера слов длины 120 попадают в Embedding и становятся векторами размера 32. Один слой LSTM на 64 нейрона читает эти векторы слева направо. Его последнее состояние идёт в полносвязный слой на 46 выходов. Softmax превращает выходы в вероятности тем, сумма по темам равна единице. Ответ — тема с наибольшей вероятностью.

![Схема базовой сети](figures/scheme.png)

**Рисунок 1 — Схема базовой сети**

Преимущество такой схемы в том, что порядок слов сохраняется, а длина текста может быть разной: короткий текст дополняется нулями, длинный обрезается. Недостаток в цене длинной последовательности и в том, что при малом числе эпох широкая ячейка не успевает выучить свои веса. Отдельные эмбеддинги с чужого корпуса здесь не подключались. Редкие темы в Reuters представлены десятками текстов, и слой легко смещается к двум крупным темам.

Функция ReLU, max(0, x), в этой сети не используется. У вентилей сигмоида, у кандидата и у выхода LSTM — tanh, у последнего слоя — softmax.

### 2.2 Метрики качества

Для одной темы четыре числа читаются так. TP — тексты этой темы, названные ею. TN — чужие тексты, названные чужими. FP — чужие тексты, названные этой темой. FN — тексты этой темы, названные иначе.

Accuracy = (TP + TN) / (TP + TN + FP + FN). На всей задаче это доля верных меток.

Precision = TP / (TP + FP). Recall = TP / (TP + FN). F-мера = 2 · Precision · Recall / (Precision + Recall). Специфичность = TN / (TN + FP).

Классов 46, поэтому формулы считаются по очереди для каждой темы: она положительная, остальные отрицательные. Затем берётся среднее с весом, равным числу текстов темы. У каждого текста одна верная тема, поэтому взвешенный Recall совпадает с Accuracy. Precision так не совпадает.

ROC строится по паре TPR и FPR. TPR равен Recall. FPR = FP / (FP + TN). На рисунке одна кривая micro-average: все пары «текст–тема» складываются в два длинных списка, и по ним считается одна площадь AUC. Отдельно печатаются взвешенный и macro AUC по схеме «одна тема против остальных». Случайный классификатор даёт AUC 0.5. Площадь 1 означает, что ошибки нет.

Специфичность при 46 темах легко оказывается высокой. У редкой темы почти вся выборка отрицательная. Если сеть почти никогда не называет эту тему, TN велико, даже когда саму тему сеть не находит. Поэтому рядом с ней обязательны Accuracy и F-мера.

## 3 Результаты работы

Эксперименты выполнены на CPU с Python 3.11.16, TensorFlow CPU 2.21.0, Keras 3.15.1 и scikit-learn 1.9.1.

### 3.1 Набор данных

Набор keras.datasets.reuters — 11 228 новостных сообщений, размеченных по 46 темам. Признак текста — последовательность целых номеров слов. Метка — номер темы от 0 до 45.

Код 0 дополняет длину и словом не является. Код 1 отмечает начало текста. Код 2 стоит вместо слова, которого нет среди 5000 самых частых. Словарь обрезан до этих 5000. Настоящие слова нумеруются с 3.

Разбиение оставлено библиотечным: test_split = 0.2, seed = 113. Обучение — 8982 текста, тест — 2246. Метрики ниже сняты только с теста.

Длины по всем 11 228 текстам: минимум 2, медиана 95, среднее 145.96, максимум 2376. Длиннее 120 слов 4123 текста. В сеть такой текст входит без начала: обрезка и дополнение стоят спереди, поэтому последнее состояние LSTM видит конец сообщения, а не хвост из нулей. Нули при этом пропускаются, mask_zero включён.

Классы неравны. Две темы занимают больше половины набора. Числа ниже — по всем 11 228 текстам, в том порядке, как их печатает программа.

| Номер | Тема | Объектов | Доля |
| ---: | --- | ---: | ---: |
| 3 | earn | 3972 | 0.3538 |
| 4 | acq | 2423 | 0.2158 |
| 19 | money-fx | 682 | 0.0607 |
| 16 | crude | 543 | 0.0484 |
| 1 | grain | 537 | 0.0478 |
| 11 | trade | 473 | 0.0421 |
| 20 | interest | 339 | 0.0302 |
| 13 | ship | 209 | 0.0186 |
| 8 | money-supply | 177 | 0.0158 |
| 10 | sugar | 154 | 0.0137 |
| 21 | gnp | 127 | 0.0113 |
| 9 | coffee | 126 | 0.0112 |
| 25 | gold | 123 | 0.011 |
| 2 | veg-oil | 94 | 0.0084 |
| 18 | cpi | 86 | 0.0077 |
| 24 | oilseed | 81 | 0.0072 |
| 0 | cocoa | 67 | 0.006 |
| 12 | reserves | 62 | 0.0055 |
| 6 | copper | 62 | 0.0055 |
| 36 | bop | 60 | 0.0053 |
| 28 | livestock | 58 | 0.0052 |
| 34 | jobs | 57 | 0.0051 |
| 30 | ipi | 57 | 0.0051 |
| 23 | alum | 53 | 0.0047 |
| 31 | iron-steel | 52 | 0.0046 |
| 17 | nat-gas | 51 | 0.0045 |
| 40 | dlr | 46 | 0.0041 |
| 32 | rubber | 42 | 0.0037 |
| 41 | gas | 38 | 0.0034 |
| 26 | tin | 32 | 0.0029 |
| 39 | pet-chem | 29 | 0.0026 |
| 15 | carcass | 29 | 0.0026 |
| 14 | cotton | 28 | 0.0025 |
| 43 | wpi | 27 | 0.0024 |
| 29 | retail | 23 | 0.002 |
| 38 | orange | 22 | 0.002 |
| 22 | meal-feed | 22 | 0.002 |
| 5 | wheat | 22 | 0.002 |
| 37 | zinc | 21 | 0.0019 |
| 45 | lead | 19 | 0.0017 |
| 27 | strategic-metal | 19 | 0.0017 |
| 7 | housing | 19 | 0.0017 |
| 44 | hog | 17 | 0.0015 |
| 42 | silver | 16 | 0.0014 |
| 35 | lei | 16 | 0.0014 |
| 33 | heat | 16 | 0.0014 |

В обучении тема earn встречается 3159 раз. Если на каждом тестовом тексте отвечать earn, Accuracy равна 0.362. С этой цифры начинается сравнение с сетью.

Первый обучающий текст имеет длину 87 и метку 3 earn. После служебного start два слова заменены на oov: их не было в словаре из 5000. Дальше читается сообщение про прибыль на акцию и покупку компании.

### 3.2 Конфигурация сети

Базовая сеть описана в разделе 2.1. Её гиперпараметры:

| Гиперпараметр | Значение |
| --- | --- |
| Словарь | 5000 слов |
| Длина входа | 120, дополнение и обрезка с начала |
| Embedding | 32, нулевой номер пропускается |
| LSTM | 64 нейрона, выход tanh, вентили sigmoid |
| Выход | 46 нейронов, softmax |
| Потеря | sparse_categorical_crossentropy |
| Оптимизатор | Adam, скорость обучения 0.001 |
| Пакет | 128 |
| Эпохи | 4, без ранней остановки |
| Зерно начальных весов | 22 |

Потеря разреженная: метка хранится одним целым, а не вектором из 46 чисел. Зерно сбрасывается перед базовым запуском и перед каждым из десяти изменённых запусков. Разбиение набора остаётся одинаковым для всех опытов.

Обучаемые параметры для ширины 64 программа печатает таблицей summary.

| Слой | Параметры |
| --- | ---: |
| Embedding | 160 000 |
| LSTM | 24 832 |
| Dense | 2 990 |
| Всего | 187 822 |

Embedding — это таблица 5000 × 32. У LSTM четыре группы параметров для трёх вентилей и кандидата состояния. В каждой группе 64 × (32 + 64 + 1) параметров, всего 24 832. Последний слой содержит 64 × 46 весов и 46 смещений.

### 3.3 Начальные метрики

Постоянный ответ самой частой темой даёт на тесте Accuracy 0.362. Сеть ширины 64 после четырёх эпох:

| Метрика | Значение |
| --- | ---: |
| Accuracy | 0.5312 |
| Precision, взвешенная | 0.4351 |
| Recall, взвешенная | 0.5312 |
| F-мера, взвешенная | 0.4540 |
| Специфичность, взвешенная | 0.9007 |
| AUC weighted | 0.8620 |
| AUC macro | 0.7752 |
| AUC micro | 0.9338 |

Recall совпал с Accuracy. Это следствие взвешивания по одной метке на текст, а не отдельный успех полноты. Precision ниже Accuracy: среди текстов, которые сеть назвала некоторой темой, чужих больше, чем хотелось бы.

Потери обучения по эпохам составили 2.7422, 2.2983, 2.2766 и 1.9678. Accuracy обучения выросла с 0.3466 до 0.4998. Значения за эпоху считаются по пакетам в процессе обновления весов, тогда как тестовая Accuracy получена у модели после обучения. Для подбора числа эпох нужна отдельная валидационная выборка.

Специфичность 0.9007 отчасти объясняется большим числом отрицательных примеров в каждой схеме «одна тема против остальных». Самые частые путаницы — `earn` → `acq` (126), `crude` → `acq` (72), `money-fx` → `acq` (55), `grain` → `money-fx` (52) и `grain` → `acq` (50).

![Матрица ошибок базовой сети](figures/confusion.png)

**Рисунок 2 — Матрица ошибок базовой сети**

![ROC базовой сети](figures/roc.png)

**Рисунок 3 — ROC базовой сети**

ROC-кривая лежит выше диагонали. Micro AUC 0.9338 оценивает ранжирование всех пар «текст–тема» вместе. Взвешенный AUC 0.8620 усредняет отдельные площади по темам. Accuracy 0.5312 оценивает другой результат — как часто самой вероятной оказывается верная тема.

### 3.4 Десять опытов

Во всех опытах совпадают словарь, длина, размер Embedding, активации, Adam, пакет и число эпох. Меняется ширина LSTM. Строка 64 — базовая модель, остальные десять строк — изменения. Для каждой модели измерен взвешенный AUC по схеме «одна тема против остальных» и построена кривая micro-ROC.

| Нейронов | Accuracy | Precision | Recall | F-мера | Специфичность | AUC weighted | AUC micro |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 0.362 | 0.131 | 0.362 | 0.1924 | 0.638 | 0.7452 | 0.9055 |
| 16 | 0.508 | 0.4096 | 0.508 | 0.4199 | 0.8643 | 0.8368 | 0.9224 |
| 24 | 0.5102 | 0.41 | 0.5102 | 0.4212 | 0.8649 | 0.8578 | 0.9255 |
| 32 | 0.4996 | 0.3844 | 0.4996 | 0.4063 | 0.8545 | 0.8329 | 0.9232 |
| 40 | 0.5062 | 0.3992 | 0.5062 | 0.4161 | 0.8608 | 0.8161 | 0.9217 |
| 48 | 0.5027 | 0.3473 | 0.5027 | 0.3991 | 0.8404 | 0.8476 | 0.9271 |
| 56 | 0.5129 | 0.3665 | 0.5129 | 0.4109 | 0.8505 | 0.8403 | 0.9277 |
| **64 (база)** | 0.5312 | 0.4351 | 0.5312 | 0.454 | 0.9007 | 0.862 | 0.9338 |
| 80 | 0.5156 | 0.3723 | 0.5156 | 0.4143 | 0.8533 | 0.8064 | 0.9244 |
| 96 | 0.4537 | 0.4921 | 0.4537 | 0.447 | 0.9485 | 0.827 | 0.9251 |
| 128 | 0.5187 | 0.4601 | 0.5187 | 0.4708 | 0.9316 | 0.847 | 0.929 |

![Зависимость метрик от ширины LSTM](figures/metrics.png)

**Рисунок 4 — Зависимость метрик от ширины LSTM**

![Micro-ROC для десяти изменённых моделей](figures/roc_experiments.png)

**Рисунок 5 — Кривые micro-ROC для десяти изменённых моделей**

Ширина 8 по Accuracy равна постоянному ответу 0.362. Precision 0.131 и F-мера 0.1924 показывают, что отличий между темами почти нет. Специфичность здесь ниже, чем у остальных точек, 0.638: ответы собраны в earn, и у этой темы много ложных срабатываний.

При четырёх эпохах максимальные Accuracy (0.5312) и взвешенный AUC (0.8620) получены у 64 нейронов, а максимальная взвешенная F-мера (0.4708) — у 128. Результат меняется немонотонно, и выбор ширины зависит от метрики. Здесь все ширины сравнивались на одном тестовом наборе. Для выбора архитектуры для новых данных потребовалась бы отдельная валидация.

На рисунке 4 линии Accuracy и Recall совпадают, зелёная нарисована поверх синей. Специфичность и AUC держатся около 0.8–0.9 у всех ширин, кроме 8.

## 4 Выводы

По варианту 4 построена сеть LSTM для 46 тем сообщений Reuters. Вход — номера 5000 самых частых слов, длина 120, Embedding размера 32, один рекуррентный слой и softmax. У базовой ширины 64 обучается 187 822 параметра.

На тесте эта сеть даёт Accuracy 0.5312 против 0.362 у постоянного ответа темой `earn`. Взвешенная F-мера составила 0.4540, взвешенный AUC — 0.8620, micro AUC — 0.9338. За четыре эпохи потеря обучения снизилась с 2.7422 до 1.9678.

Среди базовой модели и десяти изменённых конфигураций наибольшая Accuracy получилась при 64 нейронах, а F-мера достигла максимума при 128. При 8 нейронах Accuracy совпала с постоянным ответом самой частой темой.

## Контрольные вопросы

1. Какую математическую функцию реализует искусственный нейрон?

Нейрон считает y = f(w · x + b): взвешенная сумма входов плюс смещение, затем функция активации. В построенной LSTM вентили — такие нейроны с сигмоидой, кандидат в память и скрытое состояние проходят через tanh, последний слой — через softmax.

2. Что входит в состав гиперпараметров ИНС?

Гиперпараметры задаются до обучения и сами не подбираются градиентом. Здесь это размер словаря 5000, длина текста 120, размер Embedding 32, число нейронов LSTM, активации tanh и sigmoid, вид оптимизатора Adam и его скорость 0.001, размер пакета 128, число эпох 4. Обучаемые параметры — 187 822 чисел в таблицах Embedding, LSTM и Dense.

3. Математически опишите формулу функции активации ReLU.

ReLU(x) = max(0, x). Отрицательный вход обнуляется, положительный проходит как есть. В этой сети ReLU нет: вентили используют сигмоиду, выход LSTM — tanh, классификатор — softmax.

4. Что такое эпоха обучения? Как число эпох сказывается на точности ИНС?

Эпоха — один проход по всей обучающей выборке, здесь по 8982 текстам. При слишком коротком обучении сеть может не успеть освоить закономерности, а при слишком долгом — начать подгоняться к обучающим данным. У ширины 64 за четыре эпохи потеря снизилась с 2.7422 до 1.9678. Для оценки дальнейшего обучения нужно следить за качеством на валидации.

5. Чем матрица ошибок мультиклассификатора отличается от матрицы ошибок бинарного классификатора?

Бинарная матрица имеет размер 2×2: TP, FP, FN и TN. Матрица этой работы имеет размер 46×46. Строка — истинная тема, столбец — предсказанная, на диагонали верные ответы. Четыре бинарных числа для метрик собираются отдельно по каждой теме: она считается положительной, остальные отрицательными. Затем берётся взвешенное среднее.

## Приложение А

Листинг программы просмотра набора, файл explore_dataset.py.

```python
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
```

## Приложение Б

Листинг сети LSTM, файл lstm.py.

```python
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
```
