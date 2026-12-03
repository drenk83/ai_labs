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

Память позволяет донести слово из начала фразы до её конца. Обычный полносвязный слой по мешку слов этого не делает: ему всё равно, стояло слово раньше или позже.

В базовой сети четыре блока. Номера слов длины 120 попадают в Embedding и становятся векторами размера 32. Один слой LSTM на 64 нейрона читает эти векторы слева направо. Его последнее состояние идёт в полносвязный слой на 46 выходов. Softmax превращает выходы в вероятности тем, сумма по темам равна единице. Ответ — тема с наибольшей вероятностью.

**Рисунок 1 — Схема базовой сети**

> Как снять. Откройте каталог lab2. Выполните python3 lstm.py. Откройте figures/scheme.png и вставьте весь рисунок: четыре блока «Индексы слов», «Embedding 32», «LSTM 64», «Dense 46, softmax». Строку терминала Сохранено: не захватывайте. Этот абзац после вставки рисунка удалите.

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

### 3.1 Набор данных

Набор keras.datasets.reuters — 11 228 новостных сообщений, размеченных по 46 темам. Признак текста — последовательность целых номеров слов. Метка — номер темы от 0 до 45.

Код 0 дополняет длину и словом не является. Код 1 отмечает начало текста. Код 2 стоит вместо слова, которого нет среди 5000 самых частых. Словарь обрезан до этих 5000. Настоящие слова нумеруются с 3.

Разбиение оставлено библиотечным: test_split = 0.2, seed = 113. Обучение — 8982 текста, тест — 2246. Метрики ниже сняты только с теста.

**Рисунок 2 — Размер набора и длины текстов**

> Как снять. Из каталога lab2 выполните python3 explore_dataset.py. В кадр возьмите блок от строки «Признак: номер слова в тексте» до строки «Длиннее 120 : 4123 из 11228» включительно. Строки предупреждений TensorFlow в начале не захватывайте. Этот абзац после вставки рисунка удалите.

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

**Рисунок 3 — Пример расшифрованного сообщения**

> Как снять. В том же выводе python3 explore_dataset.py возьмите нижний блок: «Пример, длина:», «Метка:» и строку первых 40 слов. Этот абзац после вставки рисунка удалите.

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

Потеря разреженная: метка хранится одним целым, а не вектором из 46 чисел. Зерно ставится заново перед каждой из десяти ширин, чтобы начальные веса не зависели от предыдущего опыта. Разбиение набора не пересобирается.

Обучаемые параметры для ширины 64 программа печатает таблицей summary.

| Слой | Параметры |
| --- | ---: |
| Embedding | 160 000 |
| LSTM | 24 832 |
| Dense | 2 990 |
| Всего | 187 822 |

Embedding — это таблица 5000 × 32. У LSTM четыре вентиля, у каждого матрица на вход 32, на своё состояние 64 и одно смещение: 4 × 64 × (32 + 64 + 1) = 24 832. Последний слой — 64 × 46 весов и 46 смещений.

**Рисунок 4 — Состав базовой сети и её метрики**

> Как снять. В выводе python3 lstm.py найдите блок «Опыт 7 из 10 , нейронов 64». Возьмите таблицу summary, четыре эпохи, строки Accuracy, Precision, Recall, F-мера, Специфичность, AUC weighted, AUC macro, потери по эпохам и пять строк путаниц. Предупреждения TensorFlow и строку Сохранено: не захватывайте. Этот абзац после вставки рисунка удалите.

### 3.3 Начальные метрики

Постоянный ответ самой частой темой даёт на тесте Accuracy 0.362. Сеть ширины 64 после четырёх эпох:

| Метрика | Значение |
| --- | ---: |
| Accuracy | 0.4826 |
| Precision, взвешенная | 0.4086 |
| Recall, взвешенная | 0.4826 |
| F-мера, взвешенная | 0.4021 |
| Специфичность, взвешенная | 0.8581 |
| AUC weighted | 0.8121 |
| AUC macro | 0.7222 |
| AUC micro | 0.9208 |

Recall совпал с Accuracy. Это следствие взвешивания по одной метке на текст, а не отдельный успех полноты. Precision ниже Accuracy: среди текстов, которые сеть назвала некоторой темой, чужих больше, чем хотелось бы.

Потери обучения по эпохам: 2.7422, 2.2983, 2.1533, 2.0989. Accuracy обучения: 0.3466, 0.3913, 0.4764, 0.4783. На четвёртой эпохе потеря ещё снижается, а точность обучения почти равна тестовой 0.4826. Переобучения нет. Четырёх проходов по выборке мало.

Специфичность 0.8581 не означает, что редкие темы находятся. На матрице ошибок масса ответов собрана в двух столбцах, earn и acq. Пять самых частых ошибок — все в сторону acq: earn 193, money-fx 130, grain 103, crude 95, trade 82.

**Рисунок 5 — Матрица ошибок базовой сети**

> Как снять. Откройте figures/confusion.png. Оси «Истинная тема» и «Предсказанная тема», шкала справа до 600. Вставьте весь файл. Этот абзац после вставки рисунка удалите.

**Рисунок 6 — ROC базовой сети**

> Как снять. Откройте figures/roc.png. На рисунке кривая micro-average с подписью AUC 0.9208 и серый пунктир случайного классификатора. Вставьте весь файл. Этот абзац после вставки рисунка удалите.

Кривая лежит выше диагонали и загибается к левому верхнему углу. Площадь 0.9208 больше взвешенного AUC 0.8121: micro-average складывает все пары в одну кучу, и крупные темы увеличивают площадь. Жёсткий ответ по максимуму вероятности при этом верен только в 0.4826 случаев. Вероятности упорядочены лучше, чем бросок монеты, но порог argmax ещё режет их грубо.

### 3.4 Десять опытов

Во всех опытах совпадают словарь, длина, размер Embedding, активации, Adam, пакет и число эпох. Меняется одно число — ширина LSTM. Базовая модель занимает строку 64 и второй раз не учится. AUC в таблице взвешенный, one-vs-rest.

| Нейронов | Accuracy | Precision | Recall | F-мера | Специфичность | AUC |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 0.362 | 0.131 | 0.362 | 0.1924 | 0.638 | 0.7452 |
| 16 | 0.5334 | 0.4262 | 0.5334 | 0.4476 | 0.8837 | 0.8725 |
| 24 | 0.4902 | 0.4087 | 0.4902 | 0.4073 | 0.8599 | 0.8189 |
| 32 | 0.5325 | 0.3711 | 0.5325 | 0.4206 | 0.8548 | 0.8518 |
| 40 | 0.4715 | 0.3319 | 0.4715 | 0.3792 | 0.8297 | 0.8458 |
| 48 | 0.4813 | 0.4084 | 0.4813 | 0.4011 | 0.8578 | 0.7812 |
| 64 | 0.4826 | 0.4086 | 0.4826 | 0.4021 | 0.8581 | 0.8121 |
| 80 | 0.512 | 0.4091 | 0.512 | 0.4219 | 0.8649 | 0.7995 |
| 96 | 0.5107 | 0.3944 | 0.5107 | 0.4184 | 0.8604 | 0.8294 |
| 128 | 0.5053 | 0.3752 | 0.5053 | 0.4103 | 0.8529 | 0.8249 |

**Рисунок 7 — Таблица десяти опытов**

> Как снять. В конце вывода python3 lstm.py возьмите строку «Итог десяти опытов» и десять строк чисел под заголовком «Нейронов Accuracy Precision Recall F-мера Специф. AUC». Строки Сохранено: не захватывайте. Этот абзац после вставки рисунка удалите.

**Рисунок 8 — Зависимость метрик от ширины LSTM**

> Как снять. Откройте figures/metrics.png. По горизонтали число нейронов от 8 до 128, по вертикали шесть метрик. Вставьте весь файл вместе с легендой. Этот абзац после вставки рисунка удалите.

Ширина 8 по Accuracy равна постоянному ответу 0.362. Precision 0.131 и F-мера 0.1924 показывают, что отличий между темами почти нет. Специфичность здесь ниже, чем у остальных точек, 0.638: ответы собраны в earn, и у этой темы много ложных срабатываний.

Лучшая точка при четырёх эпохах — 16 нейронов: Accuracy 0.5334, F-мера 0.4476, AUC 0.8725. Дальше рост не монотонный. У ширины 32 Accuracy ещё 0.5325, у 40 и 48 она падает ниже 0.49, у 80–128 возвращается к 0.50–0.51. У базовых 64 нейронов потеря к четвёртой эпохе всё ещё около 2.1. Весов больше, чем у ширины 16, а проходов по выборке столько же, поэтому широкая сеть просто не доучилась. Отсюда нельзя сделать вывод, что 16 нейронов — лучшая архитектура при любом обучении. Вывод уже: при фиксированных четырёх эпохах узкая ячейка успевает больше.

На рисунке 8 линии Accuracy и Recall совпадают, зелёная нарисована поверх синей. Специфичность и AUC держатся около 0.8–0.9 у всех ширин, кроме 8.

## 4 Выводы

По варианту 4 построена сеть LSTM для 46 тем сообщений Reuters. Вход — номера 5000 самых частых слов, длина 120, Embedding размера 32, один рекуррентный слой и softmax. У базовой ширины 64 обучается 187 822 параметра.

На тесте эта сеть даёт Accuracy 0.4826 против 0.362 у постоянного ответа темой earn. F-мера 0.4021, взвешенный AUC 0.8121, площадь micro-average ROC 0.9208. Потеря за четыре эпохи снижается с 2.7422 до 2.0989 и на полку не выходит. Ошибки собираются в темах earn и acq: это больше половины набора.

Десять ширин от 8 до 128 при тех же четырёх эпохах не дают монотонного роста качества. Ширина 8 не лучше постоянного ответа по Accuracy. Наибольшая Accuracy в этой серии — 0.5334 при 16 нейронах. Более широкие слои за четыре эпохи не доучиваются.

## Контрольные вопросы

1. Какую математическую функцию реализует искусственный нейрон?

Нейрон считает y = f(w · x + b): взвешенная сумма входов плюс смещение, затем функция активации. В построенной LSTM вентили — такие нейроны с сигмоидой, кандидат в память и скрытое состояние проходят через tanh, последний слой — через softmax.

2. Что входит в состав гиперпараметров ИНС?

Гиперпараметры задаются до обучения и сами не подбираются градиентом. Здесь это размер словаря 5000, длина текста 120, размер Embedding 32, число нейронов LSTM, активации tanh и sigmoid, вид оптимизатора Adam и его скорость 0.001, размер пакета 128, число эпох 4. Обучаемые параметры — 187 822 чисел в таблицах Embedding, LSTM и Dense.

3. Математически опишите формулу функции активации ReLU.

ReLU(x) = max(0, x). Отрицательный вход обнуляется, положительный проходит как есть. В этой сети ReLU нет: вентили используют сигмоиду, выход LSTM — tanh, классификатор — softmax.

4. Что такое эпоха обучения? Как число эпох сказывается на точности ИНС?

Эпоха — один проход по всей обучающей выборке, здесь по 8982 текстам. Малое число эпох оставляет сеть недоученной. Большое число позволяет запомнить обучающие тексты, и тестовая точность перестаёт расти. У ширины 64 четыре эпохи снизили потерю с 2.7422 до 2.0989, точность обучения выросла с 0.3466 до 0.4783 и почти совпала с тестовой 0.4826. Потеря ещё падала, так что запас эпох не выбран.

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
units_list = [8, 16, 24, 32, 40, 48, 64, 80, 96, 128]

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

baseline_matrix = None
baseline_proba = None
baseline_loss = None
baseline_train_acc = None

for index, units in enumerate(units_list):
    print()
    print("Опыт", index + 1, "из", len(units_list), ", нейронов", units, flush=True)

    # Одинаковый начальный разброс весов у каждой ширины.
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

    if units == 64:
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

    present = np.unique(y_test)
    auc_weighted = roc_auc_score(
        y_test,
        proba[:, present],
        multi_class="ovr",
        average="weighted",
        labels=present,
    )
    auc_macro = roc_auc_score(
        y_test,
        proba[:, present],
        multi_class="ovr",
        average="macro",
        labels=present,
    )

    print("Accuracy:", round(float(acc), 4))
    print("Precision:", round(float(precision), 4))
    print("Recall:", round(float(recall), 4))
    print("F-мера:", round(float(f1), 4))
    print("Специфичность:", round(float(specificity), 4))
    print("AUC weighted:", round(float(auc_weighted), 4))
    print("AUC macro:", round(float(auc_macro), 4))

    if units == 64:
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
        baseline_proba = proba.copy()
        baseline_loss = list(history.history["loss"])
        baseline_train_acc = list(history.history["accuracy"])

    table_units.append(units)
    table_acc.append(float(acc))
    table_precision.append(float(precision))
    table_recall.append(float(recall))
    table_f1.append(float(f1))
    table_specificity.append(float(specificity))
    table_auc.append(float(auc_weighted))

print()
print("Итог десяти опытов. AUC — взвешенный one-vs-rest.")
print("Нейронов  Accuracy  Precision  Recall  F-мера  Специф.  AUC")
for i in range(len(table_units)):
    print(
        table_units[i],
        round(table_acc[i], 4),
        round(table_precision[i], 4),
        round(table_recall[i], 4),
        round(table_f1[i], 4),
        round(table_specificity[i], 4),
        round(table_auc[i], 4),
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

y_bin = label_binarize(y_test, classes=list(range(n_classes)))
fpr, tpr, _ = roc_curve(y_bin.ravel(), baseline_proba.ravel())
roc_auc_micro = auc(fpr, tpr)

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
print("Сохранено:", metrics_path)
print("Потери базовой модели по эпохам:", [round(float(v), 4) for v in baseline_loss])
print(
    "Accuracy обучения базовой модели по эпохам:",
    [round(float(v), 4) for v in baseline_train_acc],
)
```
