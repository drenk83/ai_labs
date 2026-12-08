Министерство науки и высшего образования Российской Федерации

Санкт-Петербургский политехнический университет Петра Великого

Институт компьютерных наук и кибербезопасности

Высшая школа кибербезопасности

# ОТЧЁТ ПО ЛАБОРАТОРНОЙ РАБОТЕ № 4

«Природоподобный интеллект»

по дисциплине «Основы искусственного интеллекта»

Выполнил студент гр. 5131001/30501 Чупров Е. А.

Проверяющий ассистент Михайлова А. А.

Санкт-Петербург, 2026

## 1 Формулировка задания

По приложению 4 методички в работе восемь вариантов. Остаток от деления номера в списке 22 на 8 равен 6. Вариант 6 — уменьшение времени отклика за счёт оптимизации размещения файлов распределённой системы муравьиным алгоритмом. Мощность пространства вариантов — 200.

## 2 Модель распределённой системы

В модели три файла, десять серверов и две группы пользователей A и B. Каждый файл размещается в единственном экземпляре на одном из своих допустимых серверов. В модель включены сетевые задержки, интенсивность запросов и рост времени обслуживания при совместном размещении файлов. Все числа заданы для учебного эксперимента.

| Файл | Запросов в секунду при обычной нагрузке | Доля группы A | Допустимые серверы |
| --- | ---: | ---: | --- |
| F1 | 42 | 0.78 | S1, S2, S3, S7 |
| F2 | 28 | 0.30 | S1, S2, S4, S5, S6 |
| F3 | 20 | 0.54 | S1–S10 |

Множество размещений — декартово произведение списков допустимых серверов. Его мощность равна 4 × 5 × 10 = 200. Исходное размещение — все файлы на S1.

| Сервер | Задержка A, мс | Задержка B, мс | Базовое обслуживание, мс | Опорная нагрузка, запросов/с |
| --- | ---: | ---: | ---: | ---: |
| S1 | 6 | 13 | 1.3 | 36 |
| S2 | 10 | 6 | 1.4 | 29 |
| S3 | 4 | 30 | 1.1 | 26 |
| S4 | 14 | 12 | 1.1 | 65 |
| S5 | 24 | 3 | 1.2 | 22 |
| S6 | 11 | 10 | 1.8 | 62 |
| S7 | 9 | 18 | 1.2 | 52 |
| S8 | 22 | 11 | 1.0 | 41 |
| S9 | 12 | 16 | 2.0 | 68 |
| S10 | 25 | 8 | 1.3 | 48 |

Пусть `xᵢ` — сервер файла `i`, `λᵢ` — интенсивность запросов к этому файлу, `pᵢ` — доля группы A. Для сервера `j` обозначим сетевые задержки как `aⱼ` и `bⱼ`, базовое время обслуживания как `sⱼ`, опорную нагрузку как `cⱼ`. Сетевая задержка файла на этом сервере равна `dᵢⱼ = pᵢ · aⱼ + (1 − pᵢ) · bⱼ`. Нагрузка `Lⱼ` — сумма `λᵢ` для файлов на сервере `j`.

Среднее время отклика в миллисекундах вычисляется так.

$$
R(x)=\frac{\sum_i \lambda_i \left[d_{i,x_i} + s_{x_i}\left(1+\left(L_{x_i}/c_{x_i}\right)^2\right)\right]}{\sum_i \lambda_i}.
$$

Цель — найти допустимое размещение с минимальным `R(x)`. Опорная нагрузка задаёт масштаб квадратичного роста задержки. Это параметр модели, а все 200 размещений допустимы даже при высоких нагрузках. При обычной нагрузке суммарно приходит 90 запросов в секунду. При высокой все интенсивности умножаются на 2.2, до 198 запросов в секунду.

## 3 Муравьиный алгоритм

Один муравей последовательно выбирает по одному серверу для каждого файла. Как и в муравьиной системе, выбор зависит от накопленного феромона `τᵢⱼ` и локальной эвристики `ηᵢⱼ`. В этом опыте `ηᵢⱼ = 1 / (dᵢⱼ + sⱼ)`, то есть предпочтение задают сеть и обслуживание одного запроса без совместной нагрузки. Реальная оценка `R(x)` учитывает всю нагрузку. [Dorigo, Maniezzo, Colorni, Ant System](https://doi.org/10.1109/3477.484436).

$$
P(x_i=j)=\frac{\tau_{ij}\eta_{ij}^{\beta}}{\sum_{k \in A_i} \tau_{ik}\eta_{ik}^{\beta}}, \qquad j\in A_i.
$$

`Aᵢ` — множество разрешённых серверов. Начальный феромон равен 1, его показатель степени фиксирован и равен 1. При `β = 0` локальная эвристика даёт одинаковый вес всем серверам. После каждой итерации феромон умножается на `1 − ρ` с нижней границей 0.05. Для выбранных пар «файл–сервер» лучшего решения текущей итерации прибавляется `R(x₀) / R(xbest)`, где `x₀` — исходное размещение. Алгоритм запоминает лучшее решение за все 12 итераций.

```mermaid
flowchart TD
    A[Задать ограничения и начальный феромон] --> B[Каждый муравей выбирает серверы для всех файлов]
    B --> C[Посчитать среднее время отклика каждого размещения]
    C --> D[Запомнить лучшее решение за все итерации]
    D --> E[Испарить феромон и усилить пары лучшего решения итерации]
    E --> F{Выполнено 12 итераций?}
    F -->|Нет| B
    F -->|Да| G[Вернуть лучшее размещение]
```

Преимущества алгоритма — он строит допустимые размещения сразу и переносит удачные пары «файл–сервер» между итерациями. Ограничения — качество зависит от настроек и генератора случайных чисел, а сильное усиление одного решения сокращает исследование альтернатив. На небольшом пространстве полный перебор даёт гарантированный минимум и служит проверкой эвристического поиска.

## 4 Эксперимент и результаты

Перебор всех 200 размещений выполнен отдельно от муравьиного поиска. Проверено 36 комбинаций гиперпараметров при каждой нагрузке. Число муравьёв за итерацию менялось от 2 до 20 (`2, 5, 10, 20`), `β` принимал значения `0, 1, 3`, `ρ` — `0.15, 0.40, 0.70`. Для каждой комбинации выполнено 20 запусков с одинаковым набором начальных зёрен `22–41`. Всего выполнено 1440 поисков.

Качество определялось средним временем отклика, средним отклонением от точного минимума и числом попаданий в этот минимум. Время алгоритма — медиана времени поиска по 20 запускам. Оно измерялось `perf_counter` и не включает перебор, построение рисунков или запись результатов.

| Нагрузка | Исходный отклик, мс | Точный минимум, мс | Размещение F1, F2, F3 |
| --- | ---: | ---: | --- |
| Обычная | 18.3837 | 10.8165 | S1, S2, S6 |
| Высокая | 49.5837 | 14.5387 | S7, S6, S1 |

| Нагрузка | Муравьёв | β | ρ | Средний отклик, мс | Отклонение, % | Попаданий из 20 | Медиана поиска, мс |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Обычная | 2 | 0 | 0.15 | 11.4621 | 5.968 | 0 | 0.123 |
| Обычная | 10 | 3 | 0.15 | 10.9056 | 0.824 | 14 | 0.433 |
| Обычная | **20** | **3** | **0.15** | **10.8304** | **0.129** | **19** | **0.818** |
| Высокая | 2 | 0 | 0.15 | 15.4129 | 6.013 | 1 | 0.117 |
| Высокая | 20 | 0 | 0.70 | 14.5585 | 0.136 | 17 | 0.832 |
| Высокая | **20** | **0** | **0.15** | **14.5387** | **0.000** | **20** | **0.826** |
| Высокая | **20** | **1** | **0.15** | **14.5387** | **0.000** | **20** | **0.845** |
| Высокая | 20 | 3 | 0.15 | 14.5585 | 0.136 | 18 | 0.822 |

Полные результаты 72 конфигураций приведены в [results.csv](results.csv).

![Отклонение от минимума и время поиска при обычной нагрузке](figures/normal.png)

**Рисунок 1 — Влияние настроек при обычной нагрузке**

![Отклонение от минимума и время поиска при высокой нагрузке](figures/high.png)

**Рисунок 2 — Влияние настроек при высокой нагрузке**

При увеличении колонии с 2 до 20 муравьёв время поиска выросло примерно с 0.12 до 0.8 мс. На каждой итерации оценивается больше кандидатов. При обычной нагрузке наилучший средний отклик среди проверенных настроек дали 20 муравьёв, `β = 3`, `ρ = 0.15`. При высокой нагрузке с 20 муравьями и `ρ = 0.15` конфигурации `β = 0` и `β = 1` одинаково часто достигали точного минимума, по 20 раз из 20. Медианное время в записанном запуске было 0.826 и 0.845 мс соответственно. Этот небольшой разрыв может меняться при повторении. При фиксированных 20 муравьях и `β = 0` повышение `ρ` до 0.70 уменьшило число попаданий в минимум с 20 до 17.

## 5 Выводы

Муравьиный алгоритм нашёл точное размещение в 19 из 20 запусков лучшей конфигурации при обычной нагрузке и во всех 20 при высокой. Точные минимумы ниже исходного отклика примерно на 41.2% и 70.7% соответственно. Проценты характеризуют заданную модель распределённой системы. Для другой нагрузки или другого набора задержек настройки следует оценивать заново.

## Контрольные вопросы

1. **Что такое оптимизационная задача?** Это поиск минимума или максимума целевой функции среди допустимых решений. Приближение зависит от точности модели и входных данных, структуры пространства и бюджета поиска. Для 200 размещений полного перебора достаточно, чтобы проверить минимум вычислительной модели.
2. **Как работает имитация отжига?** Поиск хранит один текущий маршрут. Перестановка, улучшающая критерий, принимается. Ухудшение на величину `Δ > 0` принимается с вероятностью `exp(−Δ/T)`. Температуру `T` уменьшают, поэтому поздние шаги реже ухудшают маршрут. Для TSP важно выбрать соседство маршрутов и темп охлаждения. Генетический алгоритм хранит популяцию и совмещает участки маршрутов, но требует скрещивания, сохраняющего корректную перестановку городов.
3. **Какие есть другие роевые алгоритмы?** В алгоритме пчелиной колонии рабочие пчёлы и наблюдатели уточняют найденные решения, а разведчики заменяют исчерпанные источники. В алгоритме светлячков агенты тянутся к более качественным соседям, а притяжение ослабевает с расстоянием. Оба метода естественно представляют непрерывные параметры без графа дискретных переходов. Пчелиная колония подходит для численной настройки многомерной модели, а светлячки — для поиска нескольких локальных оптимумов на многомодальной функции. Для сравнения качества с муравьиным алгоритмом нужен эксперимент на одной задаче. [Karaboga и Basturk](https://doi.org/10.1016/j.asoc.2007.05.007), [Yang](https://arxiv.org/abs/1003.1466).
4. **Как останавливают генетический алгоритм?** По заданному числу поколений, достижению целевого качества, исчерпанию бюджета или отсутствию улучшений несколько поколений подряд. В стохастическом поиске отсутствие улучшений не доказывает глобальный оптимум.
5. **Каковы недостатки генетического алгоритма на TSP?** Обычное скрещивание может повторить или потерять город, а однородная популяция может рано сойтись к длинному маршруту. Используют операторы для перестановок, мутации вроде инверсии отрезка, контроль разнообразия и локальное улучшение 2-opt.

## Приложение А. Листинг программы

```python
"""Размещение файлов с минимальным средним временем отклика."""

import csv
import math
import random
from dataclasses import astuple, dataclass
from itertools import product
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass(frozen=True)
class Server:
    delay_a: float
    delay_b: float
    service_ms: float
    reference_load: float


@dataclass(frozen=True)
class File:
    requests: float
    share_a: float
    allowed: tuple[int, ...]


@dataclass(frozen=True)
class Settings:
    ants: int
    beta: int
    evaporation: float


@dataclass(frozen=True)
class Result:
    settings: Settings
    mean_response_ms: float
    mean_gap_pct: float
    optimum_hits: int
    median_runtime_ms: float


# Индекс 0 соответствует серверу S1. Задержки заданы в миллисекундах.
SERVERS = (
    Server(6, 13, 1.3, 36), Server(10, 6, 1.4, 29),
    Server(4, 30, 1.1, 26), Server(14, 12, 1.1, 65),
    Server(24, 3, 1.2, 22), Server(11, 10, 1.8, 62),
    Server(9, 18, 1.2, 52), Server(22, 11, 1.0, 41),
    Server(12, 16, 2.0, 68), Server(25, 8, 1.3, 48),
)
FILES = (
    File(42, 0.78, (0, 1, 2, 6)),
    File(28, 0.30, (0, 1, 3, 4, 5)),
    File(20, 0.54, tuple(range(len(SERVERS)))),
)
ALLOWED = tuple(file.allowed for file in FILES)
NETWORK_MS = tuple(
    tuple(file.share_a * server.delay_a + (1 - file.share_a) * server.delay_b for server in SERVERS)
    for file in FILES
)
INITIAL_PLACEMENT = (0, 0, 0)
ANTS = (2, 5, 10, 20)
BETAS = (0, 1, 3)
EVAPORATIONS = (0.15, 0.40, 0.70)
ITERATIONS = 12
SEEDS = range(22, 42)
SCENARIOS = (
    ("Обычная нагрузка", "normal", 1.0),
    ("Высокая нагрузка", "high", 2.2),
)


def mean_response(placement, load_multiplier):
    requests = [file.requests * load_multiplier for file in FILES]
    load = [0.0] * len(SERVERS)
    for server_index, request_rate in zip(placement, requests, strict=True):
        load[server_index] += request_rate

    total_delay = 0.0
    for file_index, server_index in enumerate(placement):
        server = SERVERS[server_index]
        saturation = load[server_index] / server.reference_load
        service = server.service_ms * (1 + saturation ** 2)
        total_delay += requests[file_index] * (NETWORK_MS[file_index][server_index] + service)
    return total_delay / sum(requests)


def ant_colony(settings, load_multiplier, seed):
    rng = random.Random(seed)
    heuristic = [
        [
            (1 / (NETWORK_MS[index][server] + SERVERS[server].service_ms)) ** settings.beta
            for server in allowed
        ]
        for index, allowed in enumerate(ALLOWED)
    ]
    pheromone = [[1.0] * len(allowed) for allowed in ALLOWED]
    baseline = mean_response(INITIAL_PLACEMENT, load_multiplier)
    best_response = math.inf
    best_placement = None

    for _ in range(ITERATIONS):
        weights = [
            [trail * preference for trail, preference in zip(trails, preferences, strict=True)]
            for trails, preferences in zip(pheromone, heuristic, strict=True)
        ]
        iteration_response = math.inf
        iteration_choices = None
        for _ in range(settings.ants):
            choices = tuple(rng.choices(range(len(row)), weights=row)[0] for row in weights)
            placement = tuple(
                allowed[choice] for allowed, choice in zip(ALLOWED, choices, strict=True)
            )
            response = mean_response(placement, load_multiplier)
            if response < iteration_response:
                iteration_response, iteration_choices = response, choices
            if response < best_response:
                best_response, best_placement = response, placement

        deposit = baseline / iteration_response
        for trails, choice in zip(pheromone, iteration_choices, strict=True):
            for index in range(len(trails)):
                trails[index] = max(0.05, trails[index] * (1 - settings.evaporation))
            trails[choice] += deposit

    return best_placement, best_response


def experiment(load_multiplier, exact_response):
    results = []
    for values in product(ANTS, BETAS, EVAPORATIONS):
        settings = Settings(*values)
        responses = []
        runtimes = []
        for seed in SEEDS:
            start = perf_counter()
            _, response = ant_colony(settings, load_multiplier, seed)
            runtimes.append(1000 * (perf_counter() - start))
            responses.append(response)

        average = mean(responses)
        hits = sum(math.isclose(response, exact_response, rel_tol=1e-12) for response in responses)
        gap = 100 * (average / exact_response - 1)
        results.append(Result(settings, average, gap, hits, median(runtimes)))
    return results


def plot_results(results, scenario, output):
    fig, axes = plt.subplots(
        2, len(EVAPORATIONS), figsize=(11, 6),
        sharex=True, sharey="row", layout="constrained",
    )
    for column, evaporation in enumerate(EVAPORATIONS):
        quality, duration = axes[:, column]
        for beta in BETAS:
            series = [
                item for item in results
                if item.settings.beta == beta and item.settings.evaporation == evaporation
            ]
            quality.plot(ANTS, [item.mean_gap_pct for item in series], marker="o", label=f"β = {beta}")
            duration.plot(ANTS, [item.median_runtime_ms for item in series], marker="o")
        quality.set_title(f"Испарение ρ = {evaporation:g}")
        quality.grid(alpha=0.25)
        duration.grid(alpha=0.25)
        duration.set_xticks(ANTS)
        duration.set_xlabel("Муравьёв за итерацию")
    axes[0, 0].set_ylabel("Среднее отклонение от минимума, %")
    axes[1, 0].set_ylabel("Медианное время поиска, мс")
    axes[0, -1].legend()
    fig.suptitle(scenario)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main():
    output = Path(__file__).resolve().parent
    (output / "figures").mkdir(exist_ok=True)
    placements = list(product(*ALLOWED))
    print(f"Допустимых размещений: {len(placements)}")
    with (output / "results.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow((
            "scenario", "ants", "beta", "evaporation", "mean_response_ms",
            "mean_gap_pct", "optimum_hits", "median_runtime_ms",
        ))
        for label, name, load_multiplier in SCENARIOS:
            baseline = mean_response(INITIAL_PLACEMENT, load_multiplier)
            exact = min(placements, key=lambda placement: mean_response(placement, load_multiplier))
            exact_response = mean_response(exact, load_multiplier)
            results = experiment(load_multiplier, exact_response)
            best_mean = min(result.mean_response_ms for result in results)
            best_results = [
                result for result in results
                if math.isclose(result.mean_response_ms, best_mean, rel_tol=1e-12)
            ]
            most_hits = max(result.optimum_hits for result in best_results)
            servers = tuple(f"S{index + 1}" for index in exact)
            print(f"\n{label} (×{load_multiplier:g})")
            print(f"Исходное размещение: {baseline:.4f} мс")
            print(f"Точный минимум: {exact_response:.4f} мс, серверы {servers}")
            print(f"Лучший средний отклик: {best_mean:.4f} мс, попаданий {most_hits}/{len(SEEDS)}")
            for result in best_results:
                if result.optimum_hits == most_hits:
                    print(f"{result.settings}, медианное время поиска {result.median_runtime_ms:.3f} мс")
            for result in results:
                writer.writerow((
                    name, *astuple(result.settings), result.mean_response_ms,
                    result.mean_gap_pct, result.optimum_hits, result.median_runtime_ms,
                ))
            plot_results(results, label, output / "figures" / f"{name}.png")


if __name__ == "__main__":
    main()
```
