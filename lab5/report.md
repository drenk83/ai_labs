Министерство науки и высшего образования Российской Федерации

Санкт-Петербургский политехнический университет Петра Великого

Институт компьютерных наук и кибербезопасности

Высшая школа кибербезопасности

# ОТЧЁТ ПО ЛАБОРАТОРНОЙ РАБОТЕ № 5

«Модели прогнозирования»

по дисциплине «Основы искусственного интеллекта»

Выполнил студент гр. 5131001/30501 Чупров Е. А.

Проверяющий ассистент Михайлова А. А.

Санкт-Петербург, 2026

## 1 Формулировка задания

В приложении 5 методички шесть вариантов. Остаток от деления номера в списке 22 на 6 равен 4. Вариант 4 — прогнозирование трафика веб-приложений моделью ARMA. Требуется подобрать параметры, оценить точность и визуализировать прогноз и зависимость ошибки от параметров.

## 2 Модель ARMA

ARMA объединяет авторегрессию по прошлым наблюдениям и скользящее среднее по прошлым ошибкам прогноза. Модель порядка `(p, q)` с постоянным средним описывается уравнением

$$
y_t = \mu + \sum_{i=1}^{p} \varphi_i(y_{t-i}-\mu)
    + \varepsilon_t + \sum_{j=1}^{q}\theta_j\varepsilon_{t-j}.
$$

Здесь `p` — число лагов ряда, `q` — число лагов ошибки, `μ` — средний уровень, а `εₜ` — новая случайная ошибка. На момент прогноза будущая ошибка неизвестна и в точечном прогнозе имеет нулевое ожидание. Коэффициенты `φ`, `θ` и константа оцениваются методом максимального правдоподобия. В `statsmodels` ARMA задаётся как `ARIMA(order=(p, 0, q))`, то есть без дифференцирования. [Документация ARIMA в statsmodels](https://www.statsmodels.org/stable/generated/statsmodels.tsa.arima.model.ARIMA.html).

Преимущества — интерпретируемые порядки, небольшое число параметров и возможность прогнозировать по одному числовому ряду. Модель предполагает стационарность и линейные зависимости. Сдвиги среднего, изменение разброса и разовые всплески могут заметно ухудшать прогноз. Без отдельного сезонного компонента или внешних переменных модель не объясняет календарные и событийные эффекты.

## 3 Набор данных и эксперимент

Использован один дневной ряд `T3` из набора Google Kaggle Web Traffic Time Series Forecasting. Источник — открытая копия Monash Time Series Forecasting Repository, версия 3. В этой копии страницы обозначены идентификаторами рядов. Файл [traffic.csv](traffic.csv) содержит 803 неизменённых значения `T3` и календарные даты. Архив опубликовали Rakshitha Godahewa, Christoph Bergmeir, Geoff Webb, Rob Hyndman и Pablo Montero-Manso. [Запись данных и лицензия CC BY 4.0](https://doi.org/10.5281/zenodo.4656080), [страница соревнования](https://www.kaggle.com/competitions/web-traffic-time-series-forecasting/data).

Выбран первый полный непостоянный ряд в порядке архива, для которого проверка на начальном обучающем участке при уровне 5% отвергла единичный корень по ADF и не отвергла стационарность по KPSS. Для `T3` статистика ADF равна −8.5914 (`p ≈ 7.27·10⁻¹⁴`), статистика KPSS равна 0.2104 (`p` не ниже табличной границы 0.10). Проверки относятся к выбранному обучающему периоду. Пропущенных дат и значений у ряда нет. Нулевые просмотры сохранены.

| Участок | Дни | Период | Назначение |
| --- | ---: | --- | --- |
| Обучение | 481 | 01.07.2015–23.10.2016 | Оценка параметров каждой ARMA |
| Валидация | 161 | 24.10.2016–02.04.2017 | Выбор `p` и `q` по RMSE |
| Тест | 161 | 03.04.2017–10.09.2017 | Проверка выбранных порядков |

Перебраны `p ∈ {1, 2, 3, 7}` и `q ∈ {1, 2, 3}`. Для каждой из 12 комбинаций строился прогноз на один и семь дней вперёд со скользящим началом. Сначала алгоритм прогнозировал по известной истории, потом получал очередное фактическое наблюдение. Это обновляло состояние модели без повторной оценки коэффициентов. Оба горизонта сравнивались на одних и тех же последних 155 датах каждого участка. Первые шесть дат исключены из метрик, чтобы семидневный прогноз начинался из доступной истории.

Для каждого горизонта выбрана пара `(p, q)` с минимальной RMSE на валидации. Затем модель этого порядка обучена заново на первых 642 днях. Порядки при оценке тестовых прогнозов не менялись. В качестве простых ориентиров использованы среднее первых 642 дней и значение того же дня недели из предыдущей недели. Среднее оценивалось до теста, а значение недельной давности известно в момент прогноза для обоих горизонтов.

## 4 Результаты

![RMSE на валидации при разных p и q для горизонтов 1 и 7 дней](figures/orders.png)

**Рисунок 1 — Влияние порядков AR и MA на валидационную RMSE**

Лучший вариант на один день — ARMA(1, 2) с RMSE 22.4804. На семь дней — ARMA(1, 1) с RMSE 16.7514. Разброс между порядками небольшой. На валидации был всплеск до 210 просмотров, а максимум теста составил 23. Поэтому значения ошибок этих двух периодов различаются, и результаты двух горизонтов следует сравнивать в пределах одного участка. Полная сетка приведена в [validation.csv](validation.csv).

| Прогноз на тесте | MAE | MSE | RMSE |
| --- | ---: | ---: | ---: |
| ARMA(1, 2), 1 день | 2.6555 | 13.5004 | 3.6743 |
| ARMA(1, 1), 7 дней | 2.8871 | 14.5452 | 3.8138 |
| Среднее истории | 2.8952 | 14.5807 | 3.8185 |
| Значение неделю назад | 3.6194 | 26.2903 | 5.1274 |

MAE и RMSE выражены в просмотрах за день, MSE — в квадрате этой единицы. Фактические значения и прогнозы по датам приведены в [forecasts.csv](forecasts.csv).

![Факт и прогноз веб-трафика на отложенном участке](figures/forecast.png)

**Рисунок 2 — Прогнозы на один и семь дней с фактическим рядом**

Однодневная модель заметнее реагирует на недавние изменения и даёт наименьшую тестовую RMSE. Она сглаживает всплески и иногда реагирует на них после наблюдения. Семидневный прогноз часто возвращается к среднему уровню. Его преимущество над постоянным средним на тесте составило около 0.005 просмотра по RMSE.

## 5 Выводы

Для ряда веб-трафика выполнен подбор порядков ARMA на отдельной валидации. На отложенном участке ARMA(1, 2) дала RMSE 3.6743 на горизонте одного дня, а ARMA(1, 1) — 3.8138 на горизонте семи дней. На этом ряду обе оценки лучше недельного ориентира с RMSE 5.1274. На семидневном горизонте постоянное среднее оказалось почти таким же точным, поэтому результат не даёт убедительного преимущества ARMA перед этим ориентиром для данного периода.

## Контрольные вопросы

1. **Из чего состоит временной ряд?** Часто выделяют тренд, сезонные колебания, более длинные циклы и нерегулярную составляющую. Тренд — длительное изменение среднего уровня. Сезонность повторяется с известным периодом, например семь дней.
2. **Как проверить стационарность?** У слабо стационарного ряда постоянны среднее и дисперсия, а ковариация зависит от лага. На графике ищут тренд и разрывы, сравнивают средние и разброс соседних окон и смотрят автокорреляцию. В тесте ADF нулевая гипотеза — единичный корень. В KPSS с константой нулевая гипотеза — стационарность вокруг постоянного уровня.
3. **Что такое авторегрессия?** AR(p) оценивает текущее значение как линейную комбинацию предыдущих `p` значений и случайной ошибки. Отдельную AR-модель можно оценить методом наименьших квадратов или методом Юла–Уокера. В выполненной работе коэффициенты AR и MA оцениваются совместно максимальным правдоподобием.
4. **Чем различаются метрики прогноза?** MAE усредняет абсолютные отклонения и легко интерпретируется. MSE сильнее штрафует крупные ошибки, потому что возводит их в квадрат. RMSE сохраняет этот штраф и возвращает единицы исходного ряда. MAE и RMSE зависят от масштаба ряда. Процентная MAPE неопределённа при нулевом факте, который встречается в выбранных данных.
5. **Как рассчитывается RMSE?** Для `n` проверяемых прогнозов берут квадратный корень из средней квадратичной ошибки.

$$
\mathrm{RMSE} = \sqrt{\frac{1}{n}\sum_{t=1}^{n}(y_t-\widehat{y}_t)^2}.
$$

## Приложение А. Листинг программы

```python
"""Прогноз дневных просмотров Wikipedia с помощью ARMA."""

import csv
import warnings
from dataclasses import astuple, dataclass
from itertools import product
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning, InterpolationWarning
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller, kpss

matplotlib.use("Agg")
import matplotlib.pyplot as plt


HORIZONS = (1, 7)
AR_ORDERS = (1, 2, 3, 7)
MA_ORDERS = (1, 2, 3)


@dataclass(frozen=True)
class Errors:
    mae: float
    mse: float
    rmse: float


def load_traffic(path):
    traffic = pd.read_csv(path, parse_dates=["date"]).set_index("date")["views"]
    traffic = traffic.sort_index().asfreq("D")
    if not np.isfinite(traffic).all() or (traffic < 0).any():
        raise ValueError("В ряду должны быть конечные неотрицательные просмотры без пропусков дней")
    return traffic.astype(float)


def stationarity(train):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InterpolationWarning)
        adf_stat, adf_p, *_ = adfuller(train, autolag="AIC")
        kpss_stat, kpss_p, *_ = kpss(train, regression="c", nlags="auto")
    print(f"ADF: статистика {adf_stat:.4f}, p = {adf_p:.4g}")
    print(f"KPSS: статистика {kpss_stat:.4f}, табличное p = {kpss_p:.3f}")


def fit_arma(traffic, order):
    p, q = order
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Non-stationary starting autoregressive parameters.*")
        warnings.filterwarnings("ignore", message="Non-invertible starting MA parameters.*")
        warnings.simplefilter("ignore", ConvergenceWarning)
        model = ARIMA(traffic, order=(p, 0, q), trend="c")
        fitted = model.fit(method_kwargs={"maxiter": 200})
    if not fitted.mle_retvals["converged"] or not np.isfinite(fitted.params).all():
        return None
    return fitted


def rolling_forecast(fitted, actual, horizons):
    forecasts = pd.DataFrame(index=actual.index, columns=horizons, dtype=float)
    for offset in range(len(actual)):
        available = min(len(actual) - offset, max(horizons))
        predicted = fitted.forecast(steps=available).to_numpy()
        for horizon in horizons:
            if horizon <= available:
                # Для горизонта h значение относится к дню offset + h - 1.
                forecasts.iloc[offset + horizon - 1, forecasts.columns.get_loc(horizon)] = max(
                    0.0, predicted[horizon - 1]
                )
        # Обновляем состояние после прогнозов, параметры модели остаются прежними.
        fitted = fitted.extend(actual.iloc[offset:offset + 1])
    return forecasts


def errors(expected, predicted):
    residuals = predicted.to_numpy() - expected.to_numpy()
    mse = np.mean(residuals ** 2)
    return Errors(float(np.mean(np.abs(residuals))), float(mse), float(np.sqrt(mse)))


def validate_orders(train, validation, destination):
    scores = {horizon: {} for horizon in HORIZONS}
    comparison_dates = validation.index[max(HORIZONS) - 1:]
    with destination.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("p", "q", "horizon", "mae", "mse", "rmse", "status"))
        for order in product(AR_ORDERS, MA_ORDERS):
            fitted = fit_arma(train, order)
            if fitted is None:
                for horizon in HORIZONS:
                    writer.writerow((*order, horizon, "", "", "", "not_converged"))
                continue

            predicted = rolling_forecast(fitted, validation, HORIZONS)
            for horizon in HORIZONS:
                score = errors(validation.loc[comparison_dates], predicted.loc[comparison_dates, horizon])
                writer.writerow((*order, horizon, *astuple(score), "ok"))
                scores[horizon][order] = score
    return scores


def plot_validation(scores, destination):
    fig, axes = plt.subplots(1, len(HORIZONS), figsize=(10, 4), layout="constrained")
    for ax, horizon in zip(axes, HORIZONS, strict=True):
        grid = np.full((len(AR_ORDERS), len(MA_ORDERS)), np.nan)
        for row, p in enumerate(AR_ORDERS):
            for column, q in enumerate(MA_ORDERS):
                if (p, q) in scores[horizon]:
                    grid[row, column] = scores[horizon][(p, q)].rmse
        image = ax.imshow(grid, cmap="Blues_r", aspect="auto")
        for row, column in np.ndindex(grid.shape):
            value = grid[row, column]
            if np.isfinite(value):
                color = "white" if image.norm(value) < 0.45 else "black"
                ax.text(column, row, f"{value:.3f}", color=color, ha="center", va="center")
            else:
                ax.text(column, row, "—", ha="center", va="center")
        ax.set(title=f"Горизонт {horizon} дн.", xlabel="Порядок MA, q", ylabel="Порядок AR, p")
        ax.set_xticks(range(len(MA_ORDERS)), MA_ORDERS)
        ax.set_yticks(range(len(AR_ORDERS)), AR_ORDERS)
        fig.colorbar(image, ax=ax, label="RMSE, просмотры")
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def plot_forecasts(history, predictions, orders, destination):
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    ax.plot(history.tail(35), color="0.55", label="История до теста")
    ax.plot(predictions["actual"], color="black", linewidth=1.2, label="Факт на тесте")
    for horizon in HORIZONS:
        p, q = orders[horizon]
        ax.plot(predictions[f"arma_{horizon}d"], label=f"ARMA({p}, {q}), {horizon} дн.", alpha=0.85)
    ax.set(ylabel="Просмотров в день", xlabel="Дата", title="Прогноз веб-трафика на отложенном участке")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def main():
    output = Path(__file__).resolve().parent
    (output / "figures").mkdir(exist_ok=True)
    series = load_traffic(output / "traffic.csv")
    train_end = 3 * len(series) // 5
    validation_end = 4 * len(series) // 5
    train = series.iloc[:train_end]
    validation = series.iloc[train_end:validation_end]
    test = series.iloc[validation_end:]
    for name, split in (("Обучение", train), ("Валидация", validation), ("Тест", test)):
        print(f"{name}: {len(split)} дней, {split.index[0].date()} — {split.index[-1].date()}")
    stationarity(train)

    scores = validate_orders(train, validation, output / "validation.csv")
    history = series.iloc[:validation_end]
    comparison_dates = test.index[max(HORIZONS) - 1:]
    predictions = pd.DataFrame({
        "actual": test,
        "mean_baseline": history.mean(),
        "weekly_naive": series.shift(7).reindex(test.index),
    })
    orders = {}
    for horizon in HORIZONS:
        order = min(scores[horizon], key=lambda item: (scores[horizon][item].rmse, sum(item), item))
        orders[horizon] = order
        model = fit_arma(history, order)
        if model is None:
            raise RuntimeError(f"ARMA{order} не сошлась после обучения на расширенном ряду")
        column = f"arma_{horizon}d"
        predictions[column] = rolling_forecast(model, test, (horizon,))[horizon]
        score = errors(test.loc[comparison_dates], predictions.loc[comparison_dates, column])
        print(f"{horizon} дн. ARMA{order}, RMSE валидации: {scores[horizon][order].rmse:.4f}")
        print(f"Тест: MAE {score.mae:.4f}, MSE {score.mse:.4f}, RMSE {score.rmse:.4f}")

    for label, column in (("Среднее истории", "mean_baseline"), ("Просмотры неделю назад", "weekly_naive")):
        baseline = errors(test.loc[comparison_dates], predictions.loc[comparison_dates, column])
        print(f"{label}: MAE {baseline.mae:.4f}, MSE {baseline.mse:.4f}, RMSE {baseline.rmse:.4f}")
    predictions.to_csv(output / "forecasts.csv", index_label="date", float_format="%.6f")
    plot_validation(scores, output / "figures/orders.png")
    plot_forecasts(history, predictions, orders, output / "figures/forecast.png")


if __name__ == "__main__":
    main()
```
