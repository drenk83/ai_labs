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
