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
