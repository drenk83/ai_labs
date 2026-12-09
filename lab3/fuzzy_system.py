import os
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
from skfuzzy.control.visualization import FuzzyVariableVisualizer

# Входы и выход. Треугольник: левый край, вершина, правый край.
detection = ctrl.Antecedent(np.arange(0, 101, 1), "detection")
awareness = ctrl.Antecedent(np.arange(0, 11, 1), "awareness")
value = ctrl.Antecedent(np.arange(0, 7, 1), "value")
risk = ctrl.Consequent(np.arange(0, 101, 1), "risk")

detection["низкая"] = fuzz.trimf(detection.universe, [0, 0, 50])
detection["средняя"] = fuzz.trimf(detection.universe, [0, 50, 100])
detection["высокая"] = fuzz.trimf(detection.universe, [50, 100, 100])

awareness["низкое"] = fuzz.trimf(awareness.universe, [0, 0, 3])
awareness["небольшое"] = fuzz.trimf(awareness.universe, [0, 3, 7])
awareness["достаточное"] = fuzz.trimf(awareness.universe, [3, 7, 10])
awareness["полное"] = fuzz.trimf(awareness.universe, [7, 10, 10])

value["низкая"] = fuzz.trimf(value.universe, [0, 0, 3])
value["средняя"] = fuzz.trimf(value.universe, [0, 3, 6])
value["высокая"] = fuzz.trimf(value.universe, [3, 6, 6])

risk["очень низкий"] = fuzz.trimf(risk.universe, [0, 0, 25])
risk["низкий"] = fuzz.trimf(risk.universe, [0, 25, 50])
risk["средний"] = fuzz.trimf(risk.universe, [25, 50, 75])
risk["высокий"] = fuzz.trimf(risk.universe, [50, 75, 100])
risk["очень высокий"] = fuzz.trimf(risk.universe, [75, 100, 100])

# Слабое выявление и ценные ресурсы повышают риск.
# Хорошее выявление и полное знание уязвимостей его снижают.
# «И» — это &, «ИЛИ» — это |.
informed = awareness["небольшое"] | awareness["достаточное"] | awareness["полное"]
effective = detection["средняя"] | detection["высокая"]
rules = [
    ctrl.Rule(
        detection["высокая"] & awareness["полное"] & value["низкая"],
        risk["очень низкий"],
        label="эффективность высокая И владение полное И ценность низкая → очень низкий",
    ),
    ctrl.Rule(
        detection["высокая"] & awareness["достаточное"] & value["низкая"],
        risk["низкий"],
        label="эффективность высокая И владение достаточное И ценность низкая → низкий",
    ),
    ctrl.Rule(
        detection["высокая"] & value["средняя"] & informed,
        risk["низкий"],
        label="эффективность высокая И ценность средняя И владение небольшое или выше → низкий",
    ),
    ctrl.Rule(
        detection["средняя"] & awareness["достаточное"] & value["средняя"],
        risk["средний"],
        label="эффективность средняя И владение достаточное И ценность средняя → средний",
    ),
    ctrl.Rule(
        detection["средняя"] & value["средняя"] & informed,
        risk["средний"],
        label="эффективность средняя И ценность средняя И владение небольшое или выше → средний",
    ),
    ctrl.Rule(
        detection["средняя"] & value["высокая"] & informed,
        risk["высокий"],
        label="эффективность средняя И ценность высокая И владение небольшое или выше → высокий",
    ),
    ctrl.Rule(
        awareness["небольшое"] & value["высокая"] & effective,
        risk["высокий"],
        label="эффективность средняя или высокая И владение небольшое И ценность высокая → высокий",
    ),
    ctrl.Rule(
        detection["низкая"] & value["высокая"],
        risk["очень высокий"],
        label="эффективность низкая И ценность высокая → очень высокий",
    ),
    ctrl.Rule(
        detection["низкая"] & awareness["низкое"] & value["высокая"],
        risk["очень высокий"],
        label="эффективность низкая И владение низкое И ценность высокая → очень высокий",
    ),
    ctrl.Rule(
        detection["низкая"] | awareness["низкое"],
        risk["очень высокий"],
        label="эффективность низкая ИЛИ владение низкое → очень высокий",
    ),
    ctrl.Rule(
        detection["средняя"]
        & value["низкая"]
        & informed,
        risk["низкий"],
        label="эффективность средняя И ценность низкая И владение небольшое или выше → низкий",
    ),
    ctrl.Rule(
        detection["высокая"] & awareness["небольшое"] & value["низкая"],
        risk["низкий"],
        label="эффективность высокая И владение небольшое И ценность низкая → низкий",
    ),
    ctrl.Rule(
        detection["высокая"]
        & value["высокая"]
        & (awareness["достаточное"] | awareness["полное"]),
        risk["средний"],
        label="эффективность высокая И ценность высокая И владение достаточное или полное → средний",
    ),
]

system = ctrl.ControlSystem(rules)
sim = ctrl.ControlSystemSimulation(system)

print("База правил:")
for index, rule in enumerate(rules, 1):
    print(str(index) + ". " + rule.label)


def term_at(crisp):
    best_name = None
    best_mu = -1.0
    for name in risk.terms:
        mu = fuzz.interp_membership(risk.universe, risk[name].mf, crisp)
        if mu > best_mu:
            best_mu = float(mu)
            best_name = name
    return best_name, best_mu


# Ожидаемый терм назначен по смыслу ситуации.
tests = [
    (100, 10, 0, "очень низкий"),
    (95, 10, 1, "очень низкий"),
    (90, 8, 1, "низкий"),
    (85, 7, 2, "низкий"),
    (50, 7, 3, "средний"),
    (60, 6, 3, "средний"),
    (35, 3, 5, "высокий"),
    (40, 2, 5, "высокий"),
    (10, 1, 6, "очень высокий"),
    (0, 0, 6, "очень высокий"),
]

print()
print("Проверка десяти ситуаций:")
correct = 0
for index, test in enumerate(tests, 1):
    detection_x, awareness_x, value_x, expected = test
    sim.input["detection"] = detection_x
    sim.input["awareness"] = awareness_x
    sim.input["value"] = value_x
    # Мамдани: принадлежности, min для И и max для ИЛИ,
    # срез треугольника, объединение срезов, центр тяжести.
    sim.compute()
    crisp = float(sim.output["risk"])
    got, mu = term_at(crisp)
    print()
    print(
        str(index) + ". эффективность =",
        detection_x,
        " владение =",
        awareness_x,
        " ценность =",
        value_x,
    )
    print("   Ожидание:", expected)
    print("   Риск:", round(crisp, 2), " терм:", got, " принадлежность:", round(mu, 2))
    if got == expected:
        correct += 1
        print("   Совпало: да")
    else:
        print("   Совпало: нет")
    if index == 1:
        print("   Срабатывание правил:")
        for number, rule in enumerate(rules, 1):
            weight = float(rule.aggregate_firing[sim])
            print("   " + str(number) + ".", round(weight, 2))

print()
print("Совпало:", correct, "из", len(tests))
print("Доля совпадений:", round(correct / len(tests), 4))

# Набор для кластеризации: 5 классов по 30, коридоры соседних классов пересекаются.
bands = [
    ("очень низкий", 70, 100, 7, 10, 0, 2),
    ("низкий", 50, 85, 5, 9, 1, 3),
    ("средний", 30, 70, 3, 7, 2, 4),
    ("высокий", 10, 45, 1, 5, 3, 5),
    ("очень высокий", 0, 30, 0, 3, 4, 6),
]

random.seed(22)
rows = []
row_id = 1
for name, d0, d1, a0, a1, v0, v1 in bands:
    for i in range(30):
        rows.append((row_id, random.randint(d0, d1), random.randint(a0, a1), random.randint(v0, v1), name))
        row_id += 1

with open("input.csv", "w", encoding="utf-8") as f:
    f.write("id,detection,awareness,value,label\n")
    for row in rows:
        line = str(row[0]) + "," + str(row[1]) + "," + str(row[2]) + "," + str(row[3]) + "," + row[4]
        f.write(line + "\n")

print()
print("Набор: 150 строк, 5 классов по 30")
print("id detection awareness value label")
for index in [0, 1, 30, 31, 60, 61, 90, 91, 120, 121]:
    row = rows[index]
    print(row[0], row[1], row[2], row[3], row[4])
print("Файл: input.csv")

# Рисунки
os.makedirs("figures", exist_ok=True)

variables = [
    (detection, "Эффективность выявления"),
    (awareness, "Владение информацией об уязвимостях"),
    (value, "Ценность информационных ресурсов"),
    (risk, "Уровень риска"),
]
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
for ax, item in zip(axes.ravel(), variables):
    var, title = item
    xs = np.linspace(float(var.universe.min()), float(var.universe.max()), 201)
    for name in var.terms:
        ys = fuzz.interp_membership(var.universe, var[name].mf, xs)
        ax.plot(xs, ys, label=name, linewidth=2)
    ax.set_title(title)
    ax.set_ylabel("Принадлежность")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.4)
    ax.legend()
fig.tight_layout()
path = os.path.join("figures", "membership.png")
fig.savefig(path, dpi=150)
plt.close(fig)
print("Сохранено:", path)

# Повтор ситуации 1, чтобы нарисовать срез выхода.
sim.input["detection"] = 100
sim.input["awareness"] = 10
sim.input["value"] = 0
sim.compute()
fig, ax = FuzzyVariableVisualizer(risk).view(sim=sim)
ax.set_xlabel("Уровень риска")
ax.set_ylabel("Принадлежность")
ax.set_title("Ситуация 1, риск = " + str(round(float(sim.output["risk"]), 2)))
path = os.path.join("figures", "result.png")
fig.savefig(path, dpi=150, bbox_inches="tight")
plt.close(fig)
print("Сохранено:", path)
