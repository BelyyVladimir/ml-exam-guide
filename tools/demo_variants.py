from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1] / "variants"


def orders():
    rng = np.random.default_rng(42)
    n = 900
    category = rng.choice(["одежда", "техника", "книги"], n, p=[0.4, 0.3, 0.3])
    channel = rng.choice(["сайт", "приложение"], n)
    price = rng.lognormal(7, 0.7, n).round(2)
    items = rng.integers(1, 6, n)
    total = (price * items).round(2)
    delay = rng.integers(1, 11, n)
    logit = -4 + 2.4 * (category == "одежда") + 0.25 * delay + 0.00025 * price
    returned = rng.random(n) < 1 / (1 + np.exp(-logit))
    df = pd.DataFrame({
        "order_id": [f"{i:05}" for i in range(1, n + 1)],
        "price": price, "items": items, "total": total, "days": delay,
        "category": category, "channel": channel,
        "refund": np.where(returned, total, 0),
        "returned": np.where(returned, "да", "нет")
    })
    df.loc[rng.choice(n, 30, replace=False), "price"] = np.nan
    df.loc[rng.choice(n, 15, replace=False), "channel"] = None
    df.loc[5, "days"] = -1
    df.loc[9, "returned"] = None
    return pd.concat([df, df.iloc[:1]], ignore_index=True)


def deliveries():
    rng = np.random.default_rng(7)
    n = 720
    distance = rng.uniform(0.5, 23, n).round(2)
    stops = rng.poisson(distance / 3)
    rain = rng.choice(["да", "нет"], n, p=[0.25, 0.75])
    vehicle = rng.choice(["вело", "авто"], n)
    start = pd.date_range("2025-01-01", periods=n, freq="8h")
    minutes = (6 + distance * (1.8 + (vehicle == "вело")) + 2.5 * stops
               + 5 * (rain == "да") + rng.normal(0, 3.5, n)).clip(2).round(1)
    data = pd.DataFrame({
        "ride_id": [f"R{i:04}" for i in range(n)], "start": start,
        "km": distance, "stops": stops, "rain": rain, "vehicle": vehicle
    })
    labels = pd.DataFrame({"ride_id": data["ride_id"], "minutes": minutes})
    data.loc[rng.choice(n, 16, replace=False), "km"] = np.nan
    data.loc[rng.choice(n, 14, replace=False), "rain"] = None
    return data.sample(frac=1, random_state=4), labels.sample(frac=1, random_state=9)


def generate(root=ROOT):
    for task, names in [("classification", ["orders.csv"]), ("regression", ["rides.csv", "times.csv"])]:
        folder = root / task / "input"
        folder.mkdir(parents=True, exist_ok=True)
        if any(folder.glob("*.csv")):
            print("В папке уже есть CSV, пропускаю", folder)
            continue
        if task == "classification":
            orders().to_csv(folder / names[0], sep=";", decimal=",", na_rep="?", index=False, mode="x")
        else:
            for name, df in zip(names, deliveries()):
                df.to_csv(folder / name, index=False, mode="x")
        print("Созданы", ", ".join(names), "в", folder)


if __name__ == "__main__":
    generate()
