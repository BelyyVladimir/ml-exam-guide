from pathlib import Path

import numpy as np
import pandas as pd


def generate(folder):
    folder.mkdir(exist_ok=True, parents=True)
    if list(folder.glob("*.csv")):
        raise SystemExit(f"В {folder} уже есть CSV. Для тренировки используй чистую копию проекта.")

    rng = np.random.default_rng(42)
    axes = [f"{place}_{axis}" for place in ["lw", "lh", "la", "ra"] for axis in "xyz"]
    activities = ["walking", "driving", "descending stairs", "non-study activity", "ascending stairs"]
    means = rng.normal(0, 0.38, size=(len(activities), len(axes)))
    rows = []
    for person in range(20):
        profile = {
            "subj_id": f"demo{person:02d}",
            "gender": ["female", "male"][person % 2],
            "age": rng.integers(23, 55),
            "height_in": rng.integers(59, 77),
            "weight_lbs": rng.integers(110, 231),
            "race": ["asian", "black", "caucasian"][person % 3],
            "right_handed": int(person % 7 != 0),
        }
        offset = rng.normal(0, 0.16, len(axes))
        time = 0
        for idx, activity in enumerate(activities):
            for _ in range(8 if "stairs" in activity else 16):
                time += 1
                values = means[idx] + offset + rng.normal(0, 0.52, len(axes))
                values[10] += 0.6 * values[7]
                rows.append({"time_s": time, **dict(zip(axes, values)), **profile, "activity": activity})
    data = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)
    data = pd.concat([data, data[data.activity == "driving"].iloc[:1]], ignore_index=True)
    data[["activity"]].to_csv(folder / "labels.csv", index=False)
    complete = data.drop(columns=["activity"]).round(3)
    complete.to_csv(folder / "data_prep.csv", index=False)
    cols = axes + ["height_in", "weight_lbs"]
    raw = complete.copy()
    raw[cols] = raw[cols].mask(rng.random((len(raw), len(cols))) < 0.05)
    raw.iloc[-1] = raw.loc[data.activity == "driving"].iloc[0]
    raw.to_csv(folder / "data.csv", sep="$", index=False)
    print(f"Созданы искусственные данные в {folder}. Строк: {len(data)}, участников: 20.")


if __name__ == "__main__":
    generate(Path(__file__).resolve().parents[1] / "input")
