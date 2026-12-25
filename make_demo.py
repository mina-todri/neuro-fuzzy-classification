"""Generate synthetic input for the classroom classification scripts."""
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    rng = np.random.default_rng(24)
    n = 160
    data = pd.DataFrame({
        "Pregnancies": rng.integers(0, 10, n),
        "Glucose": rng.integers(75, 185, n),
        "BloodPressure": rng.integers(55, 110, n),
        "SkinThickness": rng.integers(10, 55, n),
        "Insulin": rng.integers(30, 260, n),
        "BMI": rng.uniform(18, 45, n),
        "DiabetesPedigreeFunction": rng.uniform(0.1, 1.5, n),
        "Age": rng.integers(21, 70, n),
    })
    score = data.Glucose + 1.5 * data.BMI + rng.normal(0, 18, n)
    data["Outcome"] = (score > 185).astype(int)
    data.loc[rng.choice(n, 10, replace=False), "Insulin"] = 0
    target = Path(__file__).with_name("diabetes.csv")
    if target.exists():
        raise SystemExit("diabetes.csv already exists. Move it before generating sample data.")
    data.to_csv(target, index=False)


if __name__ == "__main__":
    main()

