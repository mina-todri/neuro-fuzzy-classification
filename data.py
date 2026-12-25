import os
import numpy as np
import pandas as pd
from fuzzy import risk_score

# in these columns a 0 really means "not measured"
MISSING_AS_ZERO = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


def load_data(seed=1):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "diabetes.csv")
    df = pd.read_csv(path).sample(frac=1, random_state=seed).reset_index(drop=True)  # shuffle
    # X = the table without the outcome column
    # y = the outcome column only, as a numpy array with shape (768, 1)
    X = df.drop(columns="Outcome")
    y = df[["Outcome"]].to_numpy()
    return X, y


def train_test_split(X, y, ratio=0.8):
    split = int(ratio * len(X))   # 614 rows for training
    return X.iloc[:split], X.iloc[split:], y[:split], y[split:]


class Preprocessor:
    """
    fit(X)       learns the medians and min/max from the TRAINING data only
    transform(X) fills missing values and min-max scales to [0, 1].
                 If fuzzy=True, the fuzzy risk score (from Glucose, BMI and Age)
                 is added as one more input.
                 Returns a numpy array for the network.
    Everything learned is kept in plain dictionaries so it can be saved with the model.
    """

    def __init__(self, fuzzy=True):
        self.fuzzy = fuzzy

    def fit(self, X):
        X = X.astype(float)
        self.columns = list(X.columns)
        # zero means "missing": use the training median instead
        self.medians = {}
        for col in MISSING_AS_ZERO:
            self.medians[col] = float(X[col].replace(0, np.nan).median())
            X[col] = X[col].replace(0, self.medians[col])
        self.low = X.min().to_dict()
        self.high = X.max().to_dict()
        return self

    # zeros -> training median (the values stay in their real units)
    def _fill(self, X):
        X = X[self.columns].astype(float)
        for col in MISSING_AS_ZERO:
            X[col] = X[col].replace(0, self.medians[col])
        return X

    # min max scaling, clip keeps unseen values inside [0, 1]
    def _scale(self, X):
        low = pd.Series(self.low)
        high = pd.Series(self.high)
        return ((X - low) / (high - low)).clip(0, 1)

    # fuzzy part: the fuzzy system (fuzzy.py) reads REAL units (mg/dL, kg/m2, years)
    # and gives one crisp risk score between 0 and 1 for every patient
    def _risk_column(self, filled):
        risks = []
        for glucose, bmi, age in zip(filled["Glucose"], filled["BMI"], filled["Age"]):
            risks.append(risk_score(glucose, bmi, age))
        return np.array(risks)

    def transform(self, X):
        filled = self._fill(X)
        scaled = self._scale(filled).to_numpy()
        if not self.fuzzy:
            return scaled
        # hybrid input = the 8 scaled features + the fuzzy risk score (9 inputs)
        return np.column_stack([scaled, self._risk_column(filled)])

    # number of network inputs this preprocessing produces
    def output_size(self):
        if not self.fuzzy:
            return len(self.columns)
        return len(self.columns) + 1

    def to_dict(self):
        return {"fuzzy": self.fuzzy, "columns": self.columns, "medians": self.medians,
                "low": self.low, "high": self.high}

    @classmethod
    def from_dict(cls, data):
        pre = cls(fuzzy=data["fuzzy"])
        pre.columns = data["columns"]
        pre.medians = data["medians"]
        pre.low = data["low"]
        pre.high = data["high"]
        return pre
