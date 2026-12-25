import pandas as pd
from neuralnetwork import NeuralNetwork
from data import load_data, train_test_split, Preprocessor
from fuzzy import memberships, evaluate_rules, risk_score

# the model file contains the architecture, the weights AND the preprocessing
network = NeuralNetwork.load("fuzzy_nn.json")
pre = Preprocessor.from_dict(network.extra["preprocessor"])


def describe(probability):
    return f"probability={probability:.2f} predicted={int(probability > network.config['threshold'])}"


# 1) the first 5 held-out patients (same split as train.py)
X, y = load_data()
_, X_test, _, y_test = train_test_split(X, y)
probabilities = network.predict_proba(pre.transform(X_test.iloc[:5]))
for i in range(5):
    print(f"test patient {i + 1}: {describe(probabilities[i, 0])} actual={y_test[i, 0]}")

# 2) a brand-new patient typed in as RAW values (a 0 in Glucose, BloodPressure,
#    SkinThickness, Insulin or BMI means "not measured")
new_patient = pd.DataFrame([{
    "Pregnancies": 2, "Glucose": 148, "BloodPressure": 80, "SkinThickness": 35,
    "Insulin": 0, "BMI": 33.6, "DiabetesPedigreeFunction": 0.5, "Age": 45,
}])
# step 1: the fuzzy system (what the rules say about this patient)
glucose, bmi, age = new_patient.loc[0, "Glucose"], new_patient.loc[0, "BMI"], new_patient.loc[0, "Age"]
g, b, a = memberships(glucose, bmi, age)
rules = evaluate_rules(g, b, a)
print()
print(f"new patient: glucose={glucose} bmi={bmi} age={age}")
print("  fuzzy rule strengths:", {name: round(float(value), 2) for name, value in rules.items()})
print(f"  fuzzy risk score: {risk_score(glucose, bmi, age):.2f}")
# step 2: the neural network (uses the fuzzy output + the other 5 features)
probability = network.predict_proba(pre.transform(new_patient))[0, 0]
print("  neural network:", describe(probability))
