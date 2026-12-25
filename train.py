import numpy as np
from neuralnetwork import NeuralNetwork
from data import load_data, train_test_split, Preprocessor

# hyperparameters found with tune.py (best validation F1 for each model)
HYPERPARAMS = {
    "nn_only":  {"hidden": 6, "activation": "tanh", "learning_rate": 0.01, "epochs": 200},
    "fuzzy_nn": {"hidden": 3, "activation": "tanh", "learning_rate": 0.01, "epochs": 200},
}
METRICS = ["accuracy", "precision", "recall", "f1"]


def fit_model(model_name, X_train, y_train, seed=1):
    # nn_only = scaled crisp inputs, fuzzy_nn = fuzzified inputs -> neural network
    pre = Preprocessor(fuzzy=(model_name == "fuzzy_nn")).fit(X_train)
    p = HYPERPARAMS[model_name]
    network = NeuralNetwork([pre.output_size(), p["hidden"], 1], activation=p["activation"],
                            learning_rate=p["learning_rate"], epochs=p["epochs"], seed=seed)
    network.train(pre.transform(X_train), y_train)
    # keep the preprocessing inside the model file so new patients can be predicted later
    network.extra = {"model_name": model_name, "preprocessor": pre.to_dict()}
    return network, pre


def k_fold(X, y, k=5):
    # every row is used for testing exactly once
    folds = np.array_split(np.arange(len(X)), k)
    for i in range(k):
        test_index = folds[i]
        train_index = np.concatenate([folds[j] for j in range(k) if j != i])
        yield X.iloc[train_index], X.iloc[test_index], y[train_index], y[test_index]


def show(title, results):
    line = f"{title:<10}"
    for metric in METRICS:
        values = [r[metric] for r in results]
        line += f" {metric}={np.mean(values):.3f}+-{np.std(values):.3f}"
    print(line)


X, y = load_data()

# ---- 1) one fixed 80/20 split (this is the model that gets saved) ----
X_train, X_test, y_train, y_test = train_test_split(X, y)
print("Hold-out test set (%d patients), majority-class baseline accuracy: %.3f"
      % (len(y_test), 1 - y_test.mean()))
for model_name in HYPERPARAMS:
    network, pre = fit_model(model_name, X_train, y_train)
    r = network.evaluate(pre.transform(X_test), y_test)
    print(f"{model_name:<10} loss={r['loss']:.3f} accuracy={r['accuracy']:.3f} precision={r['precision']:.3f} "
          f"recall={r['recall']:.3f} f1={r['f1']:.3f}  (tp={r['tp']} tn={r['tn']} fp={r['fp']} fn={r['fn']})")
    network.save(model_name + ".json")

# ---- 2) 5-fold cross validation on all 768 patients ----
print()
print("5-fold cross validation (mean +- std over the 5 folds)")
all_results = {name: [] for name in HYPERPARAMS}
baseline = []
for X_tr, X_te, y_tr, y_te in k_fold(X, y, k=5):
    # baseline: always predict the majority class of the TRAINING fold
    majority_class = 1 if y_tr.mean() > 0.5 else 0
    baseline.append({"accuracy": float((y_te == majority_class).mean())})
    for model_name in HYPERPARAMS:
        network, pre = fit_model(model_name, X_tr, y_tr)
        all_results[model_name].append(network.evaluate(pre.transform(X_te), y_te))
print("majority   accuracy=%.3f+-%.3f" % (np.mean([b["accuracy"] for b in baseline]),
                                          np.std([b["accuracy"] for b in baseline])))
for model_name in HYPERPARAMS:
    show(model_name, all_results[model_name])
