from neuralnetwork import NeuralNetwork
from data import load_data, train_test_split, Preprocessor

# the test set is never touched here: we split the TRAINING part again into fit / validation
X, y = load_data()
X_train, _, y_train, _ = train_test_split(X, y)
split = int(0.8 * len(X_train))
X_fit, X_val = X_train.iloc[:split], X_train.iloc[split:]
y_fit, y_val = y_train[:split], y_train[split:]

for model_name in ["nn_only", "fuzzy_nn"]:
    # fit the preprocessing on the fit part only, so the validation part stays unseen
    pre = Preprocessor(fuzzy=(model_name == "fuzzy_nn")).fit(X_fit)
    fit_inputs = pre.transform(X_fit)
    val_inputs = pre.transform(X_val)

    print("==", model_name, "(inputs:", pre.output_size(), ")")
    best = None
    for hidden_neurons in [3, 6, 10]:
        for learning_rate in [0.01, 0.05, 0.2]:
            for activation in ["sigmoid", "tanh"]:
                network = NeuralNetwork([pre.output_size(), hidden_neurons, 1], activation=activation,
                                        learning_rate=learning_rate, epochs=200, seed=1)
                network.train(fit_inputs, y_fit)
                train_accuracy = network.evaluate(fit_inputs, y_fit)["accuracy"]
                val = network.evaluate(val_inputs, y_val)
                print(f"hidden={hidden_neurons:<2} lr={learning_rate:<5} {activation:<8} "
                      f"train_acc={train_accuracy:.3f} val_acc={val['accuracy']:.3f} "
                      f"val_recall={val['recall']:.3f} val_f1={val['f1']:.3f}")
                # best = highest validation F1 (accuracy alone hides missed diabetic patients)
                if best is None or val["f1"] > best[0]:
                    best = (val["f1"], hidden_neurons, learning_rate, activation)
    print(f"best for {model_name}: hidden={best[1]} lr={best[2]} activation={best[3]} (val_f1={best[0]:.3f})")
    print()
