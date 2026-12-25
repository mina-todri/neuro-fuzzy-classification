import json
import os
import numpy as np


# Each activation is a pair: (function, derivative).
# The derivative is written in terms of the layer OUTPUT (not z),
# because every layer already stores its output after the forward pass.
def _sigmoid(z):
    # clip so np.exp never overflows
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


ACTIVATIONS = {
    "sigmoid": (_sigmoid, lambda out: out * (1 - out)),
    "tanh": (np.tanh, lambda out: 1 - out ** 2),
    "relu": (lambda z: np.maximum(0, z), lambda out: (out > 0).astype(float)),
}


class DenseLayer:
    def __init__(self, n_inputs, n_neurons, activation="sigmoid", init_scale=0.1, rng=None):
        if activation not in ACTIVATIONS:
            raise ValueError("unknown activation: " + str(activation))
        if rng is None:
            rng = np.random.default_rng()
        self.activation = activation
        self.function, self.derivative = ACTIVATIONS[activation]
        # matrix (n_inputs, n_neurons) of small random numbers (normal distribution * init_scale)
        self.weights = rng.standard_normal((n_inputs, n_neurons)) * init_scale
        self.bias = np.zeros((1, n_neurons))

    def forward(self, x):
        # x is the data entering the layer
        self.inputs = x
        # z is the net input, output is activation(z)
        z = x @ self.weights + self.bias
        self.output = self.function(z)
        return self.output

    # delta can be the output error or a hidden error
    # self.inputs.T so the shapes match
    # axis=0 adds down the rows, keepdims=True keeps the bias shape (1, n_neurons)
    def update(self, delta, learning_rate):
        self.weights += learning_rate * self.inputs.T @ delta
        self.bias += learning_rate * delta.sum(axis=0, keepdims=True)


class NeuralNetwork:
    """
    sizes         : layer sizes, e.g. [14, 3, 1] = 14 inputs, 3 hidden neurons, 1 output
    activation    : activation of the HIDDEN layers ("sigmoid", "tanh" or "relu")
                    the output layer is always sigmoid (binary classification)
    learning_rate : step size of the weight updates
    epochs        : default (maximum) number of passes over the training data
    batch_size    : how many examples are used for one weight update
                    1 = vanilla (stochastic) backpropagation, len(X) = full batch backpropagation
    target_error  : training stops early when the average loss reaches this value
                    ("acceptable error"), None = always run all the epochs
    init_scale    : the random starting weights are multiplied by this number
    threshold     : probability above which the predicted class is 1
    seed          : makes weight initialisation and shuffling repeatable
    """

    def __init__(self, sizes, activation="sigmoid", learning_rate=0.05, epochs=200,
                 batch_size=1, target_error=None, init_scale=0.1, threshold=0.5, seed=None):
        # everything needed to rebuild the network is kept here (and saved to file)
        self.config = {
            "sizes": [int(s) for s in sizes],
            "activation": activation,
            "learning_rate": learning_rate,
            "epochs": epochs,
            "batch_size": batch_size,
            "target_error": target_error,
            "init_scale": init_scale,
            "threshold": threshold,
            "seed": seed,
        }
        self.rng = np.random.default_rng(seed)
        self.layers = []
        number_of_layers = len(sizes) - 1
        for i in range(number_of_layers):
            # last layer is the output layer -> sigmoid, the others use the chosen activation
            layer_activation = "sigmoid" if i == number_of_layers - 1 else activation
            self.layers.append(DenseLayer(sizes[i], sizes[i + 1], layer_activation, init_scale, self.rng))
        self.loss_history = []   # average loss after each epoch
        self.extra = {}          # anything else we want stored with the model (e.g. preprocessing)

    # return the output of the last layer (the output layer)
    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    # target is (0 or 1), loss is 0.5 * (target - out)^2
    def backward(self, target, learning_rate):
        out = self.layers[-1].output
        # error of the output neuron
        delta = (target - out) * self.layers[-1].derivative(out)

        # go from the last layer back to the first one
        for i in range(len(self.layers) - 1, -1, -1):
            layer = self.layers[i]
            if i > 0:
                prev_layer = self.layers[i - 1]
                # hidden layer error (must use the weights BEFORE they are updated)
                prev_delta = (delta @ layer.weights.T) * prev_layer.derivative(prev_layer.output)

            layer.update(delta, learning_rate)

            if i > 0:
                delta = prev_delta

    # average loss over all examples: E = 1/2 * sum over the outputs of (y - a)^2
    def loss(self, X, y):
        y = np.asarray(y, dtype=float).reshape(len(y), -1)
        out = self.forward(np.asarray(X, dtype=float))
        return float(np.mean(0.5 * np.sum((y - out) ** 2, axis=1)))

    # X (N, features), y (N, 1)
    # epochs = how many times to go through the entire dataset (at most)
    # the examples are taken in a new random order every epoch, batch_size at a time
    # with batch_size > 1 the weight changes of the batch are added up and applied once
    def train(self, X, y, epochs=None, learning_rate=None, shuffle=True, verbose=False):
        if epochs is None:
            epochs = self.config["epochs"]
        if learning_rate is None:
            learning_rate = self.config["learning_rate"]
        batch_size = self.config["batch_size"]
        target_error = self.config["target_error"]
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(len(X), -1)

        for epoch in range(epochs):
            order = self.rng.permutation(len(X)) if shuffle else np.arange(len(X))
            for start in range(0, len(X), batch_size):
                batch = order[start:start + batch_size]
                self.forward(X[batch])
                self.backward(y[batch], learning_rate)
            loss = self.loss(X, y)
            self.loss_history.append(loss)
            if verbose and (epoch + 1) % 50 == 0:
                print("epoch", epoch + 1, "loss", round(loss, 4))
            # stop when the error is acceptable
            if target_error is not None and loss <= target_error:
                if verbose:
                    print("acceptable error reached at epoch", epoch + 1, "loss", round(loss, 4))
                break

    # probabilities, shape (N, outputs), e.g. [[0.52], [0.91]]
    def predict_proba(self, X):
        return self.forward(np.asarray(X, dtype=float))

    # classes, shape (N, 1), e.g. [[1], [0], [1]]
    def predict(self, X):
        probabilities = self.predict_proba(X)
        if probabilities.shape[1] == 1:
            return (probabilities > self.config["threshold"]).astype(int)
        return np.argmax(probabilities, axis=1).reshape(-1, 1)

    # binary classification metrics
    def evaluate(self, X, y):
        if self.layers[-1].weights.shape[1] != 1:
            raise ValueError("evaluate supports binary classification (1 output neuron)")
        y = np.asarray(y).reshape(-1, 1)
        predictions = self.predict(X)
        tp = int(((predictions == 1) & (y == 1)).sum())
        tn = int(((predictions == 0) & (y == 0)).sum())
        fp = int(((predictions == 1) & (y == 0)).sum())
        fn = int(((predictions == 0) & (y == 1)).sum())
        accuracy = (tp + tn) / len(y)
        # precision: of the patients we flagged, how many really have it
        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        # recall: of the patients who really have it, how many did we catch
        recall = tp / (tp + fn) if tp + fn > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
        return {"loss": self.loss(X, y), "accuracy": accuracy, "precision": precision,
                "recall": recall, "f1": f1, "tp": tp, "tn": tn, "fp": fp, "fn": fn}

    # saves the configuration, the weights and any extra info (like the preprocessing)
    def save(self, filename):
        data = {
            "config": self.config,
            "layers": [{"weights": layer.weights.tolist(), "bias": layer.bias.tolist()}
                       for layer in self.layers],
            "extra": self.extra,
        }
        with open(filename, "w") as f:
            json.dump(data, f)

    # builds a new network from a file, no need to know the architecture beforehand
    @classmethod
    def load(cls, filename):
        with open(filename) as f:
            data = json.load(f)
        network = cls(**data["config"])
        for layer, saved in zip(network.layers, data["layers"]):
            layer.weights = np.array(saved["weights"])
            layer.bias = np.array(saved["bias"])
        network.extra = data.get("extra", {})
        return network


if __name__ == "__main__":
    # XOR demo: a network with a hidden layer can learn it
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([[0], [1], [1], [0]])

    # stops early once the average loss is 0.01 or less
    network = NeuralNetwork([2, 4, 1], learning_rate=0.5, epochs=10000, target_error=0.01, seed=1)
    network.train(X, y)
    print("epochs used:", len(network.loss_history))
    result = network.evaluate(X, y)
    print("accuracy:", result["accuracy"], "loss:", round(result["loss"], 4))

    network.save("xor_demo.json")
    loaded = NeuralNetwork.load("xor_demo.json")
    print(loaded.predict(X).ravel())
    os.remove("xor_demo.json")
