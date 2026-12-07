import numpy as np

np.random.seed(42)

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def sigmoid_deriv(a):
    return a * (1.0 - a)

def relu(x):
    return np.maximum(0, x)

def relu_deriv(a):
    return (a > 0).astype(a.dtype)


class MLP:
    def __init__(self, sizes, lr=0.5, hidden_act="sigmoid", seed=42):
        rng = np.random.default_rng(seed)
        self.sizes = sizes
        self.lr = lr
        if hidden_act == "relu":
            self.hidden_act, self.hidden_deriv = relu, relu_deriv
        else:
            self.hidden_act, self.hidden_deriv = sigmoid, sigmoid_deriv

        self.W = [rng.normal(0, np.sqrt(2.0 / sizes[i]), size=(sizes[i + 1], sizes[i]))
                   for i in range(len(sizes) - 1)]
        self.b = [np.zeros(sizes[i + 1]) for i in range(len(sizes) - 1)]

    def forward(self, X):
        a = X
        activations = [a]
        n_layers = len(self.W)

        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = a @ W.T + b
            act_fn = self.hidden_act if i < n_layers - 1 else sigmoid
            a = act_fn(z)
            activations.append(a)

        return activations

    def train_epoch(self, X, Y, batch_size=None):
        n = X.shape[0]
        bs = batch_size or n
        idx = np.random.permutation(n)
        X, Y = X[idx], Y[idx]

        total_se = 0.0
        n_layers = len(self.W)

        for start in range(0, n, bs):
            xb = X[start:start + bs]
            yb = Y[start:start + bs]

            activations = self.forward(xb)
            out = activations[-1]
            error = yb - out
            total_se += np.sum(error ** 2)

            # Дельта выходного слоя
            delta = error * sigmoid_deriv(out)
            deltas = [delta]

            # Дельты скрытых слоёв
            for l in range(n_layers - 2, -1, -1):
                d = (deltas[0] @ self.W[l + 1]) * self.hidden_deriv(activations[l + 1])
                deltas.insert(0, d)

            # Обновляем веса и смещения
            m = xb.shape[0]
            for l in range(n_layers):
                grad_W = deltas[l].T @ activations[l] / m
                grad_b = np.mean(deltas[l], axis=0)
                self.W[l] += self.lr * grad_W
                self.b[l] += self.lr * grad_b

        return total_se / (n * Y.shape[1])

    def predict(self, X):
        return self.forward(X)[-1]

    def predict_class(self, X):
        return np.argmax(self.forward(X)[-1], axis=1)
