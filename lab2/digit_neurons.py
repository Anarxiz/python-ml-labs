from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

from mnist_loader import load_mnist, one_hot

np.random.seed(42)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def sigmoid_derivative(a):
    return a * (1.0 - a)


class DigitNeuronLayer:
    def __init__(self, n_inputs=784, n_neurons=10, lr=0.5):
        self.W = np.random.uniform(-0.1, 0.1, size=(n_neurons, n_inputs))
        self.b = np.zeros(n_neurons)
        self.lr = lr

    def forward(self, X):
        net = X @ self.W.T + self.b   # (N, 10)
        return sigmoid(net)

    def train_epoch(self, X, Y, batch_size=100):
        n = X.shape[0]
        idx = np.random.permutation(n)
        X, Y = X[idx], Y[idx]

        total_se = 0.0
        for start in range(0, n, batch_size):
            xb = X[start:start + batch_size]
            yb = Y[start:start + batch_size]

            out = self.forward(xb) # (B, 10)
            error = yb - out # (B, 10)
            total_se += np.sum(error ** 2)

            # dL/dnet = -(target - output) * sigmoid'(net)
            delta = error * sigmoid_derivative(out)       # (B, 10)

            grad_W = delta.T @ xb / xb.shape[0] # (10, 784)
            grad_b = np.mean(delta, axis=0) # (10,)

            self.W += self.lr * grad_W
            self.b += self.lr * grad_b

        mse = total_se / (n * Y.shape[1])
        return mse

    def predict_class(self, X):
        return np.argmax(self.forward(X), axis=1)


def evaluate(layer, X, y_true):
    y_pred = layer.predict_class(X)
    overall_acc = accuracy_score(y_true, y_pred)

    per_class_acc = {}
    for digit in range(10):
        mask = (y_true == digit)
        per_class_acc[digit] = np.mean(y_pred[mask] == y_true[mask])

    cm = confusion_matrix(y_true, y_pred, labels=list(range(10)))
    return overall_acc, per_class_acc, cm


def main(epochs=30, lr=0.5, batch_size=100):
    (X_train, y_train), (X_test, y_test) = load_mnist()
    Y_train = one_hot(y_train)

    print(f"Обучающая выборка: {X_train.shape}, тестовая: {X_test.shape}")

    layer = DigitNeuronLayer(n_inputs=784, n_neurons=10, lr=lr)

    mse_history = []
    print(f"\nОбучение {epochs} эпох (lr={lr}, batch_size={batch_size})...")
    for epoch in range(1, epochs + 1):
        mse = layer.train_epoch(X_train, Y_train, batch_size=batch_size)
        mse_history.append(mse)

        if epoch % 5 == 0 or epoch == 1:
            overall_acc, per_class_acc, _ = evaluate(layer, X_test, y_test)
            print(f"Эпоха {epoch:3d}: MSE = {mse:.5f}, "
                  f"accuracy на тесте = {overall_acc * 100:.1f}%")


    overall_acc, per_class_acc, cm = evaluate(layer, X_test, y_test)
    print(f"\nИтоговая оценка на тестовой выборке")
    print(f"Accuracy: {overall_acc * 100:.2f}%\n")
    print("Accuracy по классам:")
    for digit in range(10):
        acc = per_class_acc[digit] * 100
        print(f"  Цифра {digit}: {acc:5.1f}%")


    plt.figure(figsize=(7, 4))
    plt.plot(range(1, epochs + 1), mse_history, marker="o", markersize=3)
    plt.xlabel("Эпоха")
    plt.ylabel("MSE")
    plt.title("Изменение среднеквадратичной ошибки в процессе обучения")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("mse_history.png", dpi=120)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=list(range(10)))
    fig, ax = plt.subplots(figsize=(7, 7))
    disp.plot(ax=ax, cmap="Blues", colorbar=True, values_format="d")
    ax.set_title("Матрица ошибок (тестовая выборка)")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=120)
    plt.close(fig)

    return layer, mse_history, per_class_acc, cm


if __name__ == "__main__":
    main()
