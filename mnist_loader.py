from pathlib import Path

import numpy as np

DATA_PATH = Path(__file__).resolve().parent / "data" / "mnist.npz"


def load_mnist(path=DATA_PATH, flatten=True, normalize=True, val_size=0):
    if not Path(path).is_file():
        raise FileNotFoundError(
            f"MNIST not found: {path}. Run: python scripts/prepare_mnist.py"
        )
    with np.load(path) as data:
        X_train, y_train = data["X_train"], data["y_train"]
        X_test, y_test = data["X_test"], data["y_test"]

    if normalize:
        X_train = X_train.astype(np.float64) / 255.0
        X_test = X_test.astype(np.float64) / 255.0

    if flatten:
        X_train = X_train.reshape(X_train.shape[0], -1)
        X_test = X_test.reshape(X_test.shape[0], -1)

    y_train = y_train.astype(np.int64)
    y_test = y_test.astype(np.int64)

    if val_size > 0:
        X_val, y_val = X_train[:val_size], y_train[:val_size]
        X_train, y_train = X_train[val_size:], y_train[val_size:]
        return (X_train, y_train), (X_val, y_val), (X_test, y_test)

    return (X_train, y_train), (X_test, y_test)


def one_hot(y, num_classes=10):
    Y = np.zeros((y.shape[0], num_classes))
    Y[np.arange(y.shape[0]), y] = 1.0
    return Y


if __name__ == "__main__":
    (X_train, y_train), (X_test, y_test) = load_mnist()
    print("train:", X_train.shape, y_train.shape)
    print("test: ", X_test.shape, y_test.shape)
    print("Пример меток:", y_train[:10])
    print("Диапазон значений пикселей:", X_train.min(), "-", X_train.max())
