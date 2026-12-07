import numpy as np

np.random.seed(42)


def step_function(x):
    return np.where(x >= 0, 1, 0)

class Perceptron:
    def __init__(self, n_inputs, lr=0.1):
        self.weights = np.random.uniform(-1, 1, size=n_inputs)
        self.bias = np.random.uniform(-1, 1)
        self.lr = lr

    def net_input(self, x):
        return np.dot(x, self.weights) + self.bias

    def predict(self, x):
        return step_function(self.net_input(x))

    def train(self, X, y, epochs=20, ):
        history = []
        for epoch in range(1, epochs + 1):
            errors = 0
            for xi, target in zip(X, y):
                output = self.predict(xi)
                error = target - output
                if error != 0:
                    self.weights += self.lr * error * xi
                    self.bias += self.lr * error
                    errors += 1
            history.append(errors)

            print(f"  Эпоха {epoch:2d}: ошибок = {errors}, "
                f"веса = {np.round(self.weights, 3)}, bias = {self.bias:.3f}")

            if errors == 0:
                print(f"  Сошлось за {epoch} эпох(и).")
                break

        return history


def run_task(task, lr=0.1, epochs=20):
    print(f"\nОбучение нейрона для задачи {task}")
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = []
    if task == "AND":
        y = np.array([0, 0, 0, 1])
    elif task == "OR":
        y = np.array([0, 1, 1, 1])

    p = Perceptron(n_inputs=2, lr=lr)
    print(f"Начальные веса: {np.round(p.weights, 3)}, bias = {p.bias:.3f}")
    p.train(X, y, epochs=epochs)

    print("Результат после обучения:")
    correct = 0
    for xi, target in zip(X, y):
        pred = p.predict(xi)
        correct += int(pred == target)
        print(f"  {task}({xi[0]}, {xi[1]}) = {pred}  (ожидалось {target})")

    print(f"Итоговые веса: w1={p.weights[0]:.3f}, w2={p.weights[1]:.3f}, bias={p.bias:.3f}")
    return p


if __name__ == "__main__":
    run_task("AND")
    run_task("OR")
