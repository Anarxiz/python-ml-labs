"""Download MNIST and prepare the array names used by these notebooks."""

from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import numpy as np


URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
DESTINATION = Path(__file__).resolve().parents[1] / "data" / "mnist.npz"


def main():
    if DESTINATION.exists():
        print(f"Already exists: {DESTINATION}")
        return
    with urlopen(URL, timeout=60) as response:
        archive = response.read()
    with np.load(BytesIO(archive), allow_pickle=False) as data:
        DESTINATION.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            DESTINATION,
            X_train=data["x_train"],
            y_train=data["y_train"],
            X_test=data["x_test"],
            y_test=data["y_test"],
        )
    print(f"Saved: {DESTINATION}")


if __name__ == "__main__":
    main()
