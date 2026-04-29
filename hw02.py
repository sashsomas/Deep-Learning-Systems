# Author: Sashwat Somas
# Netid: ss4194
# Aid:
# train_linear_mnist.py and mnist_util.py provided in assignment starter code
# PyTorch documentation for CrossEntropyLoss and model training:
# https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html
# Python hashlib documentation for identifying duplicate images:
# https://docs.python.org/3/library/hashlib.html

import argparse
import numpy as np
import random
import hashlib
import time
import torch

import mnist_util


class Linear(torch.nn.Module):
    """A linear neural network (MLP)."""

    def __init__(self, nonlinearity=torch.nn.ReLU, classes=10):
        super(Linear, self).__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Flatten(),
            torch.nn.Linear(28 * 28, 256),
            nonlinearity(),
            torch.nn.Linear(256, 84),
            nonlinearity(),
            torch.nn.Linear(84, classes),
        )

        torch.nn.init.kaiming_normal_(self.net[1].weight.data, nonlinearity="relu")
        torch.nn.init.kaiming_normal_(self.net[3].weight.data, nonlinearity="relu")

    def forward(self, x):
        return self.net(x)


def preprocess(images, order, device):
    preprocessed = torch.tensor(images[order]).float()

    var, mean = torch.var_mean(preprocessed)
    preprocessed = (preprocessed - mean) / torch.sqrt(var + 1e-8)

    return preprocessed.reshape((-1, 1, 28, 28)).to(device)


def img_hash(img_u8: np.ndarray) -> bytes:
    return hashlib.blake2b(img_u8.tobytes(), digest_size=16).digest()


def find_duplicate_groups(images_u8: np.ndarray):
    groups = {}
    for i in range(images_u8.shape[0]):
        key = img_hash(images_u8[i])
        if key not in groups:
            groups[key] = []
        groups[key].append(i)
    return {k: v for k, v in groups.items() if len(v) > 1}


@torch.no_grad()
def predict_label(model, x_one):
    model.eval()
    logits = model(x_one)
    return int(torch.argmax(logits, dim=1).item())


def train_model(X_all, Y_all, train_idx, total_classes, device,
                epochs=120, lr=4e-4, weight_decay=1e-3, batch_size=64):
    model = Linear(classes=total_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = torch.nn.CrossEntropyLoss()

    model.train()
    n = train_idx.shape[0]
    for _ in range(epochs):
        np.random.shuffle(train_idx)
        for b in range(0, n, batch_size):
            idx = train_idx[b:b + batch_size]
            X_batch = X_all[idx]
            Y_batch = Y_all[idx]

            optimizer.zero_grad(set_to_none=True)
            y_hat = model(X_batch)
            loss = criterion(y_hat, Y_batch)
            loss.backward()
            optimizer.step()

    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        required=True,
        help="gzip file with mnist data.")
    parser.add_argument(
        "--labels",
        required=True,
        help="gzip file with mnist labels.")
    parser.add_argument(
        "--device",
        required=False,
        type=str,
        default=None,
        help="Override the automatically determined device (cuda or cpu).")

    args = parser.parse_args()

    base_seed = 1337
    np.random.seed(base_seed)
    torch.manual_seed(base_seed)
    random.seed(base_seed)

    if args.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    start_time = time.time()

    X_u8 = mnist_util.load_mnist_ubyte(args.data)
    Y_u8 = mnist_util.load_mnist_labels(args.labels)

    unique_classes = np.unique(Y_u8)
    if unique_classes.min() != 0:
        Y_u8 = Y_u8.copy() - unique_classes.min()
    total_classes = int(len(np.unique(Y_u8)))

    n = X_u8.shape[0]

    dup_groups = find_duplicate_groups(X_u8)
    conflict_groups = []
    conflict_set = set()
    for idxs in dup_groups.values():
        labs = {int(Y_u8[i]) for i in idxs}
        if len(labs) > 1:
            idxs = sorted(idxs)
            conflict_groups.append(idxs)
            conflict_set.update(idxs)

    if len(conflict_groups) == 0:
        print("")
        raise SystemExit(0)

    X_float = X_u8.astype(np.float32) / 255.0
    order_all = np.arange(n)
    X_all = preprocess(X_float, order_all, device)
    Y_all = torch.tensor(Y_u8).long().to(device)

    train_idx = np.array([i for i in range(n) if i not in conflict_set], dtype=np.int64)

    epochs = 120
    if time.time() - start_time > 30:
        epochs = 80

    model = train_model(
        X_all=X_all,
        Y_all=Y_all,
        train_idx=train_idx,
        total_classes=total_classes,
        device=device,
        epochs=epochs,
        lr=4e-4,
        weight_decay=1e-3,
        batch_size=64
    )

    evil = []
    for g in conflict_groups:
        if time.time() - start_time > 170:
            break
        i0 = g[0]
        pred = predict_label(model, X_all[i0:i0 + 1])
        for i in g:
            if int(Y_u8[i]) != pred:
                evil.append(i)

    evil = sorted(set(evil))

    print(", ".join(str(i) for i in evil))