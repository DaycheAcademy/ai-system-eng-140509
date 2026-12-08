"""CPU-sized deep learning utilities; no network downloads or hidden installs."""

import copy
import gzip
from pathlib import Path
import struct

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split

from .data import DATA_DIR, SEED


def seed_torch(seed=SEED):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    return torch.Generator().manual_seed(seed)


def cifar_data(n_train=1200, n_test=300):
    from .data import path

    generator = np.random.default_rng(SEED)
    with np.load(path("cifar10"), allow_pickle=False) as data:
        train_labels = data["train_labels"]
        test_labels = data["test_labels"]
        train = generator.choice(len(train_labels), n_train, replace=False)
        test = generator.choice(len(test_labels), n_test, replace=False)
        return (
            torch.tensor(data["train_images"][train] / 255, dtype=torch.float32),
            torch.tensor(data["test_images"][test] / 255, dtype=torch.float32),
            torch.tensor(train_labels[train], dtype=torch.long),
            torch.tensor(test_labels[test], dtype=torch.long),
        )


def read_idx(filename):
    with gzip.open(filename, "rb") as handle:
        zero, kind, ndim = struct.unpack(">HBB", handle.read(4))
        if zero != 0 or kind != 8:
            raise ValueError(f"Expected unsigned-byte IDX file: {filename}")
        shape = struct.unpack(">" + "I" * ndim, handle.read(4 * ndim))
        return np.frombuffer(handle.read(), dtype=np.uint8).reshape(shape).copy()


def fashion_data(n_train=1200, n_test=400):
    root = DATA_DIR / "fashion"
    train_images = read_idx(root / "train-images-idx3-ubyte.gz")
    train_labels = read_idx(root / "train-labels-idx1-ubyte.gz")
    test_images = read_idx(root / "t10k-images-idx3-ubyte.gz")
    test_labels = read_idx(root / "t10k-labels-idx1-ubyte.gz")
    rng = np.random.default_rng(SEED)
    train_indices = rng.choice(len(train_images), n_train, replace=False)
    test_indices = rng.choice(len(test_images), n_test, replace=False)
    return (
        torch.tensor(train_images[train_indices, None] / 255, dtype=torch.float32),
        torch.tensor(test_images[test_indices, None] / 255, dtype=torch.float32),
        torch.tensor(train_labels[train_indices], dtype=torch.long),
        torch.tensor(test_labels[test_indices], dtype=torch.long),
    )


def flower_data():
    root = DATA_DIR / "flowers"
    categories = sorted(p.name for p in root.iterdir() if p.is_dir())
    arrays, labels = [], []
    for label, category in enumerate(categories):
        for filename in sorted((root / category).glob("*.jpg")):
            with Image.open(filename) as image:
                image = ImageOps.exif_transpose(image).convert("RGB").resize((32, 32))
                arrays.append(
                    np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255
                )
                labels.append(label)
    X = np.stack(arrays)
    y = np.array(labels)
    indices = np.arange(len(y))
    train, test = train_test_split(
        indices, test_size=0.25, stratify=y, random_state=SEED
    )
    return (
        torch.tensor(X[train]),
        torch.tensor(X[test]),
        torch.tensor(y[train], dtype=torch.long),
        torch.tensor(y[test], dtype=torch.long),
        categories,
    )


class SmallCNN(nn.Module):
    def __init__(self, channels=1, classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(channels, 12, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(12, 24, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((3, 3)),
        )
        self.classifier = nn.Linear(24 * 3 * 3, classes)

    def forward(self, inputs):
        return self.classifier(self.features(inputs).flatten(1))


def fit_classifier(model, X, y, *, epochs=3, lr=0.003, validation=None):
    """Train with shuffled mini-batches; optionally restore best validation state."""
    generator = seed_torch()
    loader = DataLoader(
        TensorDataset(X, y),
        batch_size=64,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=lr
    )
    loss_fn = nn.CrossEntropyLoss()
    history = []
    best_loss, best_state = float("inf"), None
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for inputs, target in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(inputs), target)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            total_loss += loss.item() * len(inputs)
        row = {"epoch": epoch + 1, "train_loss": total_loss / len(X)}
        if validation is not None:
            model.eval()
            with torch.inference_mode():
                val_loss = loss_fn(model(validation[0]), validation[1]).item()
            row["validation_loss"] = val_loss
            if val_loss < best_loss:
                best_loss, best_state = val_loss, copy.deepcopy(model.state_dict())
        history.append(row)
    if best_state is not None:
        model.load_state_dict(best_state)
    return history


def accuracy(model, X, y):
    model.eval()
    with torch.inference_mode():
        return (model(X).argmax(dim=1) == y).float().mean().item()


def sms_tensors(max_rows=2200, length=40):
    """Training-only word vocabulary. PAD=0 and UNK=1."""
    from collections import Counter
    import re
    from .data import load

    data = load("sms").drop_duplicates("text").sample(max_rows, random_state=SEED)
    train, test = train_test_split(
        data, test_size=0.25, stratify=data["label"], random_state=SEED
    )
    tokenize = lambda text: re.findall(r"\w+", text.casefold())
    counts = Counter(token for text in train["text"] for token in tokenize(text))
    vocabulary = {word: i + 2 for i, (word, _) in enumerate(counts.most_common(5000))}

    def encode(frame):
        X = np.zeros((len(frame), length), dtype=np.int64)
        for i, text in enumerate(frame["text"]):
            tokens = [vocabulary.get(w, 1) for w in tokenize(text)][:length]
            if not tokens:
                tokens = [1]
            X[i, : len(tokens)] = tokens
        return torch.tensor(X), torch.tensor(
            frame["label"].eq("spam").to_numpy(), dtype=torch.long
        )

    X_train, y_train = encode(train)
    X_test, y_test = encode(test)
    return X_train, X_test, y_train, y_test, vocabulary
