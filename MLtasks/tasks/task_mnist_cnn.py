# Homework 1 Extension Task - pytorch_task_v1
import json
import os
import random
import sys

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms


class CNNClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def get_task_metadata():
    return {
        "task_name": "mnist_cnn_classifier",
        "dataset": "MNIST",
        "threshold_accuracy": 0.90,
        "model": "CNN Conv-ReLU-Pool x2 + FC",
    }


def set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_dataloaders(batch_size=128, val_ratio=0.1, max_train_samples=25000):
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )
    full_train = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    val_size = int(len(full_train) * val_ratio)
    train_size = len(full_train) - val_size
    train_dataset, val_dataset = random_split(
        full_train,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )

    if max_train_samples < len(train_dataset):
        sampled_indices = train_dataset.indices[:max_train_samples]
        train_dataset = Subset(train_dataset.dataset, sampled_indices)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


def build_model():
    return CNNClassifier()


def train(model, train_loader, device, epochs=4, lr=1e-3):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        avg_loss = running_loss / len(train_loader)
        history.append(avg_loss)
        print(f"Epoch {epoch + 1}/{epochs} - loss: {avg_loss:.4f}")
    return history


def evaluate(model, data_loader, device):
    criterion = nn.CrossEntropyLoss()
    model.eval()
    total_loss = 0.0
    total = 0
    correct = 0
    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            total_loss += loss.item()
            predictions = torch.argmax(logits, dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
    return {"loss": total_loss / len(data_loader), "accuracy": correct / total}


def predict(model, data_loader, device):
    model.eval()
    all_predictions = []
    with torch.no_grad():
        for images, _ in data_loader:
            images = images.to(device)
            logits = model(images)
            all_predictions.extend(torch.argmax(logits, dim=1).cpu().tolist())
    return all_predictions


def save_artifacts(model, metrics, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(output_dir, "model.pth"))
    with open(os.path.join(output_dir, "metrics.json"), "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)


def main():
    set_seed(42)
    metadata = get_task_metadata()
    device = get_device()
    print(f"Using device: {device}")
    print(f"Task: {metadata['task_name']}")

    train_loader, val_loader = make_dataloaders()
    model = build_model().to(device)
    train_history = train(model, train_loader, device=device, epochs=4, lr=1e-3)
    train_metrics = evaluate(model, train_loader, device=device)
    val_metrics = evaluate(model, val_loader, device=device)

    final_accuracy = val_metrics["accuracy"]
    print(f"Final train accuracy: {train_metrics['accuracy'] * 100:.2f}%")
    print(f"Final validation accuracy: {final_accuracy * 100:.2f}%")

    output_dir = os.path.join(os.path.dirname(__file__), "output_task_mnist_cnn")
    save_artifacts(
        model,
        {
            "train_history": train_history,
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
        },
        output_dir,
    )

    passed = final_accuracy > metadata["threshold_accuracy"]
    print(
        f"Threshold check (> {metadata['threshold_accuracy'] * 100:.0f}%): "
        f"{'PASS' if passed else 'FAIL'}"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
