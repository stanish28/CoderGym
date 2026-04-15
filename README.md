# PyTorch Task Extensions

This assignment extends the `MLtasks` collection with four new PyTorch classification tasks that follow the existing `pytorch_task_v1` style.

## Added Tasks

- `task_fashion_mnist.py`: MLP on Fashion-MNIST to demonstrate the dataset variation from MNIST.
- `task_mnist_adamw.py`: MLP on MNIST using `torch.optim.AdamW` to demonstrate optimizer variation.
- `task_mnist_dropout.py`: MLP on MNIST with `nn.Dropout(0.5)` to demonstrate regularization.
- `task_mnist_cnn.py`: CNN on MNIST to demonstrate architecture change from MLP to convolutional model.

## Run Instructions

```bash
python MLtasks/tasks/task_fashion_mnist.py
python MLtasks/tasks/task_mnist_adamw.py
python MLtasks/tasks/task_mnist_dropout.py
python MLtasks/tasks/task_mnist_cnn.py
```

## Exit Code Behavior

Each script returns exit code `0` on success (threshold passed) and `1` on failure (threshold not met).
