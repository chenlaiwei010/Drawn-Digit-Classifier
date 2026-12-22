import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import numpy as np

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

def load_mnist_images(filename):
    data = np.fromfile(filename, dtype = np.uint8, offset = 16)
    return torch.from_numpy(data).reshape(-1, 28, 28)

def load_mnist_labels(filename):
    data = np.fromfile(filename, dtype = np.uint8, offset = 8)
    return torch.from_numpy(data)

class MLP_Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(nn.Linear(28*28, 512), 
                                               nn.ReLU(), nn.Linear(512, 512), 
                                               nn.ReLU(), nn.Linear(512, 10))
    def forward(self, x):
        x = self.flatten(x)
        return self.linear_relu_stack(x)
    def predict(self, x):
        self.eval()
        with torch.no_grad():
            if x.ndim == 2:
                x = x.unsqueeze(0)
            logits = self(x)
            return logits.argmax(dim=-1)
        
X_train = load_mnist_images("train_test_data/train-images.idx3-ubyte")
X_train = torch.where(X_train > 127, 255, 0).to(X_train.dtype)
X_train = X_train.to(device = device, dtype = torch.float32) / 255.0
y_train = load_mnist_labels("train_test_data/train-labels.idx1-ubyte")
y_train = y_train.to(device = device, dtype = torch.long)

X_test = load_mnist_images("train_test_data/t10k-images.idx3-ubyte")
X_test = torch.where(X_test > 127, 255, 0).to(X_test.dtype)
X_test = X_test.to(device = device, dtype = torch.float32) / 255.0
y_test = load_mnist_labels("train_test_data/t10k-labels.idx1-ubyte")
y_test = y_test.to(device = device, dtype = torch.long)

train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size = 128, shuffle = True)
test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size = 256, shuffle = False)

model = MLP_Network().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr = 1e-3)

model.train()
for epoch in range(3):
    for features, labels in train_loader:
        features = features.to(device = device)
        labels = labels.to(device = device)
        optimizer.zero_grad(set_to_none = True)
        outputs = model(features)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

torch.save(model.state_dict(), "mlp_params.pth")