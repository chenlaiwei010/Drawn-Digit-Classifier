import torch
import torch.nn as nn

class MLP_Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.stack = nn.Sequential(nn.Linear(28*28, 512), 
                                    nn.ReLU(), nn.Linear(512, 512), 
                                    nn.ReLU(), nn.Linear(512, 10))
    def forward(self, x):
        x = self.flatten(x)
        return self.stack(x)
    def predict(self, x):
        self.eval()
        with torch.no_grad():
            if x.ndim == 2:
                x = x.unsqueeze(0)
            logits = self(x)
            return logits.argmax(dim=-1)

class CNN_Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.stack = nn.Sequential(nn.Conv2d(1, 6, 5), nn.ReLU(),
                                   nn.MaxPool2d(2, 2), nn.Conv2d(6, 16, 5),
                                   nn.ReLU(),
                                   nn.MaxPool2d(2, 2), nn.Flatten(), 
                                   nn.Linear(256, 120), nn.ReLU(), 
                                   nn.Linear(120, 84), nn.ReLU(), 
                                   nn.Linear(84, 10))
    def fix(self, x):
        if x.ndim == 2:
            return x.unsqueeze(0).unsqueeze(0)
        if x.ndim == 3:
            if x.shape == 1:
                return x.unsqueeze(0)
            return x.unsqueeze(1)
        if x.ndim == 4 and x.shape[0] == 1 and x.shape[1] > 1:
            return x.transpose(0, 1)
        return x
    def forward(self, x):
        return self.stack(self.fix(x))
    def predict(self, x):
        status = self.training
        self.eval()
        with torch.no_grad():
            logits = self(x)
        if status:
            self.train()
        return logits.argmax(dim = -1)
    