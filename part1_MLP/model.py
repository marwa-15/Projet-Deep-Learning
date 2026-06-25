import torch
import torch.nn as nn


# ==================================================
# Version 1 : nn.Sequential
# ==================================================

def create_sequential_model():

    model = nn.Sequential(

        nn.Linear(30, 16),
        nn.ReLU(),

        nn.Linear(16, 8),
        nn.ReLU(),

        nn.Linear(8, 2)

    )

    return model


# ==================================================
# Version 2 : Classe personnalisée (nn.Module)
# ==================================================

class MLPModel(nn.Module):

    def __init__(self):

        super(MLPModel, self).__init__()

        self.fc1 = nn.Linear(30, 16)

        self.relu1 = nn.ReLU()

        self.fc2 = nn.Linear(16, 8)

        self.relu2 = nn.ReLU()

        self.fc3 = nn.Linear(8, 2)

    def forward(self, x):

        x = self.fc1(x)

        x = self.relu1(x)

        x = self.fc2(x)

        x = self.relu2(x)

        x = self.fc3(x)

        return x