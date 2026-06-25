import torch
import torch.nn as nn

# =====================================================================
# 1. Modèle MLP de Référence pour Images
# =====================================================================
class SimpleMLP(nn.Module):
    """
    Réseau de neurones linéaire (MLP) pour la classification d'images 28x28.
    """
    def __init__(self, input_dim=784, num_classes=10):
        super(SimpleMLP, self).__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )
        
    def forward(self, x):
        return self.net(x)

# =====================================================================
# 2. Modèle CNN LeNet-5 Standard
# =====================================================================
class LeNet5(nn.Module):
    """
    Architecture LeNet-5 classique adaptée pour des images de taille 28x28.
    """
    def __init__(self, num_classes=10):
        super(LeNet5, self).__init__()
        self.features = nn.Sequential(
            # Conv1: input 1 canal, output 6, kernel 5x5, padding 2 (conserve 28x28)
            nn.Conv2d(1, 6, kernel_size=5, padding=2),
            nn.ReLU(),
            # Pool1: max-pooling 2x2, stride 2 (donne 14x14)
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Conv2: input 6, output 16, kernel 5x5, padding 0 (donne 10x10)
            nn.Conv2d(6, 16, kernel_size=5, padding=0),
            nn.ReLU(),
            # Pool2: max-pooling 2x2, stride 2 (donne 5x5)
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 5 * 5, 120),
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, num_classes)
        )
        
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# =====================================================================
# 3. Variantes pour l'Étude Comparative
# =====================================================================

class LeNet5_NoPadding(nn.Module):
    """
    Variante LeNet-5 sans padding sur la première couche de convolution (padding=0).
    """
    def __init__(self, num_classes=10):
        super(LeNet5_NoPadding, self).__init__()
        self.features = nn.Sequential(
            # Conv1: padding 0 (taille de sortie: 24x24)
            nn.Conv2d(1, 6, kernel_size=5, padding=0),
            nn.ReLU(),
            # Pool1: max-pooling 2x2, stride 2 (taille de sortie: 12x12)
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Conv2: kernel 5x5 (taille de sortie: 8x8)
            nn.Conv2d(6, 16, kernel_size=5),
            nn.ReLU(),
            # Pool2: max-pooling 2x2 (taille de sortie: 4x4)
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 4 * 4, 120),
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, num_classes)
        )
        
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

class LeNet5_Stride2(nn.Module):
    """
    Variante LeNet-5 avec un stride de 2 sur la première couche de convolution.
    """
    def __init__(self, num_classes=10):
        super(LeNet5_Stride2, self).__init__()
        self.features = nn.Sequential(
            # Conv1: stride 2, padding 2 (taille de sortie: 14x14)
            nn.Conv2d(1, 6, kernel_size=5, padding=2, stride=2),
            nn.ReLU(),
            # Pool1: max-pooling 2x2 (taille de sortie: 7x7)
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Conv2: kernel 3x3 (taille de sortie: 5x5) pour éviter une réduction excessive
            nn.Conv2d(6, 16, kernel_size=3, padding=0),
            nn.ReLU(),
            # Pool2: max-pooling 2x2 (taille de sortie: 2x2)
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 2 * 2, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, num_classes)
        )
        
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

class LeNet5_AvgPool(nn.Module):
    """
    Variante LeNet-5 utilisant l'Average Pooling à la place du Max Pooling.
    """
    def __init__(self, num_classes=10):
        super(LeNet5_AvgPool, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5, padding=2),
            nn.ReLU(),
            # Remplacement par Average Pooling
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.Conv2d(6, 16, kernel_size=5),
            nn.ReLU(),
            # Remplacement par Average Pooling
            nn.AvgPool2d(kernel_size=2, stride=2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 5 * 5, 120),
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, num_classes)
        )
        
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

class LeNet5_MoreFilters(nn.Module):
    """
    Variante LeNet-5 avec un nombre de filtres (canaux) plus important.
    """
    def __init__(self, num_classes=10):
        super(LeNet5_MoreFilters, self).__init__()
        self.features = nn.Sequential(
            # Augmentation du nombre de filtres : 1 -> 16 (au lieu de 6)
            nn.Conv2d(1, 16, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Augmentation : 16 -> 32 (au lieu de 16)
            nn.Conv2d(16, 32, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 5 * 5, 120),
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, num_classes)
        )
        
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

class LeNet5_With1x1(nn.Module):
    """
    Variante LeNet-5 intégrant une convolution 1x1 pour la réduction des canaux.
    """
    def __init__(self, num_classes=10):
        super(LeNet5_With1x1, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(6, 16, kernel_size=5),
            nn.ReLU(),
            # Convolution 1x1 pour réduire les canaux de 16 à 8 avant le pooling final
            nn.Conv2d(16, 8, kernel_size=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(8 * 5 * 5, 120),
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, num_classes)
        )
        
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

if __name__ == "__main__":
    # Test rapide des dimensions de sortie de chaque modèle
    x = torch.randn(2, 1, 28, 28)
    
    models = {
        "SimpleMLP": SimpleMLP(),
        "LeNet5": LeNet5(),
        "LeNet5_NoPadding": LeNet5_NoPadding(),
        "LeNet5_Stride2": LeNet5_Stride2(),
        "LeNet5_AvgPool": LeNet5_AvgPool(),
        "LeNet5_MoreFilters": LeNet5_MoreFilters(),
        "LeNet5_With1x1": LeNet5_With1x1()
    }
    
    print("Vérification des dimensions de sortie pour un tenseur (2, 1, 28, 28) :")
    for name, model in models.items():
        out = model(x)
        print(f"  - {name:20s} : shape de sortie = {list(out.shape)}")