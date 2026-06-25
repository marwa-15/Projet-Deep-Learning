import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

class SyntheticShapeDataset(Dataset):
    """
    Dataset synthétique d'images de 28x28 pixels représentant 10 formes géométriques.
    Parfait pour la vision par ordinateur, sans nécessiter de connexion internet.
    """
    def __init__(self, num_samples=1000, size=28, seed=42):
        np.random.seed(seed)
        self.size = size
        self.data = []
        self.labels = []
        
        # Classes de formes géométriques :
        # 0: Ligne horizontale
        # 1: Ligne verticale
        # 2: Diagonale principale
        # 3: Diagonale secondaire
        # 4: Croix (+)
        # 5: Lettre X
        # 6: Carré plein
        # 7: Carré vide
        # 8: Cercle plein
        # 9: Cercle vide
        
        for _ in range(num_samples):
            label = np.random.randint(0, 10)
            img = np.zeros((size, size), dtype=np.float32)
            noise_level = 0.12
            
            if label == 0:  # Ligne horizontale
                y = np.random.randint(4, size - 4)
                img[y-1:y+2, :] = 1.0
            elif label == 1:  # Ligne verticale
                x = np.random.randint(4, size - 4)
                img[:, x-1:x+2] = 1.0
            elif label == 2:  # Diagonale principale
                offset = np.random.randint(-4, 5)
                for i in range(size):
                    j = i + offset
                    if 0 <= j < size:
                        img[i, j] = 1.0
                        if i+1 < size: img[i+1, j] = 1.0
                        if j+1 < size: img[i, j+1] = 1.0
            elif label == 3:  # Diagonale secondaire
                offset = np.random.randint(-4, 5)
                for i in range(size):
                    j = size - 1 - i + offset
                    if 0 <= j < size:
                        img[i, j] = 1.0
                        if i+1 < size: img[i+1, j] = 1.0
                        if j-1 >= 0: img[i, j-1] = 1.0
            elif label == 4:  # Croix (+)
                cx, cy = np.random.randint(8, size - 8, size=2)
                img[cy-1:cy+2, cx-5:cx+6] = 1.0
                img[cy-5:cy+6, cx-1:cx+2] = 1.0
            elif label == 5:  # Lettre X
                cx, cy = np.random.randint(8, size - 8, size=2)
                for d in range(-5, 6):
                    img[cy+d, cx+d] = 1.0
                    img[cy+d, cx-d] = 1.0
            elif label == 6:  # Carré plein
                cx, cy = np.random.randint(8, size - 8, size=2)
                r = np.random.randint(3, 6)
                img[cy-r:cy+r+1, cx-r:cx+r+1] = 1.0
            elif label == 7:  # Carré vide
                cx, cy = np.random.randint(8, size - 8, size=2)
                r = np.random.randint(4, 6)
                img[cy-r:cy-r+2, cx-r:cx+r+1] = 1.0
                img[cy+r-1:cy+r+1, cx-r:cx+r+1] = 1.0
                img[cy-r:cy+r+1, cx-r:cx-r+2] = 1.0
                img[cy-r:cy+r+1, cx+r-1:cx+r] = 1.0
            elif label == 8:  # Cercle plein
                cx, cy = np.random.randint(8, size - 8, size=2)
                r = np.random.randint(3, 6)
                for y in range(size):
                    for x in range(size):
                        if (x - cx)**2 + (y - cy)**2 <= r**2:
                            img[y, x] = 1.0
            elif label == 9:  # Cercle vide
                cx, cy = np.random.randint(8, size - 8, size=2)
                r = np.random.randint(4, 6)
                for y in range(size):
                    for x in range(size):
                        dist2 = (x - cx)**2 + (y - cy)**2
                        if (r-1.5)**2 <= dist2 <= (r+0.5)**2:
                            img[y, x] = 1.0
                            
            # Bruit gaussien
            img += np.random.normal(0, noise_level, img.shape)
            img = np.clip(img, 0.0, 1.0)
            
            # Normalisation (centrage et réduction approximatifs)
            img = (img - 0.20) / 0.35
            
            self.data.append(img)
            self.labels.append(label)
            
        self.data = np.array(self.data, dtype=np.float32)
        self.labels = np.array(self.labels, dtype=np.int64)
        
    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, idx):
        x = torch.tensor(self.data[idx], dtype=torch.float32).unsqueeze(0) # (1, 28, 28)
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y

def load_data(batch_size=64):
    """
    Génère et retourne les DataLoaders pour les ensembles d'apprentissage (3000),
    de validation (1000) et de test (1000).
    """
    train_dataset = SyntheticShapeDataset(num_samples=3000, seed=42)
    val_dataset = SyntheticShapeDataset(num_samples=1000, seed=142)
    test_dataset = SyntheticShapeDataset(num_samples=1000, seed=242)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader

if __name__ == "__main__":
    train_loader, val_loader, test_loader = load_data()
    print("Dataset géometrique synthétique généré et chargé avec succès !")
    for X, y in train_loader:
        print(f"Forme des images du lot : {X.shape}")
        print(f"Forme des labels du lot : {y.shape}")
        print(f"Exemple de label : {y[0].item()}")
        break