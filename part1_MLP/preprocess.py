import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_data():
    """
    Charge, nettoie, encode, normalise et sépare le dataset Breast Cancer Wisconsin
    en trois ensembles : Apprentissage (70%), Validation (15%) et Test (15%).
    """
    # 1. Charger le dataset
    df = pd.read_csv("../data/data.csv")
    
    # 2. Nettoyage des données
    # Supprimer l'identifiant et les colonnes vides (comme la colonne 'Unnamed: 32')
    df = df.drop(["id"], axis=1, errors="ignore")
    df = df.dropna(axis=1, how="all")
    
    # 3. Encodage de la variable cible : Maligne (M) -> 1, Bénigne (B) -> 0
    df["diagnosis"] = df["diagnosis"].map({"M": 1, "B": 0})
    
    # Séparation caractéristiques (X) et cible (y)
    y = df["diagnosis"]
    X = df.drop("diagnosis", axis=1)
    
    # 4. Séparation : 70% Train, 15% Validation, 15% Test
    # Étape 1 : Séparer 70% Train et 30% Temporaire
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    # Étape 2 : Séparer le Temporaire en 50% Val et 50% Test (soit 15% et 15% du total)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )
    
    # 5. Normalisation standard (StandardScaler) fit sur Train uniquement
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    # 6. Conversion en Tenseurs PyTorch
    X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32)
    X_val_t = torch.tensor(X_val_scaled, dtype=torch.float32)
    X_test_t = torch.tensor(X_test_scaled, dtype=torch.float32)
    
    y_train_t = torch.tensor(y_train.values, dtype=torch.long)
    y_val_t = torch.tensor(y_val.values, dtype=torch.long)
    y_test_t = torch.tensor(y_test.values, dtype=torch.long)
    
    return X_train_t, X_val_t, X_test_t, y_train_t, y_val_t, y_test_t