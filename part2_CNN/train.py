import torch
import torch.nn as nn
import copy
from preprocess import load_data
from model import SimpleMLP, LeNet5, LeNet5_NoPadding, LeNet5_Stride2, LeNet5_AvgPool, LeNet5_MoreFilters, LeNet5_With1x1
from utils import evaluate_model, plot_model_comparison, visualize_feature_maps
from custom_ops import compare_with_pytorch

def train_one_model(model, train_loader, val_loader, epochs=10, lr=0.002, device="cpu"):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * X_batch.size(0)
            
        epoch_loss = running_loss / len(train_loader.dataset)
        
        # Validation
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for X_val, y_val in val_loader:
                X_val, y_val = X_val.to(device), y_val.to(device)
                outputs = model(X_val)
                loss = criterion(outputs, y_val)
                val_loss += loss.item() * X_val.size(0)
                
                _, preds = torch.max(outputs, 1)
                correct += (preds == y_val).sum().item()
                total += y_val.size(0)
                
        epoch_val_loss = val_loss / len(val_loader.dataset)
        epoch_val_acc = correct / total
        
        history["train_loss"].append(epoch_loss)
        history["val_loss"].append(epoch_val_loss)
        history["val_acc"].append(epoch_val_acc)
        
    return history

def main():
    # 0. Comparer les opérations manuelles avec PyTorch
    compare_with_pytorch()
    
    # 1. Sélection du device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [Vision Device] Utilisation du device : {device} ===")
    
    # 2. Chargement des données
    train_loader, val_loader, test_loader = load_data(batch_size=128)
    
    # 3. Définition des modèles à comparer
    models_to_test = {
        "Baseline_MLP": SimpleMLP(),
        "LeNet5_Standard": LeNet5(),
        "LeNet5_NoPadding": LeNet5_NoPadding(),
        "LeNet5_Stride2": LeNet5_Stride2(),
        "LeNet5_AvgPool": LeNet5_AvgPool(),
        "LeNet5_MoreFilters": LeNet5_MoreFilters(),
        "LeNet5_With1x1": LeNet5_With1x1()
    }
    
    epochs = 12
    results = {}
    best_val_acc = -1.0
    best_model_name = None
    best_model_weights = None
    
    print(f"\n--- Début de l'entraînement des modèles ({epochs} époques par modèle) ---")
    for name, model in models_to_test.items():
        print(f"Entraînement de : {name}...")
        model = model.to(device)
        
        # Initialisation Xavier pour toutes les couches linéaires/conv
        for layer in model.modules():
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(layer.weight)
                if layer.bias is not None:
                    nn.init.constant_(layer.bias, 0.0)
                    
        history = train_one_model(model, train_loader, val_loader, epochs=epochs, lr=0.002, device=device)
        results[name] = history
        
        final_val_acc = history["val_acc"][-1]
        print(f"  -> Validation Accuracy finale : {final_val_acc:.4f} | Perte finale : {history['train_loss'][-1]:.4f}")
        
        if final_val_acc > best_val_acc:
            best_val_acc = final_val_acc
            best_model_name = name
            best_model_weights = copy.deepcopy(model.state_dict())
            
    print(f"\nMeilleure architecture de vision : {best_model_name} avec {best_val_acc:.4f} d'exactitude en Validation.")
    
    # Sauvegarde des graphiques de comparaison d'architectures
    plot_model_comparison(results, save_path="../results/cnn_architecture_comparison.png")
    print("Graphique de comparaison sauvegardé sous 'results/cnn_architecture_comparison.png'.")
    
    # 4. Évaluation finale du meilleur modèle sur le Test Set
    print(f"\n--- Évaluation finale du meilleur modèle ({best_model_name}) sur le Test Set ---")
    
    # Instancier la classe du meilleur modèle
    if "MLP" in best_model_name:
        best_model = SimpleMLP().to(device)
    elif "NoPadding" in best_model_name:
        best_model = LeNet5_NoPadding().to(device)
    elif "Stride2" in best_model_name:
        best_model = LeNet5_Stride2().to(device)
    elif "AvgPool" in best_model_name:
        best_model = LeNet5_AvgPool().to(device)
    elif "MoreFilters" in best_model_name:
        best_model = LeNet5_MoreFilters().to(device)
    elif "With1x1" in best_model_name:
        best_model = LeNet5_With1x1().to(device)
    else:
        best_model = LeNet5().to(device)
        
    best_model.load_state_dict(best_model_weights)
    best_model.eval()
    
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for X_test, y_test in test_loader:
            X_test, y_test = X_test.to(device), y_test.to(device)
            outputs = best_model(X_test)
            _, preds = torch.max(outputs, 1)
            all_preds.append(preds)
            all_targets.append(y_test)
            
    all_preds = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)
    
    metrics = evaluate_model(all_targets, all_preds, title=f"Test Set - {best_model_name}")
    
    # Sauvegarde du meilleur modèle de vision
    model_save_path = "../models/best_cnn_model.pth"
    torch.save(best_model_weights, model_save_path)
    print(f"Poids du meilleur modèle de vision sauvegardés sous '{model_save_path}'.")
    
    # 5. Visualisation des cartes de caractéristiques
    # On prend une image du dataset de test (par exemple, la première)
    sample_image, sample_label = test_loader.dataset[0]
    sample_image = sample_image.unsqueeze(0).to(device) # shape: (1, 1, 28, 28)
    
    # On utilise le modèle LeNet-5 standard entraîné pour la visualisation
    viz_model = models_to_test["LeNet5_Standard"]
    visualize_feature_maps(viz_model, sample_image, save_path="../results/cnn_feature_maps.png")
    
if __name__ == "__main__":
    main()