import torch
import torch.nn as nn
import copy
from preprocess import load_data
from model import MLPModel, create_sequential_model
from utils import evaluate_model, plot_loss, plot_initializations_comparison

def init_weights_gaussian(m):
    if isinstance(m, nn.Linear):
        torch.nn.init.normal_(m.weight, mean=0.0, std=0.1)
        if m.bias is not None:
            torch.nn.init.constant_(m.bias, 0.0)

def init_weights_constant(m):
    if isinstance(m, nn.Linear):
        torch.nn.init.constant_(m.weight, 0.05)
        if m.bias is not None:
            torch.nn.init.constant_(m.bias, 0.0)

def init_weights_xavier(m):
    if isinstance(m, nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            torch.nn.init.constant_(m.bias, 0.0)

def train_model(model, X_train, y_train, X_val, y_val, epochs=50, lr=0.01):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_train)
        loss = criterion(outputs, y_train)
        loss.backward()
        optimizer.step()
        
        # Validation
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val)
            val_loss = criterion(val_outputs, y_val)
            _, val_pred = torch.max(val_outputs, 1)
            val_acc = (val_pred == y_val).float().mean().item()
            
        history["train_loss"].append(loss.item())
        history["val_loss"].append(val_loss.item())
        history["val_acc"].append(val_acc)
        
    return history

def main():
    # 1. Sélection du device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [Device] Utilisation du device : {device} ===")
    
    # 2. Chargement des données
    X_train, X_val, X_test, y_train, y_val, y_test = load_data()
    
    # Envoyer sur le device
    X_train, y_train = X_train.to(device), y_train.to(device)
    X_val, y_val = X_val.to(device), y_val.to(device)
    X_test, y_test = X_test.to(device), y_test.to(device)
    
    print(f"Tailles des ensembles - Train: {X_train.shape[0]}, Val: {X_val.shape[0]}, Test: {X_test.shape[0]}")
    
    # 3. Illustration des deux manières de créer un MLP dans PyTorch
    print("\n--- 1. nn.Sequential vs Custom nn.Module ---")
    seq_model = create_sequential_model().to(device)
    custom_model = MLPModel().to(device)
    
    print("\n[nn.Sequential Structure]:")
    print(seq_model)
    print("\n[Custom nn.Module Structure]:")
    print(custom_model)
    
    # 4. Inspection des paramètres du modèle custom
    print("\n--- 2. Inspection des Paramètres et state_dict ---")
    print("\n[named_parameters()]:")
    for name, param in custom_model.named_parameters():
        print(f"Nom : {name:15s} | Taille : {str(list(param.shape)):15s} | Nécessite gradient : {param.requires_grad}")
        
    print("\n[state_dict() cles et tailles]:")
    for key, val in custom_model.state_dict().items():
        print(f"Clé : {key:15s} | Taille : {str(list(val.shape))}")
        
    # 5. Comparaison des stratégies d'initialisation
    print("\n--- 3. Comparaison des Stratégies d'Initialisation ---")
    init_strategies = {
        "Gaussian": init_weights_gaussian,
        "Constant": init_weights_constant,
        "Xavier": init_weights_xavier
    }
    
    results = {}
    best_val_acc = -1.0
    best_init = None
    best_model_weights = None
    
    for init_name, init_fn in init_strategies.items():
        print(f"Entraînement avec initialisation : {init_name}...")
        model_to_test = MLPModel().to(device)
        model_to_test.apply(init_fn)
        
        # Enregistrer un exemple de poids pour vérification théorique
        sample_w_before = model_to_test.fc1.weight[0][:5].detach().cpu().numpy()
        print(f"   Exemple de poids initiaux (fc1, neurone 0) : {sample_w_before}")
        
        history = train_model(model_to_test, X_train, y_train, X_val, y_val, epochs=50, lr=0.01)
        results[init_name] = history
        
        final_val_acc = history["val_acc"][-1]
        print(f"   Validation Accuracy finale : {final_val_acc:.4f}")
        
        if final_val_acc > best_val_acc:
            best_val_acc = final_val_acc
            best_init = init_name
            best_model_weights = copy.deepcopy(model_to_test.state_dict())
            
    print(f"\nMeilleure stratégie d'initialisation : {best_init} avec {best_val_acc:.4f} de précision en Validation.")
    
    # Sauvegarde des courbes comparatives
    plot_initializations_comparison(results)
    print("Graphique de comparaison sauvegardé sous 'results/mlp_init_comparison.png'.")
    
    # 6. Évaluation finale sur l'ensemble de Test avec le meilleur modèle
    print("\n--- 4. Évaluation sur l'Ensemble de Test ---")
    final_model = MLPModel().to(device)
    final_model.load_state_dict(best_model_weights)
    
    final_model.eval()
    with torch.no_grad():
        test_outputs = final_model(X_test)
        _, test_pred = torch.max(test_outputs, 1)
        
    metrics = evaluate_model(y_test, test_pred, title=f"MLP Final ({best_init} Init)")
    
    # 7. Sauvegarde du modèle
    model_save_path = "../models/best_mlp_model.pth"
    torch.save(final_model.state_dict(), model_save_path)
    print(f"Meilleur modèle MLP sauvegardé sous '{model_save_path}'.")
    
    # 8. Rechargement et vérification de la cohérence
    print("\n--- 5. Rechargement et Vérification de Cohérence ---")
    reloaded_model = MLPModel().to(device)
    reloaded_model.load_state_dict(torch.load(model_save_path, map_location=device))
    reloaded_model.eval()
    
    with torch.no_grad():
        reloaded_outputs = reloaded_model(X_test)
        _, reloaded_pred = torch.max(reloaded_outputs, 1)
        
    reloaded_acc = (reloaded_pred == y_test).float().mean().item()
    print(f"Vérification : Exactitude du modèle rechargé sur Test = {reloaded_acc:.4f}")
    assert abs(reloaded_acc - metrics["accuracy"]) < 1e-6, "Erreur : La précision du modèle rechargé diffère !"
    print("Cohérence validée avec succès ! Les prédictions du modèle sauvegardé et rechargé sont identiques.")

if __name__ == "__main__":
    main()