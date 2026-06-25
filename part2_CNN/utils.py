import torch
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report, precision_recall_fscore_support

def evaluate_model(y_true, y_pred, title="Model Evaluation", num_classes=10):
    """
    Calcule et affiche les métriques de performance détaillées pour la classification multiclasse.
    """
    y_true_cpu = y_true.cpu().numpy()
    y_pred_cpu = y_pred.cpu().numpy()
    
    acc = np.mean(y_true_cpu == y_pred_cpu)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true_cpu, y_pred_cpu, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true_cpu, y_pred_cpu)
    
    print(f"\n=== {title} ===")
    print(f"Accuracy  : {acc:.4f}")
    print(f"Precision (Macro) : {precision:.4f}")
    print(f"Recall (Macro)    : {recall:.4f}")
    print(f"F1-Score (Macro)  : {f1:.4f}")
    
    print("\nMatrice de Confusion :")
    print(cm)
    
    print("\nRapport de Classification :")
    print(classification_report(y_true_cpu, y_pred_cpu, zero_division=0))
    
    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": cm
    }

def plot_loss(losses, save_path="../results/cnn_loss.png"):
    """
    Trace et sauvegarde la courbe de perte.
    """
    plt.figure(figsize=(8, 5))
    plt.plot(losses, label="Perte d'entraînement", color="#1f77b4", linewidth=2)
    plt.xlabel("Époque")
    plt.ylabel("Perte (Cross Entropy)")
    plt.title("Évolution de la Perte - CNN")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

def plot_model_comparison(results_dict, save_path="../results/cnn_architecture_comparison.png"):
    """
    Trace et sauvegarde la comparaison de précision (accuracy) et de perte de validation
    entre les différentes configurations de CNN et de MLP.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    for name, history in results_dict.items():
        ax1.plot(history["train_loss"], label=f"{name}", linewidth=2)
        ax2.plot(history["val_acc"], label=f"{name}", linewidth=2)
        
    ax1.set_xlabel("Époque")
    ax1.set_ylabel("Perte d'Entraînement")
    ax1.set_title("Courbes de Perte d'Entraînement")
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    ax2.set_xlabel("Époque")
    ax2.set_ylabel("Exactitude de Validation (Accuracy)")
    ax2.set_title("Exactitude de Validation par Modèle")
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    plt.suptitle("Comparaison des Architectures sur le Dataset d'Images Synthétiques", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

def visualize_feature_maps(model, image, save_path="../results/feature_maps.png"):
    """
    Extrait et visualise les cartes de caractéristiques (feature maps)
    des première et deuxième couches de convolution de LeNet5 pour une image donnée.
    image: tenseur de taille (1, 1, 28, 28)
    """
    model.eval()
    with torch.no_grad():
        # Extraction de la première convolution + activation
        conv1_layer = model.features[0]
        relu1_layer = model.features[1]
        pool1_layer = model.features[2]
        
        # Passage dans la première couche
        x1 = conv1_layer(image)
        a1 = relu1_layer(x1)  # shape (1, 6, 28, 28)
        
        # Passage dans le premier pooling et la deuxième conv + activation
        x2 = pool1_layer(a1)
        conv2_layer = model.features[3]
        relu2_layer = model.features[4]
        
        x3 = conv2_layer(x2)
        a2 = relu2_layer(x3)  # shape (1, 16, 10, 10)
        
    a1 = a1.cpu().squeeze(0)  # shape (6, 28, 28)
    a2 = a2.cpu().squeeze(0)  # shape (16, 10, 10)
    image_np = image.cpu().squeeze().numpy()
    
    fig, axes = plt.subplots(3, 8, figsize=(16, 6))
    
    # Ligne 1 : Image originale et Conv1 (6 filtres)
    axes[0, 0].imshow(image_np, cmap='gray')
    axes[0, 0].set_title("Original")
    axes[0, 0].axis('off')
    
    for i in range(6):
        axes[0, i+1].imshow(a1[i].numpy(), cmap='viridis')
        axes[0, i+1].set_title(f"Conv1-F{i}")
        axes[0, i+1].axis('off')
        
    # Désactiver les cases vides de la première ligne
    axes[0, 7].axis('off')
    
    # Lignes 2 et 3 : Conv2 (16 filtres)
    for i in range(16):
        row = 1 + i // 8
        col = i % 8
        axes[row, col].imshow(a2[i].numpy(), cmap='plasma')
        axes[row, col].set_title(f"Conv2-F{i}")
        axes[row, col].axis('off')
        
    plt.suptitle("Visualisation des Cartes de Caractéristiques (Feature Maps LeNet-5)", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Cartes de caractéristiques sauvegardées sous '{save_path}'.")