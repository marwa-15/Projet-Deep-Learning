import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_recall_fscore_support

def evaluate_model(y_true, y_pred, title="Model Evaluation"):
    """
    Calcule et affiche les métriques de performance détaillées :
    Accuracy, Precision, Recall, F1-Score et Matrice de Confusion.
    """
    y_true_cpu = y_true.cpu().numpy()
    y_pred_cpu = y_pred.cpu().numpy()
    
    acc = accuracy_score(y_true_cpu, y_pred_cpu)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true_cpu, y_pred_cpu, average="binary")
    cm = confusion_matrix(y_true_cpu, y_pred_cpu)
    
    print(f"\n=== {title} ===")
    print(f"Accuracy  : {acc:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1-Score  : {f1:.4f}")
    print("\nMatrice de Confusion :")
    print(cm)
    print("\nRapport de Classification Détaillé :")
    print(classification_report(y_true_cpu, y_pred_cpu, target_names=["Bénigne", "Maligne"]))
    
    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": cm
    }

def plot_loss(losses, save_path="../results/mlp_loss.png"):
    """
    Trace et sauvegarde la courbe de perte (loss).
    """
    plt.figure(figsize=(8, 5))
    plt.plot(losses, label="Perte d'entraînement", color="#1f77b4", linewidth=2)
    plt.xlabel("Époque")
    plt.ylabel("Perte")
    plt.title("Évolution de la Perte pendant l'Entraînement")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

def plot_initializations_comparison(results_dict, save_path="../results/mlp_init_comparison.png"):
    """
    Trace et sauvegarde le comparatif des stratégies d'initialisation.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    colors = {"Gaussian": "#d62728", "Constant": "#ff7f0e", "Xavier": "#2ca02c"}
    
    for init_name, history in results_dict.items():
        color = colors.get(init_name, None)
        ax1.plot(history["train_loss"], label=f"{init_name} (Loss)", color=color, linewidth=2)
        ax2.plot(history["val_acc"], label=f"{init_name} (Val Acc)", color=color, linestyle="--", linewidth=2)
        
    ax1.set_xlabel("Époque")
    ax1.set_ylabel("Perte (Loss)")
    ax1.set_title("Perte d'Entraînement par Initialisation")
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend()
    
    ax2.set_xlabel("Époque")
    ax2.set_ylabel("Précision Validation (Accuracy)")
    ax2.set_title("Exactitude de Validation par Initialisation")
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend()
    
    plt.suptitle("Comparaison des Stratégies d'Initialisation (MLP)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()