import torch
import matplotlib.pyplot as plt
import numpy as np
import math

# =====================================================================
# 1. Calcul de la Perplexité
# =====================================================================

def compute_perplexity(model, data_loader, criterion, device):
    """
    Calcule la perplexité du modèle sur un DataLoader.
    Perplexité = exp(cross_entropy_loss moyenne)
    Une perplexité de N signifie que le modèle est aussi incertain
    qu'un choix uniforme sur N tokens.
    """
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        for src, trg in data_loader:
            src, trg = src.to(device), trg.to(device)
            output = model(src, trg, teacher_forcing_ratio=0.0)  # (batch, trg_len, vocab)
            batch, trg_len, vocab_size = output.shape
            output_flat = output.reshape(-1, vocab_size)
            trg_flat = trg.reshape(-1)
            loss = criterion(output_flat, trg_flat)
            # Ne compter que les tokens non-PAD
            mask = (trg_flat != 0).float()
            total_loss += (loss * mask).sum().item()
            total_tokens += mask.sum().item()

    avg_loss = total_loss / max(total_tokens, 1)
    perplexity = math.exp(min(avg_loss, 20))  # Limiter pour éviter overflow
    return perplexity


# =====================================================================
# 2. Calcul du score BLEU (simplifié)
# =====================================================================

def bleu_score(reference_tokens, hypothesis_tokens, max_n=4):
    """
    Calcule le score BLEU simplifié pour une paire de phrases.
    reference_tokens : list de mots de référence
    hypothesis_tokens : list de mots générés par le modèle
    Retourne un score entre 0 et 1.
    """
    from collections import Counter

    if len(hypothesis_tokens) == 0:
        return 0.0

    # Pénalité de brièveté (Brevity Penalty)
    bp = min(1.0, math.exp(1 - len(reference_tokens) / max(len(hypothesis_tokens), 1)))

    scores = []
    for n in range(1, max_n + 1):
        ref_ngrams = Counter(
            tuple(reference_tokens[i:i+n]) for i in range(len(reference_tokens) - n + 1)
        )
        hyp_ngrams = Counter(
            tuple(hypothesis_tokens[i:i+n]) for i in range(len(hypothesis_tokens) - n + 1)
        )
        if not hyp_ngrams:
            scores.append(0.0)
            continue
        # Nombre de n-grammes correspondants (clipped)
        matches = sum(min(count, ref_ngrams.get(ng, 0)) for ng, count in hyp_ngrams.items())
        precision = matches / max(sum(hyp_ngrams.values()), 1)
        scores.append(precision)

    if any(s == 0 for s in scores):
        return 0.0

    log_avg = sum(math.log(s) for s in scores) / max_n
    return bp * math.exp(log_avg)


def corpus_bleu(references, hypotheses, max_n=4):
    """
    Score BLEU moyen sur tout un corpus.
    """
    scores = [bleu_score(ref, hyp, max_n) for ref, hyp in zip(references, hypotheses)]
    return np.mean(scores) if scores else 0.0


# =====================================================================
# 3. Visualisation : courbes de perte avec et sans gradient clipping
# =====================================================================

def plot_gradient_clipping_effect(history_no_clip, history_clip,
                                   save_path="../results/rnn_gradient_clipping.png"):
    """
    Compare les courbes de perte avec et sans gradient clipping.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history_no_clip["train_loss"], color="#d62728", linewidth=2, label="Sans clipping")
    axes[0].plot(history_clip["train_loss"],    color="#2ca02c", linewidth=2, label="Avec clipping")
    axes[0].set_title("Effet du Gradient Clipping – Perte d'Entraînement")
    axes[0].set_xlabel("Époque")
    axes[0].set_ylabel("Perte")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.6)

    axes[1].plot(history_no_clip["grad_norms"], color="#d62728", linewidth=1.5, alpha=0.8,
                 label="Norme du gradient (sans clipping)")
    axes[1].plot(history_clip["grad_norms"],    color="#2ca02c", linewidth=1.5, alpha=0.8,
                 label="Norme du gradient (avec clipping)")
    axes[1].axhline(y=1.0, color="#ff7f0e", linestyle="--", label="Seuil de clipping (1.0)")
    axes[1].set_title("Norme du Gradient par Époque")
    axes[1].set_xlabel("Époque")
    axes[1].set_ylabel("Norme L2 du Gradient")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.6)

    plt.suptitle("Analyse du Gradient Clipping sur RNN Simple", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Graphique gradient clipping sauvegardé sous '{save_path}'.")


# =====================================================================
# 4. Visualisation : comparaison RNN / LSTM / GRU
# =====================================================================

def plot_rnn_comparison(results_dict, save_path="../results/rnn_model_comparison.png"):
    """
    Compare les courbes de perte d'entraînement de SimpleRNN, LSTM et GRU.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    colors = {"SimpleRNN": "#d62728", "LSTM": "#1f77b4", "GRU": "#2ca02c"}

    for name, hist in results_dict.items():
        c = colors.get(name, None)
        ax1.plot(hist["train_loss"], color=c, linewidth=2, label=f"{name}")
        ax2.plot(hist["perplexities"], color=c, linewidth=2, linestyle="--", label=f"{name}")

    ax1.set_title("Perte d'Entraînement – RNN / LSTM / GRU")
    ax1.set_xlabel("Époque")
    ax1.set_ylabel("Perte (Cross Entropy)")
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.6)

    ax2.set_title("Perplexité de Validation – RNN / LSTM / GRU")
    ax2.set_xlabel("Époque")
    ax2.set_ylabel("Perplexité")
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.6)

    plt.suptitle("Comparaison des Architectures Récurrentes", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Graphique comparaison récurrente sauvegardé sous '{save_path}'.")


# =====================================================================
# 5. Visualisation : courbe de perte Seq2Seq
# =====================================================================

def plot_seq2seq_loss(train_losses, val_perplexities,
                      save_path="../results/seq2seq_training.png"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(train_losses, color="#9467bd", linewidth=2)
    ax1.set_title("Perte d'Entraînement – Seq2Seq")
    ax1.set_xlabel("Époque")
    ax1.set_ylabel("Perte (Cross Entropy)")
    ax1.grid(True, linestyle="--", alpha=0.6)

    ax2.plot(val_perplexities, color="#8c564b", linewidth=2, linestyle="--")
    ax2.set_title("Perplexité de Validation – Seq2Seq")
    ax2.set_xlabel("Époque")
    ax2.set_ylabel("Perplexité")
    ax2.grid(True, linestyle="--", alpha=0.6)

    plt.suptitle("Entraînement du Modèle Seq2Seq (GRU Encodeur–Décodeur)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Graphique Seq2Seq sauvegardé sous '{save_path}'.")