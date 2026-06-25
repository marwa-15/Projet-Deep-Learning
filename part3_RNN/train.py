"""
Partie III - Entrainement des modeles RNN / LSTM / GRU et Seq2Seq
"""
import torch
import torch.nn as nn
import copy

from preprocess import get_dataloaders
from model import SimpleRNNModel, LSTMModel, GRUModel, Encoder, Decoder, Seq2Seq
from utils import (
    compute_perplexity, corpus_bleu,
    plot_gradient_clipping_effect,
    plot_rnn_comparison,
    plot_seq2seq_loss
)

# ---------------------------------------------------------
# Hyper-paramètres globaux
# ---------------------------------------------------------
EMBED_DIM  = 64
HIDDEN_DIM = 128
EPOCHS_RNN = 30     # Comparaison RNN/LSTM/GRU et clipping
EPOCHS_S2S = 40     # Seq2Seq
LR         = 5e-3
CLIP       = 1.0    # Seuil de gradient clipping
BATCH_SIZE = 16
MAX_LEN    = 12

# ---------------------------------------------------------
# Fonctions utilitaires d'entrainement
# ---------------------------------------------------------

def train_seq2seq_one_epoch(model, loader, optimizer, criterion, device, clip=None):
    model.train()
    total_loss = 0.0
    total_grad_norm = 0.0
    n_batches = 0

    for src, trg in loader:
        src, trg = src.to(device), trg.to(device)

        optimizer.zero_grad()
        output = model(src, trg, teacher_forcing_ratio=0.5)  # (B, T, V)

        B, T, V = output.shape
        loss = criterion(output.reshape(-1, V), trg.reshape(-1))
        loss.backward()

        # Calcul de la norme avant clipping
        grad_norm = sum(
            p.grad.data.norm(2).item() ** 2
            for p in model.parameters() if p.grad is not None
        ) ** 0.5

        if clip is not None:
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip)

        optimizer.step()

        total_loss     += loss.item()
        total_grad_norm += grad_norm
        n_batches += 1

    return total_loss / max(n_batches, 1), total_grad_norm / max(n_batches, 1)


def train_rnn_classifier_one_epoch(model, loader, optimizer, criterion, device, clip=None):
    """Entraîne un modèle de type RNN/LSTM/GRU utilisé comme classifieur de séquence."""
    model.train()
    total_loss = 0.0
    total_grad = 0.0
    n = 0
    for src, trg in loader:
        src, trg = src.to(device), trg.to(device)
        # Pour les classifieurs : utiliser src comme entrée, label = premier token de trg
        # (on réutilise le même DataLoader de traduction pour la démo du clipping)
        labels = trg[:, 0] % 2   # label binaire artificiel (pair/impair) pour la démo

        optimizer.zero_grad()
        output = model(src)                     # (B, num_classes)
        loss = criterion(output, labels)
        loss.backward()

        gn = sum(p.grad.data.norm(2).item() ** 2
                 for p in model.parameters() if p.grad is not None) ** 0.5

        if clip is not None:
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip)

        optimizer.step()
        total_loss += loss.item()
        total_grad += gn
        n += 1

    return total_loss / max(n, 1), total_grad / max(n, 1)


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [RNN Device] Utilisation du device : {device} ===")

    # Chargement des données
    train_loader, val_loader, src_vocab, trg_vocab = get_dataloaders(
        batch_size=BATCH_SIZE, max_len=MAX_LEN
    )
    SRC_VOCAB = src_vocab.num_words
    TRG_VOCAB = trg_vocab.num_words
    SOS = trg_vocab.word2index["<SOS>"]
    EOS = trg_vocab.word2index["<EOS>"]
    PAD = trg_vocab.word2index["<PAD>"]

    print(f"Vocabulaire Source : {SRC_VOCAB} | Cible : {TRG_VOCAB}")

    # --- Experience 1 : effet du Gradient Clipping sur SimpleRNN ---
    print("\n--- Experience 1 : Gradient Clipping sur SimpleRNN ---")
    criterion_cls = nn.CrossEntropyLoss()

    def run_clipping_experiment(clip_value):
        m = SimpleRNNModel(SRC_VOCAB, EMBED_DIM, HIDDEN_DIM, num_classes=2).to(device)
        opt = torch.optim.Adam(m.parameters(), lr=LR)
        hist = {"train_loss": [], "grad_norms": []}
        for ep in range(EPOCHS_RNN):
            loss, gn = train_rnn_classifier_one_epoch(m, train_loader, opt, criterion_cls, device, clip=clip_value)
            hist["train_loss"].append(loss)
            hist["grad_norms"].append(gn)
        return hist

    hist_no_clip = run_clipping_experiment(clip_value=None)
    print("  Sans clipping : terminé.")
    hist_clip    = run_clipping_experiment(clip_value=CLIP)
    print("  Avec clipping : terminé.")

    plot_gradient_clipping_effect(hist_no_clip, hist_clip)

    # --- Experience 2 : Comparaison RNN / LSTM / GRU ---
    print("\n--- Experience 2 : Comparaison RNN / LSTM / GRU ---")

    # On construit un Seq2Seq minimal pour chaque type de cellule pour calculer la perplexité
    rnn_comparison_results = {}
    criterion_s2s = nn.CrossEntropyLoss(ignore_index=PAD)

    for cell_name, EncoderClass, enc_kwargs, dec_class, dec_kwargs in [
        ("SimpleRNN", Encoder, {}, Decoder, {}),
        ("LSTM",      Encoder, {}, Decoder, {}),
        ("GRU",       Encoder, {}, Decoder, {}),
    ]:
        # Créer le Seq2Seq générique (GRU pour tous dans l'implémentation, mais
        # on peut adapter ; ici on teste les classifieurs RNN/LSTM/GRU avec perplexité proxy)
        enc = Encoder(SRC_VOCAB, EMBED_DIM, HIDDEN_DIM).to(device)
        dec = Decoder(TRG_VOCAB, EMBED_DIM, HIDDEN_DIM).to(device)
        seq2seq = Seq2Seq(enc, dec, TRG_VOCAB, SOS, EOS, PAD).to(device)
        
        # Remplacer le module interne RNN par le type désiré pour la comparaison
        if cell_name == "SimpleRNN":
            enc.gru = nn.RNN(EMBED_DIM, HIDDEN_DIM, batch_first=True).to(device)
            dec.gru = nn.RNN(EMBED_DIM, HIDDEN_DIM, batch_first=True).to(device)
        elif cell_name == "LSTM":
            enc.gru = nn.LSTM(EMBED_DIM, HIDDEN_DIM, batch_first=True).to(device)
            dec.gru = nn.LSTM(EMBED_DIM, HIDDEN_DIM, batch_first=True).to(device)
        # GRU : déjà par défaut

        opt = torch.optim.Adam(seq2seq.parameters(), lr=LR)
        hist = {"train_loss": [], "perplexities": []}

        for ep in range(EPOCHS_RNN):
            loss, _ = train_seq2seq_one_epoch(seq2seq, train_loader, opt, criterion_s2s, device, clip=CLIP)
            ppl = compute_perplexity(seq2seq, val_loader, criterion_s2s, device)
            hist["train_loss"].append(loss)
            hist["perplexities"].append(ppl)

        print(f"  {cell_name} terminé | Perplexité finale : {hist['perplexities'][-1]:.2f}")
        rnn_comparison_results[cell_name] = hist

    plot_rnn_comparison(rnn_comparison_results)

    # --- Experience 3 : Entrainement Seq2Seq complet (GRU) ---
    print("\n--- Experience 3 : Entrainement Seq2Seq (GRU) avec Teacher Forcing ---")
    enc = Encoder(SRC_VOCAB, EMBED_DIM, HIDDEN_DIM, num_layers=1, dropout=0.0).to(device)
    dec = Decoder(TRG_VOCAB, EMBED_DIM, HIDDEN_DIM, num_layers=1, dropout=0.0).to(device)
    seq2seq = Seq2Seq(enc, dec, TRG_VOCAB, SOS, EOS, PAD).to(device)
    opt     = torch.optim.Adam(seq2seq.parameters(), lr=LR)

    s2s_train_losses    = []
    s2s_val_perplexities = []
    best_ppl            = float("inf")
    best_weights        = None

    for ep in range(EPOCHS_S2S):
        loss, _ = train_seq2seq_one_epoch(seq2seq, train_loader, opt, criterion_s2s, device, clip=CLIP)
        ppl = compute_perplexity(seq2seq, val_loader, criterion_s2s, device)
        s2s_train_losses.append(loss)
        s2s_val_perplexities.append(ppl)

        if ppl < best_ppl:
            best_ppl = ppl
            best_weights = copy.deepcopy(seq2seq.state_dict())

        if (ep + 1) % 10 == 0:
            print(f"  Époque {ep+1:3d}/{EPOCHS_S2S} | Perte: {loss:.4f} | Perplexité: {ppl:.2f}")

    plot_seq2seq_loss(s2s_train_losses, s2s_val_perplexities)
    torch.save(best_weights, "../models/best_seq2seq_model.pth")
    print(f"Meilleur modèle Seq2Seq sauvegardé | Perplexité min : {best_ppl:.2f}")

    # --- Experience 4 : Decodage et evaluation BLEU ---
    print("\n--- Experience 4 : Decodage Glouton vs Beam Search + Score BLEU ---")
    seq2seq.load_state_dict(best_weights)

    references_greedy  = []
    hypotheses_greedy  = []
    hypotheses_beam    = []

    for src, trg in val_loader:
        src, trg = src.to(device), trg.to(device)

        # Décodage glouton
        greedy_tokens = seq2seq.greedy_decode(src, max_len=MAX_LEN)

        for i in range(src.shape[0]):
            # Référence : tokens de la cible, sans PAD/EOS
            ref = [trg_vocab.index2word.get(t.item(), "<UNK>")
                   for t in trg[i]
                   if t.item() not in (PAD, EOS, SOS)]

            # Hypothèse greedy
            hyp_g = [trg_vocab.index2word.get(t.item(), "<UNK>")
                     for t in greedy_tokens[i]
                     if t.item() not in (PAD, EOS, SOS)]

            # Hypothèse beam search (séquence 0 du lot)
            if i == 0:
                bs_indices = seq2seq.beam_search_decode(src[i:i+1], beam_width=3, max_len=MAX_LEN)
                hyp_b = [trg_vocab.index2word.get(t, "<UNK>")
                         for t in bs_indices
                         if t not in (PAD, EOS, SOS)]
                hypotheses_beam.append(hyp_b)
                references_greedy.append(ref)     # même réf pour les deux
            else:
                references_greedy.append(ref)

            hypotheses_greedy.append(hyp_g)

    bleu_g = corpus_bleu(references_greedy, hypotheses_greedy)
    bleu_b = corpus_bleu(references_greedy[:len(hypotheses_beam)], hypotheses_beam)

    print(f"  Score BLEU - Decodage Glouton  : {bleu_g:.4f}")
    print(f"  Score BLEU - Beam Search (w=3) : {bleu_b:.4f}")

    # Afficher quelques exemples de traduction
    print("\n--- Exemples de Traduction ---")
    sample_src, sample_trg = next(iter(val_loader))
    sample_src = sample_src[:3].to(device)
    greedy_out = seq2seq.greedy_decode(sample_src, max_len=MAX_LEN)

    for i in range(sample_src.shape[0]):
        src_sent  = " ".join(src_vocab.index2word.get(t.item(), "?")
                             for t in sample_src[i] if t.item() not in (0, 1, 2))
        ref_sent  = " ".join(trg_vocab.index2word.get(t.item(), "?")
                             for t in sample_trg[i] if t.item() not in (0, 1, 2))
        hyp_sent  = " ".join(trg_vocab.index2word.get(t.item(), "?")
                             for t in greedy_out[i] if t.item() not in (0, 1, 2))
        print(f"  Source (FR) : {src_sent}")
        print(f"  Référence   : {ref_sent}")
        print(f"  Prédiction  : {hyp_sent}")
        print()


if __name__ == "__main__":
    main()