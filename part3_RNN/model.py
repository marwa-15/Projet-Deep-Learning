import torch
import torch.nn as nn
import torch.nn.functional as F

# =====================================================================
# Partie A – Modèles de Classification de Séquences
# (comparaison RNN simple, LSTM, GRU sur la même tâche)
# =====================================================================

class SimpleRNNModel(nn.Module):
    """
    Réseau récurrent simple (Elman RNN) pour la classification de séquences.
    Souffre typiquement du problème de disparition du gradient sur de longues séquences.
    """
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_classes, num_layers=1, dropout=0.0):
        super(SimpleRNNModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.rnn = nn.RNN(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        # x: (batch, seq_len)
        emb = self.embedding(x)                 # (batch, seq_len, embed_dim)
        out, _ = self.rnn(emb)                  # out: (batch, seq_len, hidden_dim)
        last_hidden = out[:, -1, :]             # Dernier pas de temps
        return self.fc(last_hidden)             # (batch, num_classes)


class LSTMModel(nn.Module):
    """
    Réseau LSTM à portes – résout la disparition du gradient grâce
    aux cellules de mémoire à long terme et aux portes d'oubli/entrée/sortie.
    """
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_classes, num_layers=1, dropout=0.0):
        super(LSTMModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        emb = self.embedding(x)
        out, (h_n, c_n) = self.lstm(emb)
        last_hidden = out[:, -1, :]
        return self.fc(last_hidden)


class GRUModel(nn.Module):
    """
    Réseau GRU (Gated Recurrent Unit) – alternative simplifiée au LSTM
    avec deux portes (mise à jour et réinitialisation), souvent aussi
    performant avec moins de paramètres.
    """
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_classes, num_layers=1, dropout=0.0):
        super(GRUModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.gru = nn.GRU(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        emb = self.embedding(x)
        out, _ = self.gru(emb)
        last_hidden = out[:, -1, :]
        return self.fc(last_hidden)


# =====================================================================
# Partie B – Architecture Seq2Seq (Encodeur–Décodeur)
# =====================================================================

class Encoder(nn.Module):
    """
    Encodeur récurrent (GRU) qui lit la séquence source et produit
    un vecteur de contexte (hidden state final).
    """
    def __init__(self, input_vocab_size, embed_dim, hidden_dim, num_layers=1, dropout=0.3):
        super(Encoder, self).__init__()
        self.embedding = nn.Embedding(input_vocab_size, embed_dim, padding_idx=0)
        self.gru = nn.GRU(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, src):
        # src: (batch, src_len)
        emb = self.dropout(self.embedding(src))  # (batch, src_len, embed_dim)
        outputs, hidden = self.gru(emb)
        # hidden: (num_layers, batch, hidden_dim)
        return outputs, hidden


class Decoder(nn.Module):
    """
    Décodeur récurrent (GRU) qui génère la séquence cible token par token
    en utilisant le vecteur de contexte de l'encodeur.
    """
    def __init__(self, output_vocab_size, embed_dim, hidden_dim, num_layers=1, dropout=0.3):
        super(Decoder, self).__init__()
        self.embedding = nn.Embedding(output_vocab_size, embed_dim, padding_idx=0)
        self.gru = nn.GRU(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.fc_out = nn.Linear(hidden_dim, output_vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tgt_token, hidden):
        # tgt_token: (batch,) -> unsqueeze -> (batch, 1)
        tgt_token = tgt_token.unsqueeze(1)
        emb = self.dropout(self.embedding(tgt_token))   # (batch, 1, embed_dim)
        output, hidden = self.gru(emb, hidden)          # output: (batch, 1, hidden_dim)
        prediction = self.fc_out(output.squeeze(1))     # (batch, output_vocab_size)
        return prediction, hidden


class Seq2Seq(nn.Module):
    """
    Architecture Seq2Seq complète : Encodeur–Décodeur.
    Implémente le Teacher Forcing pendant l'entraînement.
    """
    def __init__(self, encoder, decoder, target_vocab_size, sos_idx, eos_idx, pad_idx):
        super(Seq2Seq, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.target_vocab_size = target_vocab_size
        self.sos_idx = sos_idx
        self.eos_idx = eos_idx
        self.pad_idx = pad_idx

    def forward(self, src, trg, teacher_forcing_ratio=0.5):
        """
        src: (batch, src_len)
        trg: (batch, trg_len)  incluant <EOS> mais pas <SOS>
        """
        batch_size = src.shape[0]
        trg_len = trg.shape[1]

        # Stocker toutes les prédictions à chaque pas de temps
        outputs = torch.zeros(batch_size, trg_len, self.target_vocab_size).to(src.device)

        # Encodage
        _, hidden = self.encoder(src)

        # Premier token en entrée du décodeur : <SOS>
        dec_input = torch.full((batch_size,), self.sos_idx, dtype=torch.long).to(src.device)

        for t in range(trg_len):
            prediction, hidden = self.decoder(dec_input, hidden)
            outputs[:, t, :] = prediction

            # Teacher Forcing : utiliser la vraie cible ou la prédiction du modèle
            use_teacher = torch.rand(1).item() < teacher_forcing_ratio
            top1 = prediction.argmax(dim=1)
            dec_input = trg[:, t] if use_teacher else top1

        return outputs

    def greedy_decode(self, src, max_len=12):
        """
        Décodage glouton : à chaque pas, choisit le token le plus probable.
        """
        self.eval()
        with torch.no_grad():
            _, hidden = self.encoder(src)
            dec_input = torch.full((src.shape[0],), self.sos_idx, dtype=torch.long).to(src.device)
            decoded_tokens = []
            for _ in range(max_len):
                prediction, hidden = self.decoder(dec_input, hidden)
                top1 = prediction.argmax(dim=1)
                decoded_tokens.append(top1)
                dec_input = top1
            return torch.stack(decoded_tokens, dim=1)  # (batch, max_len)

    def beam_search_decode(self, src, beam_width=3, max_len=12):
        """
        Décodage Beam Search pour la première séquence du lot.
        Maintient les `beam_width` séquences les plus probables à chaque étape.
        Retourne la meilleure séquence décodée.
        """
        self.eval()
        with torch.no_grad():
            src_single = src[0:1]  # Traiter la première séquence du lot
            _, hidden = self.encoder(src_single)

            # Chaque faisceau : (score_log, [token_ids], hidden_state)
            beams = [(0.0, [self.sos_idx], hidden)]

            completed = []

            for _ in range(max_len):
                new_beams = []
                for score, tokens, h in beams:
                    last_token = torch.tensor([tokens[-1]], dtype=torch.long).to(src.device)
                    prediction, new_h = self.decoder(last_token, h)
                    log_probs = F.log_softmax(prediction, dim=1)  # (1, vocab_size)

                    # Sélectionner les top beam_width tokens
                    top_scores, top_indices = log_probs[0].topk(beam_width)

                    for s, idx in zip(top_scores.tolist(), top_indices.tolist()):
                        new_seq = tokens + [idx]
                        new_score = score + s
                        if idx == self.eos_idx:
                            completed.append((new_score / len(new_seq), new_seq))
                        else:
                            new_beams.append((new_score, new_seq, new_h))

                # Garder les beam_width meilleurs faisceaux
                new_beams.sort(key=lambda x: x[0], reverse=True)
                beams = new_beams[:beam_width]

                if not beams:
                    break

            # Si aucune séquence n'a atteint <EOS>, prendre la meilleure en cours
            if not completed:
                completed = [(score / len(tokens), tokens) for score, tokens, _ in beams]

            completed.sort(key=lambda x: x[0], reverse=True)
            best_seq = completed[0][1]
            # Supprimer le token <SOS> initial
            return best_seq[1:]


if __name__ == "__main__":
    # Vérification rapide des dimensions
    VOCAB_SRC = 100
    VOCAB_TRG = 80
    EMBED_DIM = 32
    HIDDEN_DIM = 64

    # Test classificateurs
    x = torch.randint(0, VOCAB_SRC, (8, 10))  # (batch=8, seq_len=10)
    for ModelClass, name in [(SimpleRNNModel, "SimpleRNN"), (LSTMModel, "LSTM"), (GRUModel, "GRU")]:
        m = ModelClass(VOCAB_SRC, EMBED_DIM, HIDDEN_DIM, num_classes=2)
        out = m(x)
        print(f"{name}: output shape = {list(out.shape)}")

    # Test Seq2Seq
    enc = Encoder(VOCAB_SRC, EMBED_DIM, HIDDEN_DIM)
    dec = Decoder(VOCAB_TRG, EMBED_DIM, HIDDEN_DIM)
    model = Seq2Seq(enc, dec, VOCAB_TRG, sos_idx=1, eos_idx=2, pad_idx=0)
    src = torch.randint(0, VOCAB_SRC, (8, 10))
    trg = torch.randint(0, VOCAB_TRG, (8, 12))
    out = model(src, trg, teacher_forcing_ratio=0.5)
    print(f"Seq2Seq forward output shape: {list(out.shape)}")

    # Test décodage glouton
    greedy = model.greedy_decode(src, max_len=12)
    print(f"Greedy decode output shape: {list(greedy.shape)}")

    # Test beam search
    best = model.beam_search_decode(src, beam_width=3, max_len=12)
    print(f"Beam search decoded sequence: {best}")