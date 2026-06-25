import os
import re
import torch
from torch.utils.data import Dataset, DataLoader

# =====================================================================
# 1. Définition et génération automatique du corpus parallèle
# =====================================================================
def generate_parallel_corpus(file_path="../data/fra_eng_simple.txt"):
    """
    Génère un corpus bilingue français-anglais simple et le sauvegarde
    dans un fichier texte tabulé.
    """
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    if os.path.exists(file_path):
        return
        
    pairs = [
        # Présent / Être + Adjectifs
        ("i am tired.", "je suis fatigué."),
        ("i am happy.", "je suis heureux."),
        ("you are sad.", "tu es triste."),
        ("he is tall.", "il est grand."),
        ("she is small.", "elle est petite."),
        ("we are tired.", "nous sommes fatigués."),
        ("they are tired.", "ils sont fatigués."),
        ("they are happy.", "ils sont heureux."),
        ("you are happy.", "tu es heureux."),
        ("she is happy.", "elle est heureuse."),
        ("he is sad.", "il est triste."),
        ("we are happy.", "nous sommes heureux."),
        
        # Actions quotidiennes
        ("i eat an apple.", "je mange une pomme."),
        ("you eat bread.", "tu es en train de manger du pain."), # simplifié : "tu manges du pain."
        ("you eat bread.", "tu manges du pain."),
        ("he eats rice.", "il mange du riz."),
        ("she eats an orange.", "elle mange une orange."),
        ("we eat cheese.", "nous mangeons du fromage."),
        ("they eat fruits.", "ils mangent des fruits."),
        ("i drink water.", "je bois de l'eau."),
        ("he drinks milk.", "il boit du lait."),
        ("they drink tea.", "ils boivent du thé."),
        
        # Mouvements / Aller
        ("i go to school.", "je vais à l'école."),
        ("you go to the market.", "tu vas au marché."),
        ("he goes home.", "il va à la maison."),
        ("she goes to the bank.", "elle va à la banque."),
        ("we go to work.", "nous allons au travail."),
        ("they go to the library.", "ils vont à la bibliothèque."),
        ("i go to the library.", "je vais à la bibliothèque."),
        ("we go home.", "nous allons à la maison."),
        ("they go home.", "ils vont à la maison."),
        
        # Aimer / Préférences
        ("i like this book.", "j'aime ce livre."),
        ("you like this movie.", "tu aimes ce film."),
        ("he likes music.", "il aime la musique."),
        ("she likes flowers.", "elle aime les fleurs."),
        ("we like sports.", "nous aimons le sport."),
        ("they like to travel.", "ils aiment voyager."),
        ("i like the cat.", "j'aime le chat."),
        ("she likes the dog.", "elle aime le chien."),
        ("we like the dog.", "nous aimons le chien."),
        ("they like the cat.", "ils aiment le chat."),
        
        # Description
        ("the dog is black.", "le chien est noir."),
        ("the cat is white.", "le chat est blanc."),
        ("the car is red.", "la voiture est rouge."),
        ("the sky is blue.", "le ciel est bleu."),
        ("the weather is nice today.", "il fait beau aujourd'hui."),
        ("it is raining outside.", "il pleut dehors."),
        ("it is cold today.", "il fait froid aujourd'hui."),
        
        # Langues / Communication
        ("i speak french.", "je parle français."),
        ("you speak english.", "tu parles anglais."),
        ("he understands the lesson.", "il comprend la leçon."),
        ("she learns spanish.", "elle apprend l'espagnol."),
        ("we speak english.", "nous parlons anglais."),
        ("they speak french.", "ils parlent français."),
        
        # Volonté / Recherche / Questions
        ("we want coffee.", "nous voulons du café."),
        ("i want tea.", "je veux du thé."),
        ("they are looking for a job.", "ils cherchent un emploi."),
        ("it is a beautiful day.", "c'est une belle journée."),
        ("can i help you ?", "je peux t'aider ?"),
        ("how are you ?", "comment vas-tu ?"),
        ("what is your name ?", "quel est ton nom ?"),
        ("where is the book ?", "où est le livre ?"),
        ("who is this man ?", "qui est cet homme ?"),
        ("why are you late ?", "pourquoi es-tu en retard ?"),
        ("how much does it cost ?", "combien ça coûte ?"),
        ("where is the car ?", "où est la voiture ?"),
        
        # Divers
        ("it is noon.", "il est midi."),
        ("i must leave.", "je dois partir."),
        ("she lives in Paris.", "elle habite à Paris."),
        ("they work together.", "ils travaillent ensemble."),
        ("we work together.", "nous travaillons ensemble."),
        ("we read a book.", "nous lisons un livre."),
        ("i am watching television.", "je regarde la télévision."),
        ("she is watching a movie.", "elle regarde un film.")
    ]
    
    with open(file_path, "w", encoding="utf-8") as f:
        for eng, fra in pairs:
            f.write(f"{eng}\t{fra}\n")
    print(f"Corpus parallèle généré ({len(pairs)} paires) sous '{file_path}'.")

# =====================================================================
# 2. Classe Vocabulaire
# =====================================================================
class Vocab:
    def __init__(self):
        self.word2index = {"<PAD>": 0, "<SOS>": 1, "<EOS>": 2, "<UNK>": 3}
        self.index2word = {0: "<PAD>", 1: "<SOS>", 2: "<EOS>", 3: "<UNK>"}
        self.word2count = {}
        self.num_words = 4

    def add_sentence(self, sentence):
        for word in sentence.split():
            self.add_word(word)

    def add_word(self, word):
        if word not in self.word2index:
            self.word2index[word] = self.num_words
            self.word2count[word] = 1
            self.index2word[self.num_words] = word
            self.num_words += 1
        else:
            self.word2count[word] += 1

# =====================================================================
# 3. Prétraitement du texte
# =====================================================================
def normalize_string(s):
    s = s.lower().strip()
    # Espacer la ponctuation
    s = re.sub(r"([.!?])", r" \1", s)
    # Supprimer les caractères spéciaux non souhaités
    s = re.sub(r"[^a-zA-Zàâäéèêëîïôöùûüçœæ.!?']+", r" ", s)
    return s.strip()

def load_and_preprocess_data(file_path="../data/fra_eng_simple.txt"):
    generate_parallel_corpus(file_path)
    
    pairs = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or "\t" not in line:
                continue
            eng, fra = line.split("\t")
            pairs.append((normalize_string(eng), normalize_string(fra)))
            
    input_vocab = Vocab()
    target_vocab = Vocab()
    
    for eng, fra in pairs:
        target_vocab.add_sentence(eng) # Target: Anglais
        input_vocab.add_sentence(fra)  # Source: Français
        
    return pairs, input_vocab, target_vocab

# =====================================================================
# 4. Dataset PyTorch
# =====================================================================
class TranslationDataset(Dataset):
    def __init__(self, pairs, input_vocab, target_vocab, max_len=12):
        self.pairs = pairs
        self.input_vocab = input_vocab
        self.target_vocab = target_vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.pairs)

    def sentence_to_indices(self, sentence, vocab):
        indices = [vocab.word2index.get(word, vocab.word2index["<UNK>"]) for word in sentence.split()]
        indices.append(vocab.word2index["<EOS>"])
        # Padding
        if len(indices) < self.max_len:
            indices += [vocab.word2index["<PAD>"]] * (self.max_len - len(indices))
        else:
            indices = indices[:self.max_len]
        return indices

    def __getitem__(self, idx):
        eng, fra = self.pairs[idx]
        input_indices = self.sentence_to_indices(fra, self.input_vocab)
        target_indices = self.sentence_to_indices(eng, self.target_vocab)
        
        return (
            torch.tensor(input_indices, dtype=torch.long),
            torch.tensor(target_indices, dtype=torch.long)
        )

def get_dataloaders(file_path="../data/fra_eng_simple.txt", batch_size=16, max_len=12):
    pairs, input_vocab, target_vocab = load_and_preprocess_data(file_path)
    
    # Split train (80%) / validation (20%)
    import numpy as np
    np.random.seed(42)
    indices = np.arange(len(pairs))
    np.random.shuffle(indices)
    
    split = int(len(pairs) * 0.8)
    train_indices = indices[:split]
    val_indices = indices[split:]
    
    train_pairs = [pairs[i] for i in train_indices]
    val_pairs = [pairs[i] for i in val_indices]
    
    train_dataset = TranslationDataset(train_pairs, input_vocab, target_vocab, max_len)
    val_dataset = TranslationDataset(val_pairs, input_vocab, target_vocab, max_len)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, input_vocab, target_vocab

if __name__ == "__main__":
    train_loader, val_loader, src_vocab, trg_vocab = get_dataloaders()
    print(f"Dataset de traduction initialisé.")
    print(f"Vocabulaire Source (Français) : {src_vocab.num_words} mots.")
    print(f"Vocabulaire Cible (Anglais)  : {trg_vocab.num_words} mots.")
    for src, trg in train_loader:
        print(f"Forme du lot source : {src.shape}")
        print(f"Forme du lot cible  : {trg.shape}")
        print("Exemple source décodé :", " ".join([src_vocab.index2word[idx.item()] for idx in src[0]]))
        print("Exemple cible décodé  :", " ".join([trg_vocab.index2word[idx.item()] for idx in trg[0]]))
        break