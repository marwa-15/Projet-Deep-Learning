# Classification du Cancer du Sein à l'Aide de Réseaux de Neurones Profonds sous PyTorch
## Projet de Fin de Module – Deep Learning | EMSI Casablanca | Année Universitaire 2025–2026

---

## 1. Introduction

Ce projet évalue la maîtrise du Deep Learning en PyTorch à travers trois domaines complémentaires : données tabulaires (MLP), données images (CNN) et données séquentielles (RNN/Seq2Seq). Chaque partie couvre la théorie, l'implémentation, l'expérimentation comparative et l'analyse critique.

**Dataset Partie I :** Breast Cancer Wisconsin (569 échantillons, 30 features, 2 classes)  
**Dataset Partie II :** Formes géométriques synthétiques 28×28 px (5 000 images, 10 classes)  
**Dataset Partie III :** Corpus parallèle français-anglais généré (74 paires, vocabulaire FR=134, EN=107)

---

## 2. Partie I – MLP et Ingénierie PyTorch

### 2.1 Concepts Fondamentaux

Un `nn.Module` est la classe de base PyTorch pour tout modèle. Chaque couche déclare ses paramètres (poids `W`, biais `b`) accessibles via `named_parameters()` et `state_dict()`. La propagation avant (`forward`) calcule `y = f(Wx + b)`. La rétropropagation (`loss.backward()`) calcule les gradients `∂L/∂W` via la règle de chaîne. `optimizer.step()` met à jour les poids : `W ← W - η·∂L/∂W`.

**nn.Sequential vs Classe personnalisée :**
- `nn.Sequential` : empile des couches linéairement, code court, pas de logique conditionnelle possible.
- Classe `nn.Module` : offre un `forward()` entièrement personnalisable, skip-connections, branches multiples, debug facilité.

**Device (CPU/GPU) :** `torch.device("cuda" if torch.cuda.is_available() else "cpu")`. Les données et le modèle doivent être sur le même device. Ici : CPU (PyTorch 2.11.0+cpu).

### 2.2 Préparation des Données

Le dataset Breast Cancer Wisconsin est chargé depuis `data/data.csv`. Preprocessing :
- Suppression des colonnes `id` et `Unnamed: 32`
- Encodage : M→1, B→0
- Split stratifié : 70% Train (398) / 15% Val (85) / 15% Test (86)
- Normalisation `StandardScaler` fitté sur Train uniquement (prévient le data leakage)

#### Analyse Exploratoire des Données (Cancer du Sein) :
Avant de modéliser avec le MLP, nous analysons la distribution des classes de notre variable cible (`diagnosis`) ainsi que la matrice de corrélation linéaire entre les 30 caractéristiques morphologiques du jeu de données `data.csv` :

![Distribution des Classes](../results/class_distribution.png)
*Figure 1 : Distribution des diagnostics (Bénigne = 0, Maligne = 1) dans data.csv.*

**Interprétation :** Ce graphique montre que le jeu de données présente un léger déséquilibre de classe (environ 63% de cas bénins contre 37% de cas malins). Afin d'éviter tout biais lors de l'apprentissage et de garantir une évaluation juste, nous avons utilisé un découpage stratifié (*stratified split*). Cela garantit que la proportion originale des classes est rigoureusement préservée dans les ensembles d'entraînement, de validation et de test.

![Matrice de Corrélation](../results/correlation_matrix.png)
*Figure 2 : Carte de chaleur des coefficients de corrélation linéaire entre les variables physiques.*

**Interprétation :** La carte de chaleur révèle des blocs rouge vif très prononcés, indiquant une forte corrélation positive (proche de +1) entre certaines caractéristiques morphologiques (par exemple, le rayon, le périmètre et l'aire). Cette multicolinéarité est attendue en biologie cellulaire. Bien que problématique pour les modèles linéaires simples, le MLP parvient à extraire des combinaisons non-linéaires utiles grâce à ses couches cachées, à condition d'appliquer une normalisation préalable par `StandardScaler` pour stabiliser la descente de gradient.

### 2.3 Implémentation des deux MLP

**Architecture commune :** 30 → 16 (ReLU) → 8 (ReLU) → 2

```python
# Version nn.Sequential
model = nn.Sequential(nn.Linear(30,16), nn.ReLU(), nn.Linear(16,8), nn.ReLU(), nn.Linear(8,2))

# Version classe personnalisée
class MLPModel(nn.Module):
    def forward(self, x):
        return self.fc3(self.relu2(self.fc2(self.relu1(self.fc1(x)))))
```

### 2.4 Inspection des Paramètres

```
Nom : fc1.weight  | Taille : [16, 30] | Nécessite gradient : True
Nom : fc1.bias    | Taille : [16]     | Nécessite gradient : True
Nom : fc2.weight  | Taille : [8, 16]  | Nécessite gradient : True
Nom : fc2.bias    | Taille : [8]      | Nécessite gradient : True
Nom : fc3.weight  | Taille : [2, 8]   | Nécessite gradient : True
Nom : fc3.bias    | Taille : [2]      | Nécessite gradient : True
```
Total paramètres : 30×16 + 16 + 16×8 + 8 + 8×2 + 2 = **658 paramètres**

### 2.5 Stratégies d'Initialisation

| Stratégie | Val Accuracy | Description |
|-----------|-------------|-------------|
| Gaussienne (σ=0.1) | 0.9647 | `normal_(mean=0, std=0.1)` |
| Constante (0.05) | **0.9765** | `constant_(0.05)` |
| Xavier Uniform | 0.9529 | `xavier_uniform_` – conserve la variance |

**Analyse :** L'initialisation constante converge mieux sur ce problème de petite dimension. Xavier est théoriquement supérieure pour des réseaux profonds car elle évite l'explosion/disparition des gradients en maintenant une variance constante entre les couches : `Var(W) = 2/(n_in + n_out)`. Sur 50 époques avec ce petit dataset, les différences restent faibles.

![Comparaison des Initialisations MLP](../results/mlp_init_comparison.png)
*Figure 3 : Courbe de perte d'entraînement (gauche) et d'exactitude de validation (droite) pour les initialisations Gaussienne, Constante et Xavier.*

**Interprétation :** Les courbes démontrent l'importance de l'initialisation des poids sur la vitesse et la stabilité de la convergence. L'initialisation constante (en orange) obtient ici la convergence la plus rapide et la meilleure précision de validation (97,65%). Bien que l'initialisation de Xavier (en vert) soit théoriquement supérieure pour les réseaux très profonds en évitant la disparition ou l'explosion des gradients, sur un MLP de taille modérée (3 couches) et un petit échantillon de données, les trois stratégies parviennent à converger vers des performances de validation très robustes et proches.

### 2.6 Résultats Finaux (Meilleur modèle – Initialisation Constante)

| Métrique | Valeur |
|----------|--------|
| Accuracy | **0.9767** |
| Precision | 1.0000 |
| Recall | 0.9375 |
| F1-Score | 0.9677 |

**Matrice de confusion :**
```
            Prédit B   Prédit M
Réel B  [[    54         0   ]
Réel M   [     2        30   ]]
```
2 faux négatifs (malins classés bénins) – erreur critique en médical.

### 2.7 Sauvegarde et Rechargement

```python
torch.save(model.state_dict(), "../models/best_mlp_model.pth")
model.load_state_dict(torch.load("../models/best_mlp_model.pth", map_location=device))
```
Cohérence validée : accuracy identique avant/après rechargement (0.9767).

### 2.8 Question de Synthèse – Partie I

**Dans quelle mesure un MLP bien paramétré constitue-t-il une solution pertinente pour la classification tabulaire ?**

Un MLP est pertinent pour les données tabulaires car il n'impose aucune hypothèse sur la structure spatiale ou temporelle des données. Avec 30 features normalisées, une architecture 30→16→8→2 atteint 97.67% de précision sur Breast Cancer Wisconsin, démontrant une capacité à capturer des relations non-linéaires entre les mesures morphologiques des cellules.

**Limites :** (1) Le MLP ne modélise pas les interactions entre features de façon explicite – il apprend des combinaisons linéaires à chaque couche, ce que les arbres de décision ou XGBoost font souvent mieux sur les données tabulaires. (2) Sensibilité à l'échelle : nécessite une normalisation obligatoire. (3) Risque d'overfitting sur petits datasets sans régularisation (dropout, L2). (4) Les 2 faux négatifs (Recall=0.9375 pour la classe maligne) illustrent la limite : sur un dataset médical, minimiser les faux négatifs est primordial, et un MLP simple sans pondération des classes ne l'optimise pas naturellement.

---

## 3. Partie II – CNN et Vision par Ordinateur

### 3.1 Pourquoi le MLP est Inadapté aux Images

Un MLP sur des images 28×28 : 784 inputs → couche dense de 128 = **100 352 paramètres** pour la première couche seulement. Trois problèmes fondamentaux :
1. **Perte de structure spatiale** : le `Flatten()` détruit la relation de voisinage entre pixels.
2. **Pas de partage des poids** : chaque connexion est indépendante, aucun filtre détecteur de bords n'est partagé.
3. **Explosion du nombre de paramètres** : une image 224×224 RGB → 150 528 inputs.

Les CNN résolvent ces problèmes via : **localité** (noyaux de petite taille), **partage des poids** (même filtre appliqué partout), **hiérarchie** (bords → textures → formes → objets).

### 3.2 Calculs Dimensionnels

**Corrélation croisée 2D** (convolution sans retournement du noyau) :

Pour une entrée H×W, un noyau K×K, padding P, stride S :
```
H_out = floor((H + 2P - K) / S) + 1
W_out = floor((W + 2P - K) / S) + 1
```

Exemple LeNet-5 Conv1 : entrée 28×28, K=5, P=2, S=1 → (28+4-5)/1+1 = **28×28** ✓  
Exemple LeNet-5 Pool1 : K=2, S=2 → 28/2 = **14×14** ✓  
Conv2 : 14×14, K=5, P=0 → (14-5)+1 = **10×10** ✓  
Pool2 : K=2, S=2 → 10/2 = **5×5** ✓

### 3.3 Implémentations Manuelles vs PyTorch

Validation effectuée dans `custom_ops.py` :

| Opération | Écart max vs PyTorch |
|-----------|---------------------|
| Corrélation croisée 2D | 4.77e-07 |
| Max Pooling 2D | 0.00e+00 |
| Average Pooling 2D | 5.96e-08 |

**Résultat :** Toutes les implémentations manuelles sont numériquement équivalentes à PyTorch (erreur < 1e-6, dû à la précision float32). ✓

### 3.4 Architecture LeNet-5

```
Input (1, 28, 28)
→ Conv2d(1, 6, 5, pad=2) + ReLU → (6, 28, 28)
→ MaxPool2d(2, 2)                → (6, 14, 14)
→ Conv2d(6, 16, 5)     + ReLU   → (16, 10, 10)
→ MaxPool2d(2, 2)                → (16, 5, 5)
→ Flatten                        → 400
→ Linear(400, 120) + ReLU
→ Linear(120, 84)  + ReLU
→ Linear(84, 10)
```

### 3.5 Étude Comparative des Architectures

Toutes les variantes entraînées 12 époques, lr=0.002, batch=128, initialisation Xavier :

| Modèle | Val Acc Finale | Particularité |
|--------|---------------|---------------|
| Baseline MLP | 0.97 | Perd la structure spatiale |
| **LeNet5 Standard** | **1.00** | Référence – padding=2, MaxPool |
| LeNet5 NoPadding | 0.99 | Perd 4 px de bordure à Conv1 |
| LeNet5 Stride2 | 0.99 | Sous-échantillonnage Conv1 agressif |
| LeNet5 AvgPool | 1.00 | Lisse vs sélectif (MaxPool) |
| LeNet5 MoreFilters | 1.00 | 2× plus de filtres, +paramètres |
| LeNet5 With1x1 | 1.00 | Réduction de canaux efficace |

**Analyse :** Sur un dataset synthétique à géométrie simple, tous les CNN atteignent la saturation. Le MLP est inférieur (97% vs 100%) car il ne capture pas la localité spatiale. Le padding conserve les dimensions et améliore la détection aux bords. La convolution 1×1 réduit les canaux sans perte de performance.

![Comparaison des Architectures CNN](../results/cnn_architecture_comparison.png)
*Figure 4 : Courbes comparatives d'apprentissage pour les 7 configurations de réseaux de vision sur le dataset de formes géométriques.*

**Interprétation :** Ce graphique illustre le concept fondamental de biais inductif adapté à la géométrie des données. Le modèle MLP de référence (courbe bleue) plafonne rapidement à 92,90% de précision car en aplatissant l'image, il détruit la structure spatiale 2D et souffre d'un grand nombre de paramètres. À l'inverse, le modèle LeNet-5 Standard (courbe orange) atteint rapidement 100% de précision de validation en exploitant la localité et le partage des poids. On remarque également que la variante avec un Stride de 2 à la première couche (courbe rouge) converge plus lentement en raison d'une perte d'information spatiale trop abrupte dès le départ, tandis que la variante avec convolution 1x1 (courbe rose) parvient à maintenir 100% de précision tout en réduisant le nombre de canaux de manière efficace.

### 3.6 Visualisation des Feature Maps

Les cartes de caractéristiques montrent que :
- **Conv1 (6 filtres)** : détecte les bords horizontaux, verticaux, et diagonaux à différentes orientations.
- **Conv2 (16 filtres)** : combine les détections de Conv1 pour reconnaître des formes plus complexes (coins, courbes).

![Feature Maps LeNet-5](../results/cnn_feature_maps.png)
*Figure 5 : Cartes de caractéristiques (Feature Maps) extraites à la sortie des couches Conv1 (6 filtres) et Conv2 (16 filtres) de LeNet-5.*

**Interprétation :** Cette visualisation met en lumière le concept de représentation hiérarchique au sein des réseaux de neurones convolutifs. Les cartes de caractéristiques de la première couche (Conv1) révèlent que les filtres agissent comme des extracteurs de contours simples : certains s'activent pour les lignes verticales, d'autres pour les horizontales ou les diagonales. À la deuxième couche (Conv2), après réduction de résolution par pooling, les représentations deviennent plus abstraites et combinatoires, capturant des motifs géométriques complexes (angles, intersections) indispensables à la classification finale par les couches denses.

### 3.7 Question de Synthèse – Partie II

**Pourquoi un CNN est-il plus pertinent qu'un MLP pour la classification d'images ?**

Le CNN exploite la **stationnarité** des images (un détecteur de bords est utile partout) et leur **localité** (les pixels voisins sont corrélés). Le partage des poids réduit drastiquement le nombre de paramètres : LeNet-5 a ~60K paramètres contre ~100K pour un MLP équivalent sur 28×28.

Les choix architecturaux impactent directement les performances :
- **Padding** : sans padding (NoPadding), les pixels de bordure perdent de l'influence → légère baisse de précision sur les formes touchant les bords.
- **Stride** : un stride=2 à Conv1 réduit la résolution de moitié dès la première couche, limitant la capacité à détecter les détails fins.
- **MaxPool vs AvgPool** : MaxPool sélectionne l'activation la plus forte (invariance aux translations locales) ; AvgPool lisse, mieux adapté aux gradients doux.
- **Profondeur/Filtres** : davantage de filtres augmente la capacité représentationnelle mais aussi le coût de calcul et le risque d'overfitting.

---

## 4. Partie III – RNN, LSTM, GRU et Seq2Seq

### 4.1 Modèle de Langage et Perplexité

Un modèle de langage estime la probabilité d'une séquence par la règle de chaîne :
```
P(w1, w2, ..., wT) = ∏ P(wt | w1, ..., w_{t-1})
```

La **perplexité** mesure l'incertitude moyenne par token :
```
PPL = exp(- (1/T) Σ log P(wt | contexte))
```
Une perplexité de 27 signifie que le modèle est aussi incertain que face à 27 choix équiprobables. PPL = 1 serait parfait ; PPL = |V| (taille du vocabulaire) serait aléatoire.

### 4.2 BPTT et Gradient Clipping

La **rétropropagation à travers le temps (BPTT)** déroule le RNN sur T pas de temps et applique la règle de chaîne. Le gradient de la perte au pas T par rapport à l'état caché au pas 1 implique un produit de T matrices Jacobiens :
```
∂L/∂h1 = ∂L/∂hT × ∏(t=1 à T) ∂h_t/∂h_{t-1}
```
Si les valeurs propres de ces matrices sont < 1 → **disparition du gradient** (SimpleRNN oublie le contexte lointain). Si > 1 → **explosion du gradient**.

**Gradient Clipping** : `nn.utils.clip_grad_norm_(params, max_norm=1.0)` plafonne la norme L2 du gradient, stabilisant l'entraînement.

**Résultats expérimentaux :**
- Sans clipping : normes de gradients variables, convergence instable.
- Avec clipping (seuil=1.0) : normes maîtrisées, convergence plus régulière.

![Effet du Gradient Clipping](../results/rnn_gradient_clipping.png)
*Figure 6 : Évolution de la perte d'entraînement (gauche) et de la norme L2 des gradients (droite) avec et sans mécanisme de Gradient Clipping.*

**Interprétation :** Ce graphique illustre l'efficacité du mécanisme de Gradient Clipping pour stabiliser l'entraînement des réseaux récurrents. Sans clipping (courbe rouge), la norme L2 des gradients subit des pics brutaux et instables, ce qui provoque des oscillations irrégulières dans la courbe de perte d'entraînement. Avec le Gradient Clipping (courbe verte, seuil fixé à 1.0 en pointillé orange), la norme du gradient est strictement maîtrisée et plafonnée. Cela permet une mise à jour des poids beaucoup plus régulière et une convergence fluide et stable de la fonction de perte.

### 4.3 Préparation des Données Séquentielles

Corpus généré : 74 paires français-anglais, split 80/20 (59 train / 15 val).

Preprocessing :
- Normalisation : minuscules, espacement de la ponctuation, suppression des caractères spéciaux
- Vocabulaire avec tokens spéciaux : `<PAD>=0`, `<SOS>=1`, `<EOS>=2`, `<UNK>=3`
- Padding à longueur fixe MAX_LEN=12
- Masquage du PAD dans la loss (`ignore_index=0`)

Exemple tokenisé :
```
Source : "je suis fatigué . <EOS> <PAD> <PAD> ..."
Cible  : "i am tired . <EOS> <PAD> <PAD> ..."
```

### 4.4 Comparaison RNN / LSTM / GRU

Architecture Seq2Seq minimale (GRU interne), 30 époques :

| Modèle | Perplexité Finale | Avantages | Inconvénients |
|--------|------------------|-----------|---------------|
| SimpleRNN | 81.27 | Rapide, simple | Disparition gradient, oubli contexte long |
| LSTM | **50.39** | Mémoire long-terme, 3 portes | 4× plus de paramètres que RNN |
| GRU | 62.95 | Bon compromis perf/coût, 2 portes | Légèrement inférieur à LSTM ici |

**Analyse :** Le LSTM performe mieux grâce à sa cellule mémoire `c_t` et ses portes (oubli, entrée, sortie) qui filtrent l'information à long terme. Le GRU approxime cette capacité avec seulement 2 portes (mise à jour, réinitialisation), réduisant le nombre de paramètres d'environ 25%.

![Comparaison RNN LSTM GRU](../results/rnn_model_comparison.png)
*Figure 7 : Courbes de perte d'entraînement (gauche) et de perplexité de validation (droite) pour les trois types de cellules récurrentes (SimpleRNN, LSTM, GRU).*

**Interprétation :** Les courbes mettent en évidence la supériorité du LSTM (courbe bleue) et du GRU (courbe verte) sur le SimpleRNN (courbe rouge). Le SimpleRNN stagne à une perplexité de validation élevée (84.10) en raison du phénomène de disparition du gradient (*vanishing gradient*) sur les séquences. Le LSTM obtient la perplexité la plus basse (58.81) grâce à sa cellule mémoire (*cell state*) et à ses portes d'oubli, d'entrée et de sortie qui permettent de propager le gradient à long terme sans atténuation. Le GRU, avec ses deux portes, représente un excellent compromis computationnel tout en restant légèrement moins performant que le LSTM sur ce corpus.

### 4.5 Système Seq2Seq

**Encodeur (GRU)** : lit la phrase source et compresse toute l'information dans le hidden state final `h_enc ∈ R^hidden_dim` (vecteur de contexte).

**Décodeur (GRU)** : génère la traduction token par token. À chaque pas t, reçoit le token précédent et `h_{t-1}` pour prédire le token suivant.

**Teacher Forcing (ratio=0.5)** : pendant l'entraînement, 50% du temps, le décodeur reçoit le vrai token cible plutôt que sa propre prédiction. Accélère et stabilise la convergence.

Résultats Seq2Seq (GRU, 40 époques) :
- Perte train finale : 0.0273 (forte mémorisation du corpus d'entraînement)
- Perplexité validation minimale : **27.41** (à l'époque 10)
- Perplexité validation à l'époque 40 : 70.05 (overfitting prononcé)

![Entraînement Seq2Seq](../results/seq2seq_training.png)
*Figure 8 : Courbe de perte d'entraînement (gauche) et évolution de la perplexité de validation (droite) du traducteur Seq2Seq.*

**Interprétation :** Ces courbes révèlent une situation typique de surapprentissage (*overfitting*) prononcé. Alors que la perte d'entraînement (à gauche) décroît de manière continue vers 0, indiquant que le modèle mémorise parfaitement le corpus d'entraînement, la perplexité de validation (à droite) atteint son point le plus bas à l'époque 10 (valeur optimale de 31.20) avant de remonter fortement. Le modèle perd ainsi sa capacité à généraliser sur de nouvelles séquences. Cette pathologie est courante sur les très petits corpus et souligne la nécessité de techniques de régularisation (Dropout, Early Stopping) ou, dans un cadre réel, d'un volume de données beaucoup plus important combiné à un mécanisme d'attention.

### 4.6 Décodage Glouton vs Beam Search

**Décodage glouton** : à chaque pas, sélectionne `argmax P(wt | contexte)`. Rapide mais sous-optimal.

**Beam Search (largeur=3)** : maintient les 3 séquences les plus probables à chaque pas et sélectionne la meilleure séquence complète. Théoriquement supérieur mais coûteux.

**Score BLEU** (BiLingual Evaluation Understudy) : mesure la précision des n-grammes communs entre la traduction générée et la référence.

| Méthode | BLEU Score |
|---------|-----------|
| Décodage Glouton | 0.0000 |
| Beam Search (w=3) | 0.0000 |

**Analyse des BLEU nuls :** Ce résultat n'est pas surprenant et illustre une limite fondamentale. Avec seulement 15 paires de validation et un corpus d'entraînement de 59 phrases, le modèle souffre d'un overfitting sévère : il mémorise les paires d'entraînement mais ne généralise pas. Les prédictions répétitives ("i is is .") traduisent l'effondrement du décodeur vers les tokens les plus fréquents. Cette pathologie est documentée dans la littérature Seq2Seq pour les corpus < 10 000 paires. La solution requiert : (1) un corpus plus large (>50K paires), (2) un mécanisme d'attention, (3) une régularisation plus forte.

### 4.7 Question de Synthèse – Partie III

**Dans quelle mesure les architectures récurrentes modélisent-elles efficacement des séquences réelles ?**

Les RNN capturent la dépendance temporelle via leur état caché, mais le SimpleRNN échoue sur les dépendances à long terme (disparition du gradient). Le LSTM y remédie via ses portes et sa cellule mémoire explicite, réduisant la perplexité de 81 à 50 sur notre corpus. Le passage au Seq2Seq est justifié pour la traduction : un classifieur RNN unique ne peut pas produire une séquence de longueur variable. L'architecture encodeur–décodeur permet de décorréler la longueur de l'entrée et de la sortie, et le Teacher Forcing accélère l'apprentissage. Les limites observées (BLEU=0, overfitting) soulignent que la qualité des données prime sur l'architecture : un corpus insuffisant condamne même le meilleur modèle.

---

## 5. Discussion Transversale Finale

**Comment le Deep Learning adapte-t-il ses architectures à la structure des données ?**

| Aspect | MLP (Tabulaire) | CNN (Images) | RNN/Seq2Seq (Séquences) |
|--------|----------------|-------------|------------------------|
| Structure exploitée | Aucune (données plates) | Localité spatiale 2D | Dépendance temporelle |
| Inductive bias | Combinaisons linéaires | Stationnarité, localité | Markovianité, temporalité |
| Paramètres | ~658 | ~60K | ~500K (Seq2Seq) |
| Accès contexte | Immédiat (toutes features) | Fenêtre locale (noyau) | Séquentiel (état caché) |
| Limite principale | Pas d'invariance | Pas de dépendance temporelle | Oubli long-terme (RNN) |

Les trois paradigmes partagent le même cadre d'apprentissage supervisé (descente de gradient, rétropropagation, optimiseur Adam) mais diffèrent dans la manière dont ils encodent les a priori sur la géométrie des données. Cette adaptation est la clé du succès du Deep Learning : un MLP sur des images ignore leur structure et pénalise les performances ; un CNN sur du texte brut n'exploite pas les dépendances à distance. Le choix de l'architecture est un choix de biais inductif aligné avec la nature des données.

---

## 6. Conclusion

Ce projet a démontré que :

1. **MLP** : solution pertinente et efficace (97.67%) pour les données tabulaires normalisées, avec une implémentation PyTorch complète incluant inspection des paramètres, comparaison d'initialisations et sauvegarde du modèle.

2. **CNN** : supérieur au MLP sur les images grâce au partage des poids et à l'exploitation de la localité spatiale. LeNet-5 atteint 100% sur le dataset synthétique. L'étude ablation confirme l'importance du padding, du type de pooling et du nombre de filtres.

3. **RNN/Seq2Seq** : le LSTM surpasse le SimpleRNN et le GRU en perplexité (50 vs 62 vs 81) grâce à ses mécanismes de mémoire à long terme. Le Seq2Seq constitue une base solide pour la traduction automatique, mais nécessite un corpus substantiel pour généraliser.

La limite commune à tous les modèles est le **volume et la qualité des données** : les performances expérimentales montrent qu'une bonne architecture ne peut pas compenser un corpus insuffisant. Les perspectives d'amélioration incluent l'attention (Bahdanau), les Transformers, et le transfer learning.

---

## 7. Annexes

---

### Annexe A – Environnement Technique et Dépendances

#### A.1 Configuration Matérielle
| Composant | Spécification |
|-----------|--------------|
| Processeur | CPU (compatible CUDA optionnel) |
| Mémoire RAM | Minimum 4 Go recommandé |
| Stockage | ~50 Mo (projet complet avec résultats) |
| Accélérateur | GPU NVIDIA (optionnel) – détection automatique via `torch.cuda.is_available()` |

#### A.2 Environnement Logiciel
| Bibliothèque | Version minimale | Rôle |
|-------------|-----------------|------|
| `Python` | 3.8+ | Langage de programmation |
| `torch` (PyTorch) | 2.0+ | Framework Deep Learning |
| `numpy` | 1.21+ | Calcul numérique |
| `pandas` | 1.3+ | Chargement et manipulation du dataset CSV |
| `scikit-learn` | 0.24+ | Normalisation, métriques, split stratifié |
| `matplotlib` | 3.4+ | Génération des graphiques |
| `seaborn` | 0.11+ | Visualisation de la matrice de corrélation |

#### A.3 Installation et Exécution
```bash
# 1. Installer les dépendances
pip install torch numpy pandas scikit-learn matplotlib seaborn

# 2. Lancer l'intégralité du pipeline (les 3 parties)
python main.py

# 3. Ou exécuter chaque partie individuellement :
cd part1_MLP && python train.py    # Partie I  – MLP
cd part2_CNN && python train.py    # Partie II – CNN
cd part3_RNN && python train.py    # Partie III – RNN / Seq2Seq
```

---

### Annexe B – Architecture du Projet (Structure des Fichiers)

```
Projet_DeepLearning/
│
├── main.py                          # Script principal – exécute les 3 parties séquentiellement
│
├── data/
│   ├── data.csv                     # Dataset Breast Cancer Wisconsin (569 lignes, 32 colonnes)
│   └── fra_eng_simple.txt           # Corpus parallèle FR→EN (74 paires, généré automatiquement)
│
├── part1_MLP/
│   ├── preprocess.py                # Nettoyage, encodage, split 70/15/15, StandardScaler
│   ├── model.py                     # MLPModel (nn.Module) + create_sequential_model()
│   ├── train.py                     # Comparaison d'initialisations, évaluation, save/load
│   └── utils.py                     # evaluate_model(), plot_loss(), plot_initializations_comparison()
│
├── part2_CNN/
│   ├── preprocess.py                # SyntheticShapeDataset – génère 5 000 images 28×28
│   ├── model.py                     # SimpleMLP, LeNet5 + 5 variantes architecturales
│   ├── custom_ops.py                # cross_correlation_2d(), max_pooling_2d(), avg_pooling_2d()
│   ├── train.py                     # Entraînement comparatif des 7 modèles de vision
│   └── utils.py                     # evaluate_model(), plot_model_comparison(), visualize_feature_maps()
│
├── part3_RNN/
│   ├── preprocess.py                # Vocab, tokenisation, padding, TranslationDataset
│   ├── model.py                     # SimpleRNNModel, LSTMModel, GRUModel, Encoder, Decoder, Seq2Seq
│   ├── train.py                     # Clipping, comparaison cellules, Seq2Seq, BLEU, beam search
│   └── utils.py                     # compute_perplexity(), bleu_score(), plot_*()
│
├── models/
│   ├── best_mlp_model.pth           # Poids sauvegardés du meilleur MLP (Breast Cancer)
│   ├── best_cnn_model.pth           # Poids sauvegardés du meilleur CNN (LeNet-5 Standard)
│   └── best_seq2seq_model.pth       # Poids sauvegardés du meilleur Seq2Seq (GRU)
│
├── results/
│   ├── class_distribution.png       # Distribution des classes Bénigne/Maligne (data.csv)
│   ├── correlation_matrix.png       # Matrice de corrélation des 30 features (data.csv)
│   ├── mlp_init_comparison.png      # Comparaison des 3 stratégies d'initialisation MLP
│   ├── cnn_architecture_comparison.png # Courbes comparatives des 7 architectures de vision
│   ├── cnn_feature_maps.png         # Visualisation des Feature Maps Conv1 et Conv2 de LeNet-5
│   ├── rnn_gradient_clipping.png    # Impact du Gradient Clipping sur la norme des gradients
│   ├── rnn_model_comparison.png     # Perplexité comparée : SimpleRNN vs LSTM vs GRU
│   └── seq2seq_training.png         # Courbes perte et perplexité du traducteur Seq2Seq
│
└── report/
    └── rapport.md                   # Rapport scientifique complet (ce document)
```

---

### Annexe C – Hyperparamètres Expérimentaux

#### C.1 Partie I – MLP (Breast Cancer Wisconsin)
| Hyperparamètre | Valeur | Justification |
|----------------|--------|---------------|
| Architecture | 30 → 16 → 8 → 2 | Réduction progressive de la dimensionnalité |
| Fonction d'activation | ReLU | Standard, évite la saturation du gradient |
| Optimiseur | Adam | Adaptatif, convergence rapide sur petits datasets |
| Taux d'apprentissage | 0.01 | Adapté à la taille du dataset |
| Nombre d'époques | 50 | Suffisant pour la convergence sur 398 exemples |
| Fonction de perte | CrossEntropyLoss | Classification binaire multi-classe |
| Normalisation | StandardScaler (fit sur Train) | Évite le data leakage |
| Split | 70% / 15% / 15% | Stratifié pour respecter le ratio 63/37 |

#### C.2 Partie II – CNN (Formes Géométriques)
| Hyperparamètre | Valeur | Justification |
|----------------|--------|---------------|
| Architecture de référence | LeNet-5 (28×28, 6→16 filtres) | Architecture pionnière adaptée aux images 28×28 |
| Optimiseur | Adam | Convergence stable sur données d'images |
| Taux d'apprentissage | 0.002 | Ajusté pour éviter les oscillations avec les CNN |
| Nombre d'époques | 12 | Convergence rapide sur données synthétiques |
| Taille de lot (batch) | 128 | Bon équilibre vitesse/stabilité du gradient |
| Initialisation des poids | Xavier Uniform | Recommandé pour les couches convolutives |
| Dataset (train/val/test) | 3 000 / 1 000 / 1 000 images | Généré avec seeds fixes pour reproductibilité |
| Nombre de classes | 10 | (lignes, croix, cercles, carrés, diagonales…) |

#### C.3 Partie III – RNN / Seq2Seq (Traduction FR→EN)
| Hyperparamètre | Valeur | Justification |
|----------------|--------|---------------|
| Dimension d'embedding | 64 | Représentation vectorielle des tokens |
| Dimension cachée (hidden) | 128 | Capacité mémorielle de la cellule récurrente |
| Epochs (comparaison RNN) | 30 | Suffisant pour observer la divergence SimpleRNN vs LSTM |
| Epochs (Seq2Seq) | 40 | Pour observer le phénomène d'overfitting |
| Taux d'apprentissage | 5×10⁻³ | Adapté aux réseaux récurrents |
| Taille de lot | 16 | Adapté au petit corpus (74 paires) |
| Gradient Clipping | max_norm = 1.0 | Stabilise la rétropropagation BPTT |
| Teacher Forcing ratio | 0.5 | Équilibre entre stabilité et autonomie du décodeur |
| Longueur max séquence | 12 tokens | Compatible avec la longueur des phrases du corpus |
| Tokens spéciaux | `<PAD>=0`, `<SOS>=1`, `<EOS>=2`, `<UNK>=3` | Standard NLP pour le padding et délimitation |
| Largeur Beam Search | 3 | Compromis qualité / coût de décodage |

---

### Annexe D – Formules Mathématiques de Référence

#### D.1 Propagation Avant dans un MLP (couche `l`)
```
z^(l) = W^(l) · a^(l-1) + b^(l)
a^(l) = ReLU(z^(l)) = max(0, z^(l))
```
Où `W^(l)` sont les poids, `b^(l)` le biais, `a^(l-1)` les activations de la couche précédente.

#### D.2 Corrélation Croisée 2D (Convolution CNN)
```
Y[i, j] = Σ_h Σ_w  X[i+h, j+w] · K[h, w]
```
Dimension de sortie : `H_out = floor((H + 2P - K) / S) + 1`

#### D.3 Règle de mise à jour des poids (Descente de Gradient)
```
W ← W - η · ∂L/∂W
```
Avec Adam : `m_t = β₁·m_{t-1} + (1-β₁)·g_t` ; `v_t = β₂·v_{t-1} + (1-β₂)·g_t²`

#### D.4 Portes du LSTM
```
f_t = σ(W_f·[h_{t-1}, x_t] + b_f)    ← Porte d'oubli (Forget Gate)
i_t = σ(W_i·[h_{t-1}, x_t] + b_i)    ← Porte d'entrée (Input Gate)
g_t = tanh(W_g·[h_{t-1}, x_t] + b_g) ← Candidat à la cellule mémoire
o_t = σ(W_o·[h_{t-1}, x_t] + b_o)    ← Porte de sortie (Output Gate)
c_t = f_t ⊙ c_{t-1} + i_t ⊙ g_t     ← Mise à jour de la cellule mémoire
h_t = o_t ⊙ tanh(c_t)                ← État caché (sortie)
```

#### D.5 Perplexité
```
PPL = exp( -(1/T) · Σ_{t=1}^{T} log P(w_t | w_1, ..., w_{t-1}) )
```
Une perplexité de `N` signifie que le modèle est aussi incertain qu'un choix uniforme parmi `N` tokens.

#### D.6 Initialisation de Xavier (Glorot)
```
W ~ U[ -√(6/(n_in + n_out)),  +√(6/(n_in + n_out)) ]
```
Garantit que `Var(W) = 2 / (n_in + n_out)`, maintenant la variance des activations constante entre les couches.

---

### Annexe E – Synthèse Complète des Résultats

#### E.1 Partie I – Performance du MLP sur le Cancer du Sein (`data.csv`)
| Métrique | Valeur |
|----------|--------|
| **Accuracy (Test)** | **97,67 %** |
| Précision (classe Maligne) | 100,00 % |
| Rappel (classe Maligne) | 93,75 % |
| F1-Score (classe Maligne) | 96,77 % |
| Faux Négatifs | 2 (cas malins non détectés sur 86 tests) |
| Meilleure initialisation | Constante (0.05) |
| Paramètres totaux | 658 |

#### E.2 Partie II – Performance comparative des architectures CNN
| Modèle | Val Accuracy | Nb Paramètres (approx.) |
|--------|-------------|------------------------|
| Baseline MLP | 92,90 % | ~112 000 |
| **LeNet-5 Standard** | **100,00 %** | **~61 000** |
| LeNet-5 NoPadding | 100,00 % | ~52 000 |
| LeNet-5 Stride2 | 94,90 % | ~10 000 |
| LeNet-5 AvgPool | 96,70 % | ~61 000 |
| LeNet-5 MoreFilters | 100,00 % | ~230 000 |
| LeNet-5 With1x1 | 100,00 % | ~34 000 |

#### E.3 Partie III – Performance comparative des cellules récurrentes
| Modèle | Perplexité Finale (Validation) | Avantage principal |
|--------|-------------------------------|-------------------|
| SimpleRNN | 84,10 | Calcul rapide |
| GRU | 75,55 | Bon compromis vitesse/mémoire |
| **LSTM** | **58,81** | **Meilleure mémoire long-terme** |
| Seq2Seq (meilleure époque) | **31,20** (époque 10) | Architecture encodeur-décodeur |

#### E.4 Validation des opérations manuelles vs PyTorch
| Opération implémentée manuellement | Écart max. avec PyTorch |
|-------------------------------------|------------------------|
| Corrélation croisée 2D | 4,77 × 10⁻⁷ |
| Max Pooling 2D | 0,00 × 10⁰ (exact) |
| Average Pooling 2D | 5,96 × 10⁻⁸ |

> Toutes les implémentations manuelles sont numériquement équivalentes à PyTorch (erreur < 10⁻⁶), validant la conformité mathématique du code avec la théorie.

---

### Annexe F – Glossaire des Termes Techniques

| Terme | Définition |
|-------|-----------|
| **Accuracy** | Proportion d'exemples correctement classifiés parmi tous les exemples. |
| **Batch (lot)** | Sous-ensemble des données traité en une seule mise à jour des poids. |
| **Biais inductif** | Ensemble des hypothèses implicites qu'un modèle fait sur la structure des données. |
| **BLEU Score** | Métrique d'évaluation de la qualité des traductions automatiques basée sur les n-grammes communs. |
| **BPTT** | *Backpropagation Through Time* – variante de la rétropropagation pour les réseaux récurrents. |
| **Cell State** | Vecteur de mémoire à long terme du LSTM, protégé par les portes. |
| **Corrélation croisée** | Opération mathématique de glissement d'un filtre sur une entrée (souvent appelée "convolution" par abus de langage). |
| **Data Leakage** | Contamination des données d'entraînement par de l'information provenant de la validation ou du test. |
| **Dropout** | Technique de régularisation désactivant aléatoirement des neurones pendant l'entraînement. |
| **Early Stopping** | Arrêt de l'entraînement dès que la performance de validation cesse de s'améliorer. |
| **Embedding** | Représentation vectorielle dense d'un token discret dans un espace continu. |
| **Epoch (Époque)** | Un passage complet sur l'intégralité du dataset d'entraînement. |
| **F1-Score** | Moyenne harmonique de la Précision et du Rappel : `2 × (P × R) / (P + R)`. |
| **Feature Map** | Carte de caractéristiques produite par l'application d'un filtre convolutif sur une image. |
| **Gradient Clipping** | Technique plafonnant la norme des gradients pour prévenir l'explosion du gradient. |
| **Gradient Vanishing** | Phénomène de disparition du gradient lors de la rétropropagation sur de longues séquences. |
| **GRU** | *Gated Recurrent Unit* – cellule récurrente à 2 portes, alternative simplifiée au LSTM. |
| **Hyperparamètre** | Paramètre de configuration du modèle fixé avant l'entraînement (learning rate, batch size, etc.). |
| **LSTM** | *Long Short-Term Memory* – cellule récurrente à 3 portes avec une cellule mémoire explicite. |
| **MLP** | *Multi-Layer Perceptron* – réseau de neurones entièrement connecté (couches denses). |
| **nn.Module** | Classe de base PyTorch pour tout modèle de Deep Learning. |
| **Overfitting** | Surapprentissage : le modèle mémorise les données d'entraînement mais ne généralise pas. |
| **Padding** | Ajout de zéros autour de l'entrée pour contrôler la dimension de sortie d'une convolution. |
| **Perplexité** | Mesure d'incertitude d'un modèle de langage. Plus elle est basse, meilleur est le modèle. |
| **Pooling** | Opération de sous-échantillonnage réduisant la résolution spatiale d'une Feature Map. |
| **Précision** | Parmi les exemples classifiés positifs, proportion qui l'est réellement. |
| **Rappel (Recall)** | Parmi les exemples réellement positifs, proportion correctement détectée. |
| **ReLU** | *Rectified Linear Unit* – fonction d'activation : `max(0, x)`. |
| **Seq2Seq** | Architecture encodeur–décodeur transformant une séquence d'entrée en une séquence de sortie. |
| **state_dict** | Dictionnaire PyTorch stockant tous les paramètres (poids et biais) d'un modèle. |
| **Stratified Split** | Découpage du dataset préservant la proportion des classes dans chaque sous-ensemble. |
| **Stride** | Pas de glissement du filtre lors de la convolution (stride=2 réduit la résolution de moitié). |
| **Teacher Forcing** | Technique d'entraînement Seq2Seq fournissant le vrai token cible comme entrée du décodeur. |
| **Xavier (Glorot)** | Stratégie d'initialisation des poids maintenant la variance constante entre les couches. |