"""
main.py - Script principal exécutable
Projet de fin de module - Deep Learning
EMSI Casablanca - 2025-2026

Ce script exécute séquentiellement les trois parties du projet :
  Partie I  - MLP sur données tabulaires (Breast Cancer Wisconsin)
  Partie II - CNN sur images synthétiques de formes géométriques
  Partie III- RNN/LSTM/GRU et Seq2Seq sur corpus parallèle français-anglais
"""

import sys
import os
import time

def run_part(label, script_path, cwd):
    """Exécute un script Python dans un répertoire de travail donné."""
    import subprocess
    print(f"\n{'='*60}")
    print(f"  LANCEMENT : {label}")
    print(f"{'='*60}\n")
    t0 = time.time()
    result = subprocess.run(
        [sys.executable, "-X", "utf8", script_path],
        cwd=cwd,
        capture_output=False
    )
    elapsed = time.time() - t0
    status = "OK" if result.returncode == 0 else "ECHEC (code {})".format(result.returncode)
    print(f"\n[{label}] Termine en {elapsed:.1f}s - Statut : {status}")
    return result.returncode == 0

def main():
    base = os.path.dirname(os.path.abspath(__file__))

    # Créer les répertoires de sortie si absents
    os.makedirs(os.path.join(base, "models"),  exist_ok=True)
    os.makedirs(os.path.join(base, "results"), exist_ok=True)
    os.makedirs(os.path.join(base, "data"),    exist_ok=True)

    print("\n" + "="*60)
    print("  PROJET DEEP LEARNING - EMSI CASABLANCA 2025-2026")
    print("  Execution complete des trois parties")
    print("="*60)

    successes = []

    # --- Partie I : MLP ---
    ok1 = run_part(
        "Partie I - MLP (Breast Cancer Wisconsin)",
        os.path.join(base, "part1_MLP", "train.py"),
        os.path.join(base, "part1_MLP")
    )
    successes.append(("Partie I  - MLP",  ok1))

    # --- Partie II : CNN ---
    ok2 = run_part(
        "Partie II - CNN (Formes geometriques synthetiques)",
        os.path.join(base, "part2_CNN", "train.py"),
        os.path.join(base, "part2_CNN")
    )
    successes.append(("Partie II - CNN",  ok2))

    # --- Partie III : RNN / Seq2Seq ---
    ok3 = run_part(
        "Partie III - RNN / LSTM / GRU / Seq2Seq (Traduction FR->EN)",
        os.path.join(base, "part3_RNN", "train.py"),
        os.path.join(base, "part3_RNN")
    )
    successes.append(("Partie III - RNN", ok3))

    # --- Résumé ---
    print("\n" + "="*60)
    print("  RESUME D'EXECUTION")
    print("="*60)
    for name, ok in successes:
        symbol = "[OK]  " if ok else "[FAIL]"
        print(f"  {symbol} {name}")

    print("\nResultats et graphiques generes dans : ./results/")
    print("Poids des modeles sauvegardes dans  : ./models/")
    print("="*60 + "\n")

if __name__ == "__main__":
    main()
