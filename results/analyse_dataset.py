import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# charger dataset
df = pd.read_csv("../data/data.csv")

# nettoyage
df = df.drop(["id"], axis=1)

df = df.dropna(axis=1)

# encoder diagnostic
df["diagnosis"] = df["diagnosis"].map({
    "M": 1,
    "B": 0
})

# =========================================
# 1. Distribution des classes
# =========================================

plt.figure(figsize=(6, 4))

df["diagnosis"].value_counts().plot(
    kind="bar"
)

plt.title("Distribution des Classes")

plt.xlabel("Diagnosis")

plt.ylabel("Count")

# sauvegarde
plt.savefig(
    "class_distribution.png",
    bbox_inches="tight"
)

plt.close()

# =========================================
# 2.Correlation Matrix
# =========================================

corr = df.corr(numeric_only=True)

plt.figure(figsize=(18, 14))

sns.heatmap(
    corr,
    cmap="coolwarm"
)

plt.title("Correlation Matrix")

# sauvegarde
plt.savefig(
    "correlation_matrix.png",
    bbox_inches="tight"
)

plt.close()

print("Analyse dataset terminée !")