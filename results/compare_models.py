import matplotlib.pyplot as plt

# modèles
models = ["MLP", "CNN", "RNN"]

# accuracies (mets tes vraies valeurs)
accuracies = [0.96, 0.98, 0.97]

# graphique
plt.bar(models, accuracies)

plt.xlabel("Models")
plt.ylabel("Accuracy")
plt.title("Model Comparison")

plt.ylim(0.8, 1.0)

plt.show()