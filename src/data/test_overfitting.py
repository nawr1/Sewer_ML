import json
import matplotlib.pyplot as plt

with open('models/resnet101_history.json') as f:
    hist = json.load(f)

epochs = [h['epoch'] for h in hist]
train_losses = [h['train_loss'] for h in hist]
valid_losses = [h['valid_loss'] for h in hist]

# --- Graphique (comme avant) ---
plt.plot(epochs, train_losses, label='train_loss')
plt.plot(epochs, valid_losses, label='valid_loss')
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.title("Train vs Valid Loss")
plt.show()

# --- NEW: Test d'overfitting ---
best_valid_loss = min(valid_losses)
best_epoch = epochs[valid_losses.index(best_valid_loss)]

print(f"\nMeilleure valid_loss : {best_valid_loss:.4f} à l'epoch {best_epoch}")
print(f"Dernière valid_loss  : {valid_losses[-1]:.4f} à l'epoch {epochs[-1]}")

# Détecte à partir de quelle epoch valid_loss remonte durablement
overfitting_start = None
worse_streak = 0
for i in range(1, len(valid_losses)):
    if valid_losses[i] > valid_losses[i-1]:
        worse_streak += 1
        if worse_streak >= 3 and overfitting_start is None:  # 3 hausses consécutives = tendance confirmée
            overfitting_start = epochs[i - 2]  # début de la remontée
    else:
        worse_streak = 0

if overfitting_start:
    print(f"\n⚠️  Overfitting détecté à partir de l'epoch {overfitting_start}")
    print(f"   -> Le modèle continue de s'améliorer sur train mais pas sur valid après cette epoch.")
else:
    print("\n✅ Pas de tendance claire d'overfitting détectée (valid_loss reste stable ou continue de baisser).")

# Écart final train/valid (indicateur de surapprentissage)
gap = valid_losses[-1] - train_losses[-1]
print(f"\nÉcart final (valid_loss - train_loss) : {gap:.4f}")
if gap > 0.3:
    print("   -> Écart important : signe fort d'overfitting.")
elif gap > 0.15:
    print("   -> Écart modéré : overfitting présent mais contenu.")
else:
    print("   -> Écart faible : généralisation correcte.")