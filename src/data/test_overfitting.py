import json
import matplotlib.pyplot as plt

with open('models/resnet101_history.json') as f:
    hist = json.load(f)

epochs = [h['epoch'] for h in hist]
train_losses = [h['train_loss'] for h in hist]
valid_losses = [h['valid_loss'] for h in hist]
plt.plot(epochs, train_losses, label='train_loss')
plt.plot(epochs, valid_losses, label='valid_loss')
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.title("Train vs Valid Loss")
plt.show()

best_valid_loss = min(valid_losses)
best_epoch = epochs[valid_losses.index(best_valid_loss)]
print(f"\nBest valid_loss: {best_valid_loss:.4f} at epoch {best_epoch}")
print(f"Last valid_loss: {valid_losses[-1]:.4f} at epoch {epochs[-1]}")

overfitting_start = None
worse_streak = 0
for i in range(1, len(valid_losses)):
    if valid_losses[i] > valid_losses[i-1]:
        worse_streak += 1
        if worse_streak >= 3 and overfitting_start is None:
            overfitting_start = epochs[i - 2]
    else:
        worse_streak = 0

if overfitting_start:
    print(f"\nOverfitting detected starting at epoch {overfitting_start}")
    print(f" The model keeps improving on train but not on valid after this epoch.")
else:
    print("\nNo clear overfitting trend detected (valid_loss stays stable or keeps decreasing).")

gap = valid_losses[-1] - train_losses[-1]
print(f"\nFinal gap (valid_loss - train_loss): {gap:.4f}")
if gap > 0.3:
    print("Large gap: strong sign of overfitting.")
elif gap > 0.15:
    print("Moderate gap: overfitting present but contained.")
else:
    print("Small gap: healthy generalization.")