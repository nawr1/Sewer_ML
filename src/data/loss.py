import matplotlib.pyplot as plt

epochs = list(range(1, 14))
train_loss = [0.9091, 0.7218, 0.6303, 0.5739, 0.5478, 0.5171, 0.5358, 0.4948, 0.4782, 0.4593, 0.4732, 0.4556, 0.4812]
valid_loss = [0.6832, 0.6537, 0.6122, 0.6234, 0.6604, 0.5925, 0.5766, 0.5655, 0.5617, 0.6055, 0.5802, 0.5992, 0.6001]
f2_ciw = [0.4893, 0.4709, 0.5086, 0.4841, 0.4977, 0.5377, 0.5215, 0.5515, 0.5534, 0.5981, 0.5591, 0.5812, 0.5478]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))


ax1.plot(epochs, train_loss, label='Train Loss', color='#1f77b4', marker='o', markersize=4, lw=2)
ax1.plot(epochs, valid_loss, label='Valid Loss', color='#ff7f0e', marker='s', markersize=4, linestyle='--', lw=2)
ax1.axvline(x=10, color='red', linestyle=':', label='Best Model (Ep. 10)')
ax1.set_title('Courbes de Perte (BCE Weighted)')
ax1.set_xlabel('Époques')
ax1.set_ylabel('Loss')
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(epochs, f2_ciw, label='F2-CIW Score', color='#2ca02c', marker='D', markersize=4, lw=2)
ax2.axvline(x=10, color='red', linestyle=':', label='Max: 0.5981')
ax2.set_title('Évolution de la métrique F2-CIW')
ax2.set_xlabel('Époques')
ax2.set_ylabel('Score F2-CIW')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('loss_f2_curves.png', dpi=300)
plt.show()
