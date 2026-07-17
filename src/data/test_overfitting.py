import json, matplotlib.pyplot as plt 
with open('models/resnet101_history.json') as f: 
    hist = json.load(f) 
    epochs = [h['epoch'] for h in hist] 
    plt.plot(epochs, [h['train_loss'] for h in hist], label='train_loss') 
    plt.plot(epochs, [h['valid_loss'] for h in hist], label='valid_loss') 
    plt.legend()
    plt.show()
    