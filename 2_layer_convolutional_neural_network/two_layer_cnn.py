# CNN per testare le performance sul dataset MNIST

#import pennylane as qml 
import torch

from sklearn.datasets import make_moons
from torchvision import datasets, transforms

#import qneuron
import numpy as np

#dev=qml.device("default.qubit", wires=2) #crea un simulatore usando quello stndard fornito dalla libreria pennylane

#-CREATE TRAINING SET-#
# Concentrating on the first 200 samples
n_samples = 200

X_train = datasets.MNIST(root='./data', train=True, download=True,transform=transforms.Compose([transforms.ToTensor()]))

#Lascia solo le cifre 0 e 1 per rendere il dataset binario  
idx = np.append(np.where(X_train.targets == 0)[0][:n_samples],np.where(X_train.targets == 1)[0][:n_samples])

X_train.data = X_train.data[idx]
X_train.targets = X_train.targets[idx]

train_loader = torch.utils.data.DataLoader(X_train, batch_size=1, shuffle=True)
#-CREATE TEST SET-#
n_samples = 50

X_test = datasets.MNIST(root='./data', train=False, download=True,transform=transforms.Compose([transforms.ToTensor()]))

idx = np.append(np.where(X_test.targets == 0)[0][:n_samples],np.where(X_test.targets == 1)[0][:n_samples])
X_test.data = X_test.data[idx]
X_test.targets = X_test.targets[idx]

test_loader = torch.utils.data.DataLoader(X_test, batch_size=1, shuffle=True)

#define the network#
n_layers = 8
#trasforma ogni immagine MNIST da forma (1, 28, 28) a un vettore di 784 valori, necessario perché Linear si aspetta un vettore di caratteristiche
flatten = torch.nn.Flatten()
classical_layer_1 = torch.nn.Linear(28 * 28, 64)
activation_layer = torch.nn.ReLU()
classical_layer_2 = torch.nn.Linear(64, 1)
# il layer sigmoid è necessario per la classificazione binaria 
# in quanto restituisce un output compreso tra 0 e 1 
# questo output è piu facilmente interpretato come una probabilità, tra due classi, 0 e 1
sigmoid = torch.nn.Sigmoid() 
layers = [flatten, classical_layer_1, activation_layer, classical_layer_2, sigmoid]
# con il metodo Sequential si uniscono vari livelli passati come input 
model = torch.nn.Sequential(*layers)
#define an optimizer to change the weights [opt = torch.optim.Adam(model.parameters(), lr=0.001)]
opt = torch.optim.SGD(model.parameters(), lr=0.2)

# Calculate the loss function #
loss = torch.nn.BCELoss() # è adatta a confrontare una probabilità prevista con un’etichetta binaria

#Train the model#
epochs = 10
loss_list = []
model.train()
for epoch in range(epochs):
    total_loss = []
    for batch_idx, (data, target) in enumerate(train_loader):
        opt.zero_grad()
        out=model(data)
        target=target.float().reshape(-1, 1)
        loss_evaluated = loss(out, target)#problemi qua prova a vedere di implemetare con esempio in penny lane
        loss_evaluated.backward()
        total_loss.append(loss_evaluated.item())
        opt.step()
    loss_list.append(sum(total_loss)/len(total_loss))
    print('Training [{:.0f}%]\tLoss: {:.4f}'.format(100. * (epoch + 1) / epochs, loss_list[-1]))

#Test the model#
model.eval()
correct = 0
total = 0
# Disabilitiamo temporaneamente la costruzione del grafo computazionale per il calcolo dei gradienti
# Nel caso in cui non facciamo training, non è necessario calcolare i gradienti, quindi possiamo disabilitare questa funzionalità per risparmiare memoria e velocizzare il processo di inferenza.
with torch.no_grad():
    # Iteriamo sui dati di test, test_loader è un oggetto DataLoader che fornisce i dati di test
    # data sono le immagini di input e target sono le label corrispondenti
    for data, target in test_loader:
        output = model(data)
        predicted = (output.squeeze() >= 0.5).long()
        correct += (predicted == target).sum().item()
        total += target.size(0)

accuracy = 100. * correct / total
print(f"Test accuracy: {accuracy:.2f}%")