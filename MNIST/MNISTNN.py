import torch
from torch import nn
from torchvision import datasets
from torchvision.transforms import ToTensor
from torch.utils.data import DataLoader

device = (
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)
# print(f"Using {device} device")

class NeuralNet(nn.Module):
    
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(784, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 10)
        )
        
    def forward(self, x):
        x=self.flatten(x)
        out = self.linear_relu_stack(x)
        return out

MNIST_Model = NeuralNet().to(device)
# print(MNIST_Model)

def train_model(dataloader, model, loss_fn, optimizer):
    size = len(dataloader.dataset)
    model.train()
    correct = 0
    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)
        
        pred = model(X)
        loss = loss_fn(pred, y)
            
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        
        correct += (pred.argmax(1) == y).type(torch.float).sum().item()
        
        if (batch + 1) == len(dataloader):
            loss, accuracy = loss.item(), correct / size
            print(f"Accuracy: {100*accuracy:>0.1f}%, Loss: {loss:>7f}  [{size:>5d}/{size:>5d}]")

def test_model(dataloader, model, loss_fn):
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    model.eval()
    test_loss, correct = 0, 0
    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            pred = model(X)
            test_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()
    test_loss /= num_batches
    correct /= size
    print(f"Test Error: \n Accuracy: {(100*correct):>0.1f}%, Avg loss: {test_loss:>8f} \n")

training_data = datasets.MNIST(
    root = "data",
    train = True,
    download = True,
    transform = ToTensor(),    
)

testing_data = datasets.MNIST(
    root = "data",
    train = False,
    download=True,
    transform=ToTensor(),
)

batch = 32
train_dataloader = DataLoader(training_data, batch_size = batch)
test_dataloader = DataLoader(testing_data, batch_size = batch)



# X = torch.rand(2, 1, 28, 28, device=device)
# logits = MNIST_Model(X)
# pred_probab = nn.Softmax(dim=1)(logits)
# y_pred = pred_probab.argmax(1)
# print(f"Predicted class: {logits}")

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(MNIST_Model.parameters(), lr = 0.001)

epochs = 5
for t in range(epochs):
    print(f"Epoch {t+1}\n-------------------------------")
    optimizer.lr = 0.01 / ((t+1)**2)
    train_model(train_dataloader, MNIST_Model, loss_fn, optimizer)
    print(optimizer.lr)
print("Done!")

test_model(test_dataloader, MNIST_Model, loss_fn)

# torch.save(MNIST_Model.state_dict(), "MNIST_Model.pth")
# print("Saved PyTorch Model State to MNIST_Model.pth")

# model = NeuralNet().to(device)
# model.load_state_dict(torch.load("MNIST_Model.pth", weights_only=True))
