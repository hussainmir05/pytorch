print("hello")
import torch
import torch.nn as nn
import torch.utils
import torch.utils.data
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
import numpy as np
import math
import matplotlib.pyplot as plt
from torch.utils.tensorboard import SummaryWriter
writer=SummaryWriter("MNISTHussain1")
# define the path of log files  an drun command " tensorboard --logdir=MNISTHussain " after running file 
import sys

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu' )
print(device)
torch.device('cuda' if torch.cuda.is_available() else 'cpu' )
# hyperparameters
input_size=784 #28*28
hidden_size=100#28*28z
num_classes=10#28*28z
num_epochs=14#28*28z
batch_size=64#28*28z
lr=0.001#28*28z
train_dataset=torchvision.datasets.MNIST(root='./mnist', train=True,transform=transforms.ToTensor(), download=True)
test_dataset=torchvision.datasets.MNIST(root='./mnist', train=False,transform=transforms.ToTensor(), download=True)

train_loader=torch.utils.data.DataLoader(dataset=train_dataset, batch_size=batch_size,shuffle=True)
test_loader=torch.utils.data.DataLoader(dataset=test_dataset, batch_size=batch_size,shuffle=False)
examples=iter(train_loader)
samples,labels=next(examples)
print(labels.shape)#torch.Size([100])
print(samples.shape) #torch.Size([100, 1, 28, 28])[batch,channel,width,height]
# for sample,label in train_loader:
"""
for i in range(6):
    plt.subplot(2,3,i+1)
    plt.imshow(samples[i][0])# here 0 represents the channel
plt.show()

"""
# print(labels)
# print(samples)
# ##==============>><<==========================
img_grid=torchvision.utils.make_grid(samples,nrow=8)
writer.add_image("MNIST Hussain one ",img_grid)
writer.close()
# sys.exit() #the code below this wil not be executed 
# ##==============>><<==========================
 
class NeuralNet(nn.Module):
    def __init__(self,input_size,hidden_size,output_classes):
        super(NeuralNet,self).__init__()
        self.l1=nn.Linear(input_size,hidden_size)
        self.relu=nn.ReLU()
        self.l2=nn.Linear(hidden_size,output_classes)
    def forward(self,x):
        x=self.l1(x)
        x=self.relu(x)
        x=self.l2(x)
        return x
model=NeuralNet(input_size,hidden_size,num_classes).to(device)
#loss and optimizer
criterion= nn.CrossEntropyLoss()
optimizer=torch.optim.Adam(model.parameters(),lr=lr)
# ##==============>><<==========================
try:
    # Move samples to the appropriate device
    samples = samples.to(device)

    # Attempt to add the model graph to TensorBoard
    writer.add_graph(model, samples.reshape(-1, 28*28)) # make same shape like training
    writer.close()
    print("Graph saved successfully!")
except Exception as e:
    print(f"Failed to save graph: {e}")
    sys.exit()
"""""
try:
    writer.add_graph(model , samples.to(-1, 28*28))
    writer.close()
except Exception as e:
    print(f"Failed to save graph: {e}")
    sys.exit()
    """""
# ##==============>><<==========================

# training
n_total_steps=len(train_loader)
running_loss=0
running_correct=0
for epoch in range(num_epochs):
    for i,(images,labels) in enumerate(train_loader):
        #100,1,28,28==batch, 
       
        images=images.reshape(-1, 28*28).float().to(device)
        labels= labels.to(device)

        # forward pass 
        out=model(images)
        loss=criterion(out,labels)
        #  backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        running_loss +=loss.item()
        _,predictions=torch.max(out,1)

        running_correct +=(predictions==labels).sum().item()
        if ((i+1)%100==0):
                print(f"epoch {epoch+1} / {num_epochs} step {i+1} /{n_total_steps}, loss={loss.item():.4f} Accuracy={running_correct / (100 )}")
            

 

                # Log training loss
                writer.add_scalar('training loss', running_loss / 100, epoch * n_total_steps + i)
                running_loss = 0.0

                # Log training accuracy
                accuracy = running_correct / (100 * batch_size)
                writer.add_scalar('accuracy', running_correct/100, epoch * n_total_steps + i)
                running_correct = 0
writer.close()
# test
with torch.no_grad():
     n_correct=0
     n_samples=0

     for images,labels in test_loader:
          
        images=images.reshape(-1, 28*28).float().to(device)
        labels=labels.to(device) 
        out=model(images)
        # value, index
        _,predictions=torch.max(out,1)
        n_samples+=labels.shape[0]
        n_correct+=(predictions==labels).sum().item()
     acc=n_correct/n_samples
     print(f"acc={100*acc}")


          


