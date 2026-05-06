import torch
import torchvision
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import pytorch_lightning as pl
from pytorch_lightning import Trainer
import os
from pytorch_lightning.loggers import TensorBoardLogger

# hyperparameters
input_size=784 #28*28
hidden_size=100#28*28z
num_classes=10#28*28z
num_epochs=5#28*28z
batch_size=100#28*28z
lr=0.001#28*28z
class NeuralNet(pl.LightningModule):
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
    def training_step(self, batch, batch_idx):
        # training_step defines the train loop.
        # it is independent of forward
        images,labels = batch
        
        images=images.reshape(-1, 28*28).float()
        labels= labels

        # forward pass 
        out=self.forward(images)
        loss=F.cross_entropy(out,labels)
        self.log("train_loss", loss, prog_bar=True, logger=True) 
        return {"loss":loss}

    def validation_step(self, batch, batch_idx):
        # training_step defines the train loop.
        # it is independent of forward
        images,labels = batch
        
        images=images.reshape(-1, 28*28).float()
        labels= labels

        # forward pass 
        out=self.forward(images)
        loss=F.cross_entropy(out,labels)
        self.log("val_loss", loss, prog_bar=True, logger=True)
        #  backward and optimizers are not needed in lightning module 
        return {"val_loss":loss}

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=1e-3)
        return optimizer
    def train_dataloader(self):
        train_dataset=torchvision.datasets.MNIST(root='./mnist', train=True,transform=transforms.ToTensor(), download=True)
        return torch.utils.data.DataLoader(dataset=train_dataset,num_workers=27,persistent_workers=True, batch_size=batch_size,shuffle=True)
    
    def val_dataloader(self):
       val_dataset=torchvision.datasets.MNIST(root='./mnist', train=False,transform=transforms.ToTensor(), download=True)
       return torch.utils.data.DataLoader(dataset=val_dataset,num_workers=27,persistent_workers=True,  batch_size=batch_size,shuffle=False)



  
if __name__=="__main__":
    logger = TensorBoardLogger("tb_logs", name="my_model")
    trainer=Trainer(logger=logger, max_epochs=num_epochs,fast_dev_run=False)
    trainer=Trainer(logger=logger, max_epochs=num_epochs,fast_dev_run=False)
    model=NeuralNet(input_size,hidden_size,num_classes)
    trainer.fit(model)
    
