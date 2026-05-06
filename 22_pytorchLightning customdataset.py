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
import pandas as pd 
from glob import glob
import cv2
from PIL import Image
import numpy as np
import sys

# hyperparameters
input_size=256*256*4 #28*28
hidden_size=100#28*28z
num_classes=10#28*28z
num_epochs=5#28*28z
batch_size=100#28*28z
lr=0.001#28*28z

# Define a custom dataset class
class CustomDataset(Dataset):
    def __init__(self, data_path, Train,transform=None):
        self.data_path = data_path
        self.img_list = glob(data_path)
        self.flag = Train
        # self.HFlip = transforms.RandomHorizontalFlip(p = 0.5)
        # self.VFlip = transforms.RandomVerticalFlip(p = 0.5)
    def __len__(self):
        return len(self.img_list)   
    def __getitem__(self, idx):
        spl = self.img_list[idx].split("\\")
        spl2 = spl[-1][:-4].split('_')
        if self.flag == True:
        #    pcl_name =fr"C:\Users\hussainmir05\Material Recognization\FirstSem\dataset\Dataset-by-joe\Train\3dp\{spl[-1][:-4]}.npy"
           thermal_name = fr"C:\Users\hussainmir05\Material Recognization\FirstSem\dataset\Dataset-by-joe\Train\thermal\{spl2[0]}-{spl2[1]}.jpg"
        elif self.flag == False:
        #    pcl_name = fr"C:\Users\hussainmir05\Material Recognization\FirstSem\dataset\Dataset-by-joe\Valid\3dp\{spl[-1][:-4]}.npy"
           thermal_name = fr"C:\Users\hussainmir05\Material Recognization\FirstSem\dataset\Dataset-by-joe\Valid\thermal\{spl2[0]}-{spl2[1]}.jpg"
        
        colored_img = cv2.imread(self.img_list[idx])
        hsv_img = cv2.cvtColor(colored_img, cv2.COLOR_BGR2HSV)
        V = hsv_img[:, :, 2]
        v = torch.from_numpy(V).unsqueeze(0)
        v = transforms.Resize((256, 256), interpolation=transforms.InterpolationMode.BICUBIC)(v)
        thermaled_img = cv2.imread(thermal_name)
        
        thermaled_img = torch.from_numpy(thermaled_img)
        thermaled_img = transforms.Resize((256, 256))(thermaled_img.permute(2, 1, 0))
        cat_data = torch.cat([ thermaled_img,v], dim=0) #h, v], dim=0)
      

        # cv2.imshow(cat_data)
        if int(spl2[0]) == 1 or  int(spl2[0]) == 2 or int(spl2[0]) == 3:
           label = np.int64(0)
        elif int(spl2[0]) == 4 or  int(spl2[0]) == 5 or int(spl2[0]) == 6:
           label = np.int64(1)
        elif int(spl2[0]) == 7:
           label = np.int64(2)
        # Return the data sample and its corresponding target
        sample = {'image': cat_data, 'labels': label}
        # print(sample)
        return sample
class NeuralNet(pl.LightningModule):
    def __init__(self,input_size,hidden_size,output_classes):
        super(NeuralNet,self).__init__()
        self.flatten = nn.Flatten()
        self.l1=nn.Linear(input_size,hidden_size)
        self.relu=nn.ReLU()
        self.l2=nn.Linear(hidden_size,output_classes)
    def forward(self,x):
        x = self.flatten(x)
        x=self.l1(x)
        x=self.relu(x)
        x=self.l2(x)
        return x
    def training_step(self, batch, batch_idx):
        # training_step defines the train loop.
        # it is independent of forward
        images = batch['image']
        labels=batch['labels']
        # images=images.reshape(-1, 28*28).float()
        images=images.float()
        labels= labels

        # forward pass 
        out=self.forward(images)
        loss=F.cross_entropy(out,labels)
        self.log("train_loss", loss, prog_bar=True, logger=True) 
        return {"loss":loss}

    def validation_step(self, batch, batch_idx):
        # training_step defines the train loop.
        # it is independent of forward
        images = batch['image']
        labels=batch['labels']
        # images=images.reshape(-1, 28*28).float()
        images=images.float()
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
        path=r"C:\Users\hussainmir05\Material Recognization\FirstSem\dataset\Dataset-by-joe\Train\img\*.png"
        train_dataset = CustomDataset(data_path=path, Train = True)
        return DataLoader(dataset=train_dataset, batch_size=30, shuffle=True)
    
    def val_dataloader(self):
        path=r"C:\Users\hussainmir05\Material Recognization\FirstSem\dataset\Dataset-by-joe\Valid\img\*.png"
        val_dataset= CustomDataset(data_path=path, Train = False)
        return DataLoader(dataset=val_dataset, batch_size=30, shuffle=False)

  
if __name__=="__main__":
    logger = TensorBoardLogger("tb_logs", name="my_model")
    trainer=Trainer(logger=logger, max_epochs=num_epochs,fast_dev_run=False)
    trainer=Trainer(logger=logger, max_epochs=num_epochs,fast_dev_run=False)
    model=NeuralNet(input_size,hidden_size,num_classes)
    trainer.fit(model)
    
