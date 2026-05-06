import torchvision.models as models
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
import pandas as pd 
from glob import glob
import cv2
from PIL import Image
import numpy as np
import sys

from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.tensorboard import SummaryWriter

# hyperparameters
input_size=256*256*7 #28*28
hidden_size=114#28*28z
num_classes=10#28*28z
num_epochs=10#28*28z
batch_size=120#28*28z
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
           pcl_name =fr"C:\Users\khadi\Desktop\FirstSem\dataset\Dataset-by-joe\Train\3dp\{spl[-1][:-4]}.npy"
           thermal_name = fr"C:\Users\khadi\Desktop\FirstSem\dataset\Dataset-by-joe\Train\thermal\{spl2[0]}-{spl2[1]}.jpg"
        elif self.flag == False:
           pcl_name = fr"C:\Users\khadi\Desktop\FirstSem\dataset\Dataset-by-joe\Valid\3dp\{spl[-1][:-4]}.npy"
           thermal_name = fr"C:\Users\khadi\Desktop\FirstSem\dataset\Dataset-by-joe\Valid\thermal\{spl2[0]}-{spl2[1]}.jpg"
        thermal_img = Image.open(thermal_name)
        point_cloud_data = np.load(pcl_name)

        point_cloud_tensor = torch.from_numpy(point_cloud_data)
        batched_cloud = point_cloud_tensor.unsqueeze(0).unsqueeze(0)
        resized_image = F.interpolate(batched_cloud.permute(0, 3, 1, 2), size=(256, 256), mode='bicubic').squeeze(0)
        #resized_image = self.HFlip(resized_image)
        #resized_image = self.VFlip(resized_image)
        
        colored_img = cv2.imread(self.img_list[idx])
        hsv_img = cv2.cvtColor(colored_img, cv2.COLOR_BGR2HSV)
        #H = hsv_img[:, :, 0]
        V = hsv_img[:, :, 2]
        #h = torch.from_numpy(H).unsqueeze(0)
        #h = transforms.Resize((256, 256), interpolation=transforms.InterpolationMode.BICUBIC)(h)
        #h = self.HFlip(h)
        #h = self.VFlip(h)
        
        v = torch.from_numpy(V).unsqueeze(0)
        v = transforms.Resize((256, 256), interpolation=transforms.InterpolationMode.BICUBIC)(v)
        #v = self.HFlip(v)
        #v = self.VFlip(v)
        
        thermaled_img = cv2.imread(thermal_name)
        
        thermaled_img = torch.from_numpy(thermaled_img)
        thermaled_img = transforms.Resize((256, 256))(thermaled_img.permute(2, 1, 0))
        #thermaled_img = self.HFlip(thermaled_img)
        #thermaled_img = self.VFlip(thermaled_img)
        
        cat_data = torch.cat([resized_image, thermaled_img,v], dim=0) #h, v], dim=0)
      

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

class customDataLoader(pl.LightningDataModule):
    def __init__(self):
        super().__init__()
        path_train=r"C:\Users\khadi\Desktop\FirstSem\dataset\Dataset-by-joe\Train\img\*.png"
        path_valid=r"C:\Users\khadi\Desktop\FirstSem\dataset\Dataset-by-joe\Valid\img\*.png"

        self.train_dataset= CustomDataset(data_path=path_train, Train = True)
        self.Valid_dataset=CustomDataset(data_path=path_valid, Train = False)

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=30,num_workers=27 ,shuffle=False)
    def valid_dataloader(self):
        return DataLoader(dataset=self.Valid_dataset, batch_size=30,num_workers=27, shuffle=False)
    
class NeuralNet(pl.LightningModule):
    def __init__(self,input_size,hidden_size,output_classes):
        super(NeuralNet,self).__init__()

        self.model = models.resnet18(pretrained=True)
        # Modify the first convolutional layer to accept 7 input channels
        self.model.conv1 = nn.Conv2d(7, 64, kernel_size=7, stride=2, padding=3, bias=False)
        # Modify the fully connected layer to match the number of classes
        self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)
        self.writer = SummaryWriter()

    def forward(self, x):
        return self.model(x)
      
    def training_step(self, batch, batch_idx):
        # training_step defines the train loop.
        # it is independent of forward
        # images,labels = batch
          
        images = batch['image']
        labels = batch['labels']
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
        # images,labels = batch
        images = batch['image']
        labels = batch['labels']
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
        path=r"C:\Users\khadi\Desktop\FirstSem\dataset\Dataset-by-joe\Train\img\*.png"
        train_dataset = CustomDataset(data_path=path, Train = True)
        return DataLoader(dataset=train_dataset, batch_size=30, shuffle=True)
    
    def val_dataloader(self):
        path=r"C:\Users\khadi\Desktop\FirstSem\dataset\Dataset-by-joe\Valid\img\*.png"
        val_dataset= CustomDataset(data_path=path, Train = False)
        return DataLoader(dataset=val_dataset, batch_size=30, shuffle=False)


if __name__=="__main__":
    logger = TensorBoardLogger("tb_logs", name="HUSSAIN")
    trainer=Trainer(logger=logger, max_epochs=num_epochs,fast_dev_run=False)
    model=NeuralNet(input_size,hidden_size,num_classes)
    trainer.fit(model)
    
    sample_input = torch.randn(1, 7, 224, 224)  # Modify dimensions as needed

    # Add the model graph to TensorBoard
    logger.experiment.add_graph(model, sample_input)
    
