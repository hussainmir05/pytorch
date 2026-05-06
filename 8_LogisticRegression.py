import torch 
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.preprocessing import StandardScaler

from sklearn.model_selection import train_test_split
import numpy as np
# there are  steps for optimization
# dataset loaders 
# Design a model 
# constract a loss fuction  and optmizer
# training loop
#   forwarad pass
    # backward pass
    # updates weights
bc=datasets.load_breast_cancer()
X,y=bc.data, bc.target
n_samples,n_features=X.shape
print(n_samples,n_features)
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=1234)
# scale
sc=StandardScaler()
X_train=sc.fit_transform(X_train)
X_test=sc.transform(X_test)
# convert into tensor
X_train=torch.from_numpy(X_train.astype(np.float32))
X_test=torch.from_numpy(X_test.astype(np.float32))
y_train=torch.from_numpy(y_train.astype(np.float32))
y_test=torch.from_numpy(y_test.astype(np.float32))
# convert in to one vector
y_train=y_train.view(y_train.shape[0],1)
y_test=y_test.view(y_test.shape[0],1)


# Model
class LogisticRegression(nn.Module):
    def __init__(self,n_inpu_features):
        super(LogisticRegression,self).__init__()
        self.linear=nn.Linear(n_inpu_features,1)
    def forward(self,x):
        y_pred=torch.sigmoid(self.linear(x))
        return y_pred
model=LogisticRegression(n_features)


# Loss and optimizer
learning_rate=0.01
Critertion=nn.BCELoss()
# Critertion=nn.MSELoss()# def lossy(y, y_predicted)  return ((y-y_predicted)**2).mean()
optimizer= torch.optim.SGD(model.parameters(),lr=learning_rate)  # with torch.no_grad():  w-=learning_rate*w.grad  # w.grad.zero_()

# training loop
n_iters=100

for epoch in range(n_iters):
    # forward pass and loss
    y_pred=model(X_train) # y_pred=forward(X)
    l=Critertion(y_pred,y_train)# def lossy(y, y_predicted)  return ((y-y_predicted)**2).mean()

    # backpass
    l.backward()

    # updates
    optimizer.step() # with torch.no_grad():  w-=learning_rate*w.grad  # w.grad.zero_()
    optimizer.zero_grad()
    if epoch%10==0:
        print(f"epoc {epoch} loss ={l.item():.8f}")

with torch.no_grad():
    y_pred=model(X_test)
    y_pred_cls=y_pred.round()
    acc=y_pred_cls.eq(y_test).sum()/float(X_test.shape[0])
    print(f"accuracy=={acc:.4f}")
