import torch 
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn import datasets
import numpy as np
# there are  steps for optimization
# dataset loaders 
# Design a model 
# constract a loss fuction  and optmizer
# training loop
#   forwarad pass
    # backward pass
    # updates weights

x_numpy,y_numpy=datasets.make_regression(n_samples=100,n_features=1,noise=20,random_state=1)
X=torch.tensor(x_numpy.astype(np.float32))
y=torch.tensor(y_numpy.astype(np.float32))
y=y.view(y.shape[0],1)
n_samples,n_features=X.shape
print(n_samples,n_features)

# Model
input_size=n_features
output_size=1
model=nn.Linear(input_size,output_size) #this is a simple example having one layer
# Loss and learning rate
loss=nn.MSELoss()# def lossy(y, y_predicted)  return ((y-y_predicted)**2).mean()
learning_rate=0.01
n_iters=100
optimizer= torch.optim.SGD(model.parameters(),lr=learning_rate)  # with torch.no_grad():  w-=learning_rate*w.grad  # w.grad.zero_()

# training
for epoch in range(n_iters):
    y_pred=model(X) # y_pred=forward(X)
    l=loss(y_pred,y)# def lossy(y, y_predicted)  return ((y-y_predicted)**2).mean()
    l.backward()
    optimizer.step() # with torch.no_grad():  w-=learning_rate*w.grad  # w.grad.zero_()
    optimizer.zero_grad()
    if epoch%10==0:
        print(f"epoc {epoch} loss ={l.item():.8f}")
predicted=model(X).detach().numpy()
plt.plot(x_numpy,y_numpy,"ro")
plt.plot(x_numpy,predicted,"b")
plt.show()