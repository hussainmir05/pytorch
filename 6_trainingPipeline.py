import torch 
import torch.nn as nn
# there are  steps for optimization
# dataset loaders 
# Design a model 
# constract a loss fuction  and optmizer
# training loop
#   forwarad pass
    # backward pass
    # updates weights

X=torch.tensor([[1],[2],[3],[4]],dtype=torch.float32)
Y=torch.tensor([[2],[4],[6],[8]],dtype=torch.float32)
# we dont use weights as it they are initilized by .nn module
x_test=torch.tensor([5],dtype=torch.float32)
n_samples,n_features=X.shape
print(n_samples,n_features)

input_size=n_features
output_size=n_features
model=nn.Linear(input_size,output_size) #this is a simple example having one layer
loss=nn.MSELoss()# def lossy(y, y_predicted)  return ((y-y_predicted)**2).mean()
learning_rate=0.01
n_iters=100
optimizer= torch.optim.SGD(model.parameters(),lr=learning_rate)  # with torch.no_grad():  w-=learning_rate*w.grad  # w.grad.zero_()
print(f"prediction before training {model(x_test).item():.3f}")
for epoch in range(n_iters):
    y_pred=model(X) # y_pred=forward(X)
    l=loss(Y,y_pred)# def lossy(y, y_predicted)  return ((y-y_predicted)**2).mean()
    l.backward()
    optimizer.step() # with torch.no_grad():  w-=learning_rate*w.grad  # w.grad.zero_()
    optimizer.zero_grad()
    if epoch%10==0:
        [w,b]=model.parameters()
        print(f"epoc {epoch} w={w[0][0]:.3f} loss ={l:.8f}")
    
print(f"prediction after training {model(x_test).item():.3f}")

