import torch
import torch.nn as nn

# torch.save(arg, PATH)
# torch.load(PATH)
# torch.load_state_dict(arg)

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
model=NeuralNet(5,5,5)

learning_rate=0.01
optimizer=torch.optim.SGD(model.parameters(),lr=learning_rate)
# print(optimizer.state_dict())
print(optimizer)
print(optimizer.state_dict())
print(model)
print(model.state_dict())

checkpoint={
    "epoch":90,
    "model_state":model.state_dict(),
    "optim_state":optimizer.state_dict()
}

torch.save(checkpoint, "checkpoint.pth")