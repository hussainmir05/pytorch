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
for par in model.parameters():
    print(par)

print("+===============>saving model<==========")
# ###Not preffered
# train your model
# after training
# FILE="SaveModel.pth"
# torch.save(model,FILE)
# moodel=torch.load(FILE)
# moodel.eval()
# for par in moodel.parameters():
#     print(par)
print("+===============>saving model<==========")
FILE="SaveModelDICT.pth"
torch.save(model.state_dict(),FILE)
# loaded_model
loaded_model=NeuralNet(5,5,5)
loaded_model.load_state_dict(torch.load(FILE))
loaded_model.eval()
for prram in loaded_model.parameters():
    print(prram)

# print("model.state_dict()")
# print(model.state_dict())

