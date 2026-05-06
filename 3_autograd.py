import torch
weights=torch.ones(4, requires_grad=True)
for epoch in range(3):
        model_output=(weights*3).sum()
        model_output.backward()
        print(weights.grad)
        weights.grad.zero_()#it makes gradientzero for next epoch 


import torch
weights=torch.ones(4, requires_grad=True)
optimizer=torch.optim.SGD(weights,lr=0.001)
optimizer.zero_grad()

