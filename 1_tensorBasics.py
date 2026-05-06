import torch 
# for empty 
print("empty ")
x= torch.empty(1) # 1D empty array
print(x) 
x= torch.empty(3) # 1D empty array
print(x) 
x= torch.empty(2,2) # 1D empty array
print(x)


print("rand ")
x= torch.rand(1) # 1D empty array
print(x) 
x= torch.rand(3) # 1D empty array
print(x) 
x= torch.rand(2,2) # 1D empty array
print(x)


print("zeros ")
x= torch.zeros(1) # 1D empty array
print(x) 
x= torch.zeros(3) # 1D empty array
print(x) 
x= torch.zeros(2,2) # 1D empty array
print(x)
x= torch.ones(2,3,2) # 1D empty array
print(x)
print(x.dtype)
x= torch.ones(2,3,2, dtype=torch.float16) # torch.int64, torch.float64, float16
print(x.dtype)


# Add mul 
x= torch.rand(2,2)
y= torch.rand(2,2)
y.add(x)
print(y)
y.add_(x)# _inplace operation==> modify y with the rsults 
print(y)
z=x+y #same as z=torch.add(x,y),mul 
print(z)
z=torch.add(x,y)
print(z)


print("Slicing" )
x= torch.rand(5,3)
print(x)
print(x[1:,:])# rows and columns
print(x[1:2,:])# rows and columns
print(x[1,:])# rows and columns
print(x[1,1].item())# 


print("size and reshape")
x=torch.rand(4,4)
print(x)
y=x.view(-1,8)
print(y)
y=x.view(8,-1)
print(y)

print( " if we are working in cpu and converted the torch.tensor to numpy and when we make change in any of the arry it will change both because the location of both is same")

import numpy as np
a=torch.ones(5)
print(a)
b=a.numpy()
print(type(b))
print(b)
a.add_(1)
print(a)
print(b)
a=np.ones(5)
print(a)
b=torch.from_numpy(a)
print(type(b))
print(b)
b+=1
print(a)
print(b)

print( " in gpu we cannot process numpy ")
if torch.cuda.is_available():
    device=torch.device('cuda')
    a=torch.ones(5,device=device)
    b = a.cpu().numpy()    
    print(a)
    print(b)
    b+=1
    print(a)
    print(b)

    z=z.to('cpu')
    print(a)
    print(b)
    y=torch.ones(5)
    y=y.to(device)
    a=a+y
    a=z.to(device)
