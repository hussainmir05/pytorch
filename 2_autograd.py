import torch 
x=torch.randn(3,requires_grad= True)
print(x)
y=x+2
print(y)
z=y*y*2
print(z)
# z=z.mean() IF THERE IS NOT A SACALOR IT WILL NOT WORK SO WE HAVE TO CREATE A GRAD OF SAME SIZE 
print(z)
v=torch.tensor([0.1,1,0.001])
z.backward(v)#dz/dx
print(x.grad)



print("how to  prevent grad from tracking")
print("there are three ways 1 x.requties_GRAD(False)")
x=torch.randn(3,requires_grad= True)
print(x)
x.requires_grad_(False)
print(x)


print("the secound method is x.detach()")
x=torch.randn(3,requires_grad= True)
y=x.detach()
print(y)

print("the third method is with torch.no_grad")
x=torch.randn(3,requires_grad= True)
y=x+2
print(y)
with torch.no_grad():
    y=x+2
    print(y)