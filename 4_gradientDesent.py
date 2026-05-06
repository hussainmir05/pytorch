import torch
X=torch.tensor([1,2,3,4],dtype=torch.float16)
Y=torch.tensor([2,4,6,8],dtype=torch.float16)
w=torch.tensor(0, dtype=torch.float32, requires_grad=True)
def forward(X):
    return w*X
def lossy(y, y_predicted):
    return ((y-y_predicted)**2).mean()
print(f"prediction before training {forward(5):.3f}")
learning_rate=0.01
n_iters=500
for epoch in range(n_iters):
    y_pred=forward(X)
    l=lossy(Y,y_pred)
    l.backward()
    with torch.no_grad():
        # print(f"w={w}  , lr={learning_rate},w=={w}  ,wgrad={w.grad}")
        w-=learning_rate*w.grad
    w.grad.zero_()
    if epoch%5==0:
        print(f"epoc {epoch} w={w:.3f} loss ={l:.8f}")
    
print(f"prediction after training {forward(5):.3f}")

