import torch
from torch import nn


class Gao(nn.Module):
    def __init__(self):  #注意是init不是int
        super().__init__()

    def forward(self,input):
        output=input+1
        return output

gao=Gao()
x=torch.tensor(0.01)
out=gao(x)
print(out)