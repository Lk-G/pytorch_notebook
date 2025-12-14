import torch
from torch import nn
from torch.nn import Sequential, Conv2d, Flatten


class LeNet_2(nn.Module):
    def __init__(self):
        super().__init__()
        self.model=(Sequential(
            Conv2d(3,32,5,stride=1,padding=2),
            nn.MaxPool2d(kernel_size=2),
            Conv2d(32,32,5,padding=2,stride=1),
            nn.MaxPool2d(kernel_size=2),
            Conv2d(32,64,kernel_size=5,padding=2,stride=1),
            nn.MaxPool2d(kernel_size=2),
            Flatten(),
            nn.Linear(1024,64),
            nn.Linear(64,10),
        ))

    def forward(self,input):
        out=self.model(input)
        return out


if __name__ == '__main__':
    lenet=LeNet_2()
    input=torch.ones((64,3,32,32))
    out=lenet(input)
    print(out.shape)