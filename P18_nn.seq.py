import torch
from torch import nn
from torch.nn import Conv2d, Flatten, Sequential
from torch.utils.tensorboard import  SummaryWriter

class LeNet_1(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1=Conv2d(3,32,5,stride=1,padding=2)
        self.maxpool1=nn.MaxPool2d(kernel_size=2)
        self.conv2=Conv2d(32,32,5,padding=2,stride=1)
        self.maxpool2=nn.MaxPool2d(kernel_size=2)
        self.conv3=Conv2d(32,64,kernel_size=5,padding=2,stride=1)
        self.maxpool3=nn.MaxPool2d(kernel_size=2)
        self.flatten=Flatten()
        self.liner1=nn.Linear(1024,64)
        self.liner2=nn.Linear(64,10)

        self.model=Sequential(
            Conv2d(3,32,5,stride=1,padding=2),
            nn.MaxPool2d(kernel_size=2),
            Conv2d(32,32,5,padding=2,stride=1),
            nn.MaxPool2d(kernel_size=2),
            Conv2d(32,64,kernel_size=5,padding=2,stride=1),
            nn.MaxPool2d(kernel_size=2),
            Flatten(),
            nn.Linear(1024,64),
            nn.Linear(64,10),
        )

    def forward(self,input):
        x=self.conv1(input)
        x=self.maxpool1(x)
        x=self.conv2(x)
        x=self.maxpool2(x)
        x=self.conv3(x)
        x=self.maxpool3(x)
        x=self.flatten(x)
        x=self.liner1(x)
        out=self.liner2(x)
        return out


class LeNet_2(nn.Module):
    def __init__(self):
        super().__init__()
        self.model=Sequential(
            Conv2d(3,32,5,stride=1,padding=2),
            nn.MaxPool2d(kernel_size=2),
            Conv2d(32,32,5,padding=2,stride=1),
            nn.MaxPool2d(kernel_size=2),
            Conv2d(32,64,kernel_size=5,padding=2,stride=1),
            nn.MaxPool2d(kernel_size=2),
            Flatten(),
            nn.Linear(1024,64),
            nn.Linear(64,10),
        )

    def forward(self,input):
        out=self.model(input)
        return out








lenet=LeNet_2()
print(lenet)


input=torch.ones((64,3,32,32))
out=lenet(input)
print(out.shape)

writer=SummaryWriter("logs")
writer.add_graph(lenet,input)
writer.close()
