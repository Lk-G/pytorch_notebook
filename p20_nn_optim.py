import  torch
import torchvision.datasets
from torch import nn
from torch.nn import L1Loss, Sequential, Conv2d, Flatten

test_set=torchvision.datasets.CIFAR10("./datasets",train=False,transform=torchvision.transforms.ToTensor())
dataloader=torch.utils.data.DataLoader(test_set,batch_size=64,drop_last=True)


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

loss_cross=nn.CrossEntropyLoss()
lenet=LeNet_2()
optim=torch.optim.Adam(lenet.parameters(),lr=0.01)

for epoch in range(20):
    running_loss=0.0
    for data in dataloader:
        img, target = data
        out = lenet(img)
        rueult_loss = loss_cross(out, target)
        optim.zero_grad()
        rueult_loss.backward()
        optim.step()
        running_loss+=rueult_loss
    print(running_loss)


