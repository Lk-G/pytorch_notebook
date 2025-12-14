import torch
import torchvision
from torch.nn import Conv2d
from torch.utils.data import DataLoader
from torch import nn
from torch.utils.tensorboard import SummaryWriter

writer=SummaryWriter("logs")


test_set=torchvision.datasets.CIFAR10("./datasets",train=False,transform=torchvision.transforms.ToTensor())
dataloader=DataLoader(test_set,batch_size=64,shuffle=True)


class GAO(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1=Conv2d(in_channels=3,out_channels=6,kernel_size=3,stride=1,padding=0)

    def forward(self,x):
        x=self.conv1(x)
        return x

gao=GAO()
print(gao)

step=0

for data in dataloader:
    img,target=data
    writer.add_image("input",img,global_step=step,dataformats="NCHW")
    output=gao(img)
    # print(output.shape)
    output=torch.reshape(output,(-1,3,30,30))
    writer.add_image("output",output,global_step=step,dataformats="NCHW")
    step+=1

writer.close()