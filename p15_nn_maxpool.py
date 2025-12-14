import torch
import torchvision
from torch import nn
from torch.nn import MaxPool2d
from torchvision.datasets import CIFAR10
from torchvision import transforms
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader


writer=SummaryWriter("logs")

test_set=CIFAR10("./datasets",train=False,transform=transforms.ToTensor())
dataloader=DataLoader(test_set,batch_size=64)


input = torch.tensor([[1,2,0,3,1],
                     [0,1,2,3,1],
                     [1,2,1,0,0],
                     [5,2,3,1,1],
                     [2,1,0,1,1]],dtype=torch.float32)

input=torch.reshape(input,(-1,1,5,5))
print(input.shape)
class GAO(nn.Module):
    def __init__(self):
        super().__init__()
        self.maxpool1=MaxPool2d(3,ceil_mode=False)

    def forward(self, input):
        output=self.maxpool1(input)
        return output

gao=GAO()
torch.save(gao,'./models/gao_3.pth')
out=gao(input)
print(out)

step=0

for data in dataloader:
    img,target=data
    writer.add_image("原图",img,step,dataformats="NCHW")
    max_pool=gao(img)
    writer.add_image("max_pool",max_pool,step,dataformats="NCHW")
    step+=1

writer.close()