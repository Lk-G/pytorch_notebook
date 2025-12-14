import torch
from torch import nn
from torchvision.datasets import CIFAR10
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms
import torchvision
from torch.utils.data import DataLoader

input=torch.tensor([[1,-0.5],
                    [-1,3]],dtype=torch.float32)

input=torch.reshape(input,(-1,1,2,2))
print(input.shape)


class GAO(nn.Module):
    def __init__(self):
        super().__init__()
        # self.nonliner=nn.ReLU(inplace=False)
        self.nonliner=nn.Sigmoid()

    def forward(self,input):
        output=self.nonliner(input)
        return output

gao=GAO()
out=gao(input)
print(out)


writer=SummaryWriter("logs")
test_set=CIFAR10("./datasets",train=False,transform=transforms.ToTensor())
datasets=DataLoader(test_set,batch_size=64)
step=0
for data in datasets:
    img,target=data
    writer.add_image("原图",img,step,dataformats="NCHW")
    out=gao(img)
    writer.add_image("nonliner",out,step,dataformats="NCHW")
    step+=1


writer.close()
