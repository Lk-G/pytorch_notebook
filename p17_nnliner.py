import torch
import torchvision

from torch import utils, nn

test_set=torchvision.datasets.CIFAR10("./datasets",train=False,transform=torchvision.transforms.ToTensor(),download=True)
dataloader=utils.data.DataLoader(test_set,batch_size=64,drop_last=True)

class GAO(nn.Module):
    def __init__(self):
        super().__init__()
        self.liner=nn.Linear(196608,10)

    def forward(self,input):
        output=self.liner(input)
        return output

gao=GAO()
# # torch.save(gao,'./models/gao.pth')
# step=0
for data in dataloader:
    img,target=data
    print(img.shape)
    out=torch.reshape(img,(1,1,1,-1))
    t1=torch.flatten(img)
    print(t1.shape)
    # print(out.shape)
    out=gao(t1)
    print(out.shape)