import  torch
import torchvision.datasets
from torch import nn
from torch.nn import L1Loss, Sequential, Conv2d, Flatten

inputs=torch.tensor([1,2,3],dtype=torch.float32)
target=torch.tensor([3,3,4],dtype=torch.float32)

inputs=torch.reshape(inputs,(1,1,1,3))
target=torch.reshape(target,(1,1,1,3))


loss=L1Loss()

result=loss(inputs,target)
print(result)

x=torch.tensor([0.2,0.5,0.3])
y=torch.tensor([1])
x=torch.reshape(x,(1,3))

loss_cross=nn.CrossEntropyLoss()
f=loss_cross(x,y)
print(f)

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


test_set=torchvision.datasets.CIFAR10("./datasets",train=False,transform=torchvision.transforms.ToTensor())
dataloader=torch.utils.data.DataLoader(test_set,batch_size=64,drop_last=True)

lenet=LeNet_2()
for data in dataloader:
    img,target=data
    out=lenet(img)
    # print(out)
    # print(target)
    rueult_loss=loss_cross(out,target)
    print(rueult_loss)
    rueult_loss.backward()
    print("OK")