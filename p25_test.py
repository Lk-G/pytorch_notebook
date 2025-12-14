import torch
import torchvision.transforms
from PIL import Image
from torch import nn
from torch.nn import Sequential, Conv2d, Flatten

img_path='./datasets/dog.png'

img=Image.open(img_path)
img=img.convert("RGB")
print(img)

transform=torchvision.transforms.Compose([
    torchvision.transforms.Resize((32,32)),
    torchvision.transforms.ToTensor()
])

img=transform(img)
print(img.shape)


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

model=torch.load('./models/p23_train2.pth')
print(model)
img=torch.reshape(img,(1,3,32,32))
model.eval()
with torch.no_grad():
    out=model(img)


print(out)
print(out.argmax(1))