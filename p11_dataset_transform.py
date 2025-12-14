import torchvision
from torch.utils.tensorboard import SummaryWriter


dataset_transform=torchvision.transforms.Compose(
    [torchvision.transforms.ToTensor()]
)

train_set=torchvision.datasets.CIFAR10("./datasets",train=True,transform=dataset_transform,download=True)
test_set=torchvision.datasets.CIFAR10("./datasets",train=False,transform=dataset_transform,download=True)

print(test_set[0])
img,target=test_set[0]

writer=SummaryWriter("logs")

for i in range(10):
    img, target = test_set[i]
    writer.add_image("train_set",img,i)

writer.close()