import torchvision
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

test_set=torchvision.datasets.CIFAR10("./datasets",train=False,transform=torchvision.transforms.ToTensor())

test_loader=DataLoader(test_set,batch_size=64,shuffle=True,num_workers=0,drop_last=True)

img,target=test_set[0]
print(img.shape)
print(target)

writer=SummaryWriter("logs")
for epoch in range(2):
    step=0
    for data in test_loader:
        imgs,targets=data
        # print(imgs.shape)
        # print(targets)
        writer.add_images("Epoch:{}".format(epoch),imgs,step)#注意是add_images  加s
        step+=1

writer.close()