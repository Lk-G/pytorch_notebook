import torch
import torchvision
from torch import nn
from torch.nn import Conv2d, MaxPool2d, Sequential, Flatten
from torch.utils.tensorboard import SummaryWriter
import  time
#GPU训练主要有三部分，
# 网络模型、
# 数据(输入、标注)、
# 损失函数，
#
# # 这三部分放到GPU上。
# if torch.cuda.is_available():
#     loss_fn=loss_fn.cuda()


writer=SummaryWriter("logs")

train_set=torchvision.datasets.CIFAR10('./datasets',train=True,transform=torchvision.transforms.ToTensor(),
                                       download=True)
test_set=torchvision.datasets.CIFAR10('./datasets',train=False,transform=torchvision.transforms.ToTensor(),
                                       download=True)
traindata_size=len(train_set)
testdata_size=len(test_set)

print("训练数据集长度：{}".format(traindata_size))
print("测试数据集长度：{}".format(testdata_size))

train_dataloader=torch.utils.data.DataLoader(dataset=train_set,batch_size=64)
test_dataloader=torch.utils.data.DataLoader(dataset=test_set,batch_size=64)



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
if torch.cuda.is_available():
    lenet=lenet.cuda()
#损失函数
loss_fn=nn.CrossEntropyLoss()

if torch.cuda.is_available():
    loss_fn=loss_fn.cuda()
#优化器
# 1e-2 就是 1*(10)的-2次方 ，即0.01 的意思
learing_rate=1e-2
optimizer=torch.optim.Adam(lenet.parameters(),lr=learing_rate)

#设计训练网络的参数

#记录训练的次数
total_train_step=0
total_test_step=0

#训练的轮数
epoch=5
stat_time = time.time()
for i in range(epoch):
    print("--------第{}轮训练开始--------".format(i+1))
    #训练开始
    lenet.train()
    for data in train_dataloader:
        img,target=data
        if torch.cuda.is_available():
            img=img.cuda()
            target=target.cuda()
        out=lenet(img)
        #计算损失
        loss=loss_fn(out,target)
        #优化器调优
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        #记录训练次数
        total_train_step+=1
        if total_train_step%100==0:
            print("训练次数：{} ， LOSS：{}".format(total_train_step,loss.item()))
            writer.add_scalar("train_loss",loss.item(),total_train_step)
            end_time = time.time()
            print(end_time-stat_time)


    #测试开始
    lenet.eval()
    total_test_loss=0
    total_test_accuracy=0
    #测试步骤
    with torch.no_grad():
        for data in test_dataloader:
            img,target=data
            if torch.cuda.is_available():
                img=img.cuda()
                target=target.cuda()
            out=lenet(img)
            accuracy=(out.argmax(1)==target).sum()
            total_test_accuracy+=accuracy
            loss=loss_fn(out,target)
            total_test_loss+=loss
            total_test_step+=1
    print("整体测试集上的loss:{}".format(total_test_loss))
    print("accuracy:{}".format(total_test_accuracy/testdata_size))
    writer.add_scalar("test_loss",total_test_loss,total_test_step)
    writer.add_scalar("test_accuracy",total_test_accuracy/testdata_size,total_test_step)

    torch.save(lenet,"./models/p23_train{}.pth".format(i))
writer.close()





