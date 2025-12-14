import torch
import torchvision
from torch import nn

vgg16_False=torchvision.models.vgg16()


#保存方式一   保存结构和参数
torch.save(vgg16_False,'./models/vgg_test.pth')

model=torch.load("./models/vgg_test.pth")
# print(model)

#保存方式二  只保存参数，不保存结构(官方推荐)
#字典形式
torch.save(vgg16_False.state_dict(),'./models/vgg_test_2.pth')
model_2=torch.load('./models/vgg_test_2.pth')
# print(model_2) #若直接打开也是字典形式

#使用需要通过以下方法
model_22=torchvision.models.vgg16()
model_22.load_state_dict(model_2)
#print(model_22)


#torch.save()陷阱
#若torch.load其他文件里自己定义的模型(torch.save)，


#解决方法1：from p17_nnliner import *   ,但p17_nnliner这个文件会从头单位运行一遍

#解决方法2：
class GAO(nn.Module):
    def __init__(self):
        super().__init__()
        self.liner=nn.Linear(196608,10)

    def forward(self,input):
        output=self.liner(input)
        return output

model3=torch.load('./models/gao_2.pth')
print(model3)