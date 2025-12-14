import cv2
from torchvision import transforms
from  PIL import Image
from torch.utils.tensorboard import SummaryWriter

class Person:
    def __call__(self,name):
        print("call"+name)
    def hellow(self,name):
        print("hellow"+name)
person=Person()
person.hellow("name")
person("gao")

writer=SummaryWriter("logs")


img_path="C:\\Users\\ASUS\\Desktop\\ESP8266.jpg"
img=Image.open(img_path)
img_cv=cv2.imread(img_path)


#ToTensor
trans_tensor=transforms.ToTensor()
img_tensor=trans_tensor(img_cv)
#print(t1)
writer.add_image("t3",img_tensor,1)

#Normalize
print(img_tensor[0][0][0])
trans_norm=transforms.Normalize([0.1,0.1,0.1],[0.02,0.02,0.02])
img_norm=trans_norm(img_tensor)
print(img_norm[0][0][0])
writer.add_image("Norm",img_norm,1)

#Resize
print(img.size)
trans_resize=transforms.Resize([512,512])
img_resize=trans_resize(img)
print(img_resize)
img_resize=trans_tensor(img_resize)
writer.add_image("Resize",img_resize,1)

#Compose-Resize2
trans_resize2=transforms.Resize(256)
trans_compose=transforms.Compose([trans_resize2,trans_tensor])
img_resize2=trans_compose(img)
writer.add_image("Resize",img_resize2,2)

#RandomCrop随机裁剪
#trans_random=transforms.RandomCrop(256)#256*256
trans_random=transforms.RandomCrop([256,312])
trans_compose_2=transforms.Compose([trans_random,trans_tensor])
for i in range(10):
    img_random = trans_compose_2(img)
    writer.add_image("RandomCrop",img_random,i)


writer.close()