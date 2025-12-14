from PIL import Image
from torchvision import transforms
import cv2
from torch.utils.tensorboard import SummaryWriter

img_path="datasets/re_hymenoptera_data/train/ants_image/6743948_2b8c096dda.jpg"

img=Image.open(img_path)

tensor_train=transforms.ToTensor()
tensor_img=tensor_train(img)        # 创建 transforms.ToTensor类 的实例化对象
#print(tensor_img)  # 调用 transforms.ToTensor类 的__call__的魔术方法

cv_img=cv2.imread(img_path)
print(type(cv_img))

writer=SummaryWriter("logs")

writer.add_image("tensor_test",tensor_img,3)
writer.close()