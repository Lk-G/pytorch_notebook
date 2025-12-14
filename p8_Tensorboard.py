from torch.utils.tensorboard import SummaryWriter
from PIL import Image
import numpy as np


writer=SummaryWriter("logs")

img_path="datasets/re_hymenoptera_data/train/ants_image/0013035.jpg"
img_PIL=Image.open(img_path)
img_array=np.array(img_PIL)
print(type(img_array))
print(img_array.shape)

writer.add_image("test",img_array,1,dataformats="HWC")

#
# for i in range(100):
#     writer.add_scalar("y=2*x",2*i,i)
#
writer.close()