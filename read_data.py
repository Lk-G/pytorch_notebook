from torch.utils.data import Dataset
#import cv2
from PIL import Image
import os


class MyData(Dataset):

    def __init__(self,root_dir,label_dir):
        self.root_dir=root_dir
        self.label_dir=label_dir
        self.path=os.path.join(self.root_dir,self.label_dir)
        self.img_path=os.listdir(self.path)

    #获取图片和标签
    def __getitem__(self, idx):
        img_name=self.img_path[idx]
        img_item_path=os.path.join(self.root_dir,self.label_dir,img_name)
        img=Image.open(img_item_path)
        label=self.label_dir
        return img,label

    def __len__(self):
        return len(self.img_path)

root_dir="datasets/hymenoptera_data/train"
ant_label_dir="ants"
bees_label_dir="bees"
ants_dataset=MyData(root_dir,ant_label_dir)
bees_dataset=MyData(root_dir,bees_label_dir)

train_dataset=ants_dataset+bees_dataset

len1 = len(ants_dataset)  # 124
len2 = len(bees_dataset)  # 121
len = len(train_dataset) # 245

img,label=train_dataset[2]
print("label:",label)
img.show()


        # img_path = "F:\\AI_learing\\learn_torch\\datasets\\hymenoptera_data\\train\\ants\\0013035.jpg"
        # IMG=Image.open(img_path)
        # IMG.show()
        #
        # dir_path = "datasets/hymenoptera_data/train/ants"
        # img_path_list = os.listdir(dir_path)

