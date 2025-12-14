import torch
import torchvision
from torchvision.models import vgg16, VGG16_Weights
from torch import  nn

# vgg16_True=torchvision.models.vgg16(weights=VGG16_Weights.DEFAULT)

# vgg16_True = torchvision.models.vgg16(weights=torchvision.models.VGG16_Weights)

vgg16_False=torchvision.models.vgg16(weights=None)


#在classifier后加
vgg16_False.add_module('add_liner',nn.Linear(1000,10))


#在classifier里加
# vgg16_False.classifier.add_module('add_liner',nn.Linear(1000,10))

#单独改某一层
vgg16_False.classifier[6]=nn.Linear(4096,10)
print(vgg16_False)
# class vgg_change(nn.Module)