#项目  视觉 转换为物理数据

#将时间作为循环层的指标  有一个问题,就是对于假设其可以训练出基础层用作循环   这个方面我们采用训练直接的物理数据 然后将图片或视频 与这个物理数据集进行链接
#实现的基础的 东西 是物理规律的复现。

import numpy as np
from PIL import Image
class pic():
    def __init__(self,path):
        self.img=Image.open(path)
    def get_grayscale(self,pic):
        return self.img.convert('L')
class layer():
    def __init__(self):
        self.horizontal=np.array([[1,0,1],[0,0,0],[-1,0,-1]])#水平元
        self.vertical=self.horizontal.T
    def

