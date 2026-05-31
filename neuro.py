import PIL
import numpy as np
from typing import List
#架构：先是输入元
#节点是作为数的元 但是好像无法显示元的作用关系？ 即用数作为元用这个数作为的元以及其关系作为新的元    全链接需要输入与层次无穷大
class unity_node(): #实现方法可以由统一单元的实现方法， 还有直接生成神经网络层。
    def __init__(self):
        #mode_list:List[np.array]=[]
        #input_node:List[np.array]=[] #构建了一个输入神经元的列表
        input_node:np.array([])
    def get_long(self):
        pass

class layer():  #这里的层指的是 输入 和输出 和中间的权重的形成的层 但是输出也是作为输入而存在的 ，所以这里不能只是输出输入 而是所有层的关系。 所以通过定义方法的方式
    def __init__(self):#初始化过程中只要总的输入与输出 即有输入口和输出口指针。   #有最小的输入维度数 对于每一种不同的数据有不同的输入维度数 即对于不同的问题或输入其对应的m是不同的 这里有两种不同一种是作为全链接时固定数据归一化方法时相同 对于非归一化情况下 需要以一种可组织可循环的情况进行 这种情况下m需要尽可能的小
        pointer_in:unity_node# sape_in:[m,n] n 为输入维度数  即x1,x2,x3...xn .n为输入的数据量  m为行数即数据量 对于训练 一般m>1对于一次结果预测与输出 一般数量为1
        pointer_out:unity_node# sape_out:[m,q]   sape_in*sape_weight*   输出结果是这个或T
        #weight_matrix:np.array   #一个权重表其中获取不同层次权重的方法 可以定义可以 手动逻辑  sape_weight[n,q]
        list_w_matrix:np.array#权重列表的列表  sape_weight[x:有多少层,:就是':'意识是其每层的最大,:] 对于weight_matrix属于list_w_matrix 假设其形状
        #层次列表？ 但是如果是层次的列表那么 权重怎么办？  权重连接输入与输出 即
    #方法1循环使用   #即我们的神经网络就是全链接的简化情况  全链接情况下逻辑与非逻辑共存。
    def muty(self,a,b):  #计算a层与b层的矩阵乘法，    我需要的是一个自构建 神经网络 即可以自循环 有固定的小单元   但是这个过程中容易死循环    还有就是对于神经网络其预设了精度近乎无穷 具体参考人脑神经网络精度。
        pass
    def for_muty(self):   #这是为了获取到标准的全链接输入，即对于同种数据其全链接输入的方法相同？

if __name__ == '__main__':
    a=[]#输入元矩阵   这里有两种实现方法，一个是全连接一个是 卷积网络那样的 相干输入元最小组   是 输入层面的节点