#物理数据循环层
# 写一个数据集生成器
# 人为的给两种数据集生成方式 一个是给定这一刻和下一刻 一个是给定初始和结果 第二个我没有思路
# 小球相撞平面的 表述 作用点
# 动量 动能 表达式
# 位置 位移 表达式 等等
# 1、二维小球 的碰撞

#在神经网络训练上构建的网络 即不允许反向传播修改 这样有好处与坏处。 好处是分开了可复用性好 坏处是其不能作为一个整体

import numpy as np
#from get_point import generate_points_with_min_distance as gd
#作用时间为0的完全弹性碰撞
G=1
m1=1
m2=1
point1_r=0.8 #大小等于
if __name__ == '__main__':


    n=3#3个小球
    points_file='./point.npy'
    #通过光吸收与反射来表述亮度

    #point_arr=gd(3,(0,10),(0,10))

    points_loaded = np.load(points_file)
    print(points_loaded)
    #x,y=points_loaded[0:],points_loaded[1:]
    # x,y=points_loaded[:,0],points_loaded[:,1]
    # a=(x,y)
    #print(a)
#输入点质量和时间获取其结果
    #对于点x1(i,j) 受力为 sum( 向量 x2 x3 x4 ...)
    r=points_loaded-(0,0)
    f=sum(G*m1*m2/r^2)
    b=()