import time

import numpy as np
from sympy.physics.quantum.identitysearch import lr_op

if __name__ == '__main__':

    """    a=np.array([[1,2,3,4,5],[6,7,8,9,10],[11,12,13,14,15]])

    b=np.array([[1,1,1,1,1],[2,2,2,2,2]]).T
    c=np.array([100,200])
    d=np.dot(a,b)+c
    print(d)"""
    #lr_op

    #print(type(lr_op))
    # a=np.array().reshape(3,4)
    # print(a)  不可以   np.array([ a for _ in range()]).reshape
    # 建议生成用np.random.random(a,b)

    a=np.load('./point.npy')
    r=a-(a[0,:])
    r1=np.multiply(r,r)
    print(r1)
    print(f'time={time.time()}')


