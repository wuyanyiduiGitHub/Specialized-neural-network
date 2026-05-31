import numpy as np
from PyQt5.QtGui.QRawFont import weight

lr_op=0.1
r=0.95
b=0.001

class Layer:
    """一个最简单的全连接层"""

    def __init__(self, input_size, output_size):
        # 只做标准的事情：初始化权重和偏置
        self.weights = np.random.randn(input_size, output_size) * 0.01
        self.bias = np.zeros((1, output_size))
        self.weights_s = np.random.randn(input_size,output_size)
    def forward(self, input_data):
        """前向传播：输入 -> 输出"""
        # input_data shape: (batch_size, input_size)
        self.input = input_data  # 保存下来给反向传播用
        self.output = np.dot(input_data, self.weights) + self.bias
        return self.output
    def update_s(self):
        self.weights_s = self.weights_s+
    def backward(self, grad_output, learning_rate):
        """反向传播（照抄标准公式）"""
        grad_weights = np.dot(self.input.T, grad_output)
        grad_bias = np.sum(grad_output, axis=0, keepdims=True)
        grad_input = np.dot(grad_output, self.weights.T)

        # 更新参数
        self.weights -= learning_rate * grad_weights
        self.bias -= learning_rate * grad_bias

        return grad_input
    def backward_ada(self): #实现adam
        self.weights=self.weights_s-lr_op/math.sqrt(self.weights_s+)
# def Relu(arr:np.ndarray):
#     l=list(arr)
#     for i in range(len(l)):
#         if l[i] < 0:
#             l[i]=0
#     arr1=np.array(l).reshape(arr.shape)
#     return arr1

"""class Layer():
    #实现两种 一种是不赋值一种是赋值 我们这里给不赋值的情况 毕竟给赋值的情况输出好像没办法   只有一个形状其他都为空？
    def __init__(self,in_x,out_y): #in_shape自能是二维的情况 一维 是特殊情况只有一个输入时
        #生成权重矩阵

        #weight=np.array().reshape(in_x,out_y)
        weight=np.random.randn(in_x,out_y)
        b=np.zeros(out_y).T
        out_y:np.ndarray
    def get_y(self,x_arr):
        #return np.multiply(x_arr,self.weight)+self.b
        return np.dot(x_arr,self.weight)+self.b
    def backward(self,):#批量的进行随机梯度下降
"""
    # def __init__(self,in_ar,out_ar):
    #     ar_in=np.array(in_ar)
    #     ar_out=np.array()
    #实例化一个层要求  对于输入可以只有一个数据 对于
    def
def Relu(arr: np.ndarray):
    return np.maximum(0, arr)
if __name__ == '__main__':


    # 测试：构建一个3层网络
    layer1 = Layer(2, 4)  # 输入2维，隐藏层4维
    #激活函数
    layer2 = Layer(4, 4)  # 中间层
    layer3 = Layer(4, 1)  # 输出1维

    # 假数据
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])  # 4个样本
    y = np.array([[0], [1], [1], [0]])  # XOR目标





    # 训练循环（极简版）
    for epoch in range(1000):
        # 前向
        h1 = layer1.forward(x)
        h2 = layer2.forward(h1)
        out = layer3.forward(h2)

        # 损失（均方误差）
        loss = np.mean((out - y) ** 2)

        # 反向
        grad = 2 * (out - y) / len(x)
        grad = layer3.backward(grad, learning_rate=0.1)
        grad = layer2.backward(grad, learning_rate=0.1)
        grad = layer1.backward(grad, learning_rate=0.1)

        if epoch % 100 == 0:
            print(f"Epoch {epoch}, Loss: {loss:.4f}")

    print("训练完成，预测结果：")
    print(out)

