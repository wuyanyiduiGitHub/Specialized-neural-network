import numpy as np
import math


class Layer:
    """一个最简单的全连接层，支持Adam优化器"""
    _instance_count = 0
    def __init__(self, input_size, output_size,base_seed=42):
        Layer._instance_count += 1
        self.instance_id=Layer._instance_count
        self.seed = base_seed+self.instance_id

        # 只做标准的事情：初始化权重和偏置
        self.weights = np.random.randn(input_size, output_size) * 0.01
        self.bias = np.zeros((1, output_size))

        # Adam优化器需要的参数
        self.m_w = np.zeros((input_size, output_size))  # 一阶矩估计
        self.v_w = np.zeros((input_size, output_size))  # 二阶矩估计
        self.m_b = np.zeros((1, output_size))
        self.v_b = np.zeros((1, output_size))
        self.t = 0  # 时间步数

        # 超参数（可以在训练时设置）
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.epsilon = 1e-8

    def forward(self, input_data): #  这个是什么 前向传播好像都一样
        """前向传播：输入 -> 输出"""
        # input_data shape: (batch_size, input_size)
        self.input = input_data  # 保存下来给反向传播用
        self.o_w = self.input  #输出关于w的偏导
        self.o_b = 1   #输出关闭b的偏导
        self.output = np.dot(input_data, self.weights) + self.bias
        return self.output
        """    def fordward_ReLU(self,input_data):
        self.input = input_data
        self.output = np.maximum(np.dot(input_data,self.weights)+ self.bias,0)
        self.o_w = 1
        self.b_w = 1
        return self.output   我发现好像不能在这里写激活函数因为激活层和layer层不一样 除非是将其作为 layer层的修改 但是这样的话不利于 结构 """
        "     def forward_back(self,input_data):"
    def backward_sgd(self, grad_output, learning_rate):
        """SGD反向传播"""
        grad_weights = np.dot(self.input.T, grad_output)
        #grad_bias = np.sum(grad_output, axis=0, keepdims=True)
        grad_bias = np.mean(grad_output, axis=0, keepdims=True)
        grad_input = np.dot(grad_output, self.weights.T)

        # 更新参数
        self.weights -= learning_rate * grad_weights
        self.bias -= learning_rate * grad_bias


        return grad_input

    def backward_adam(self, grad_output, learning_rate):
        """使用Adam优化器的反向传播"""
        # 计算梯度
        grad_weights = np.dot(self.input.T, grad_output)
        #grad_bias = np.sum(grad_output, axis=0, keepdims=True)
        grad_bias = np.mean(grad_output, axis=0, keepdims=True)
        grad_input = np.dot(grad_output, self.weights.T)

        # 更新时间步
        self.t += 1

        # 更新一阶矩估计（动量）
        self.m_w = self.beta1 * self.m_w + (1 - self.beta1) * grad_weights
        self.m_b = self.beta1 * self.m_b + (1 - self.beta1) * grad_bias

        # 更新二阶矩估计（RMSProp）
        self.v_w = self.beta2 * self.v_w + (1 - self.beta2) * (grad_weights ** 2)
        self.v_b = self.beta2 * self.v_b + (1 - self.beta2) * (grad_bias ** 2)

        # 偏差修正
        m_w_hat = self.m_w / (1 - self.beta1 ** self.t)
        m_b_hat = self.m_b / (1 - self.beta1 ** self.t)
        v_w_hat = self.v_w / (1 - self.beta2 ** self.t)
        v_b_hat = self.v_b / (1 - self.beta2 ** self.t)

        # 更新参数
        self.weights -= learning_rate * m_w_hat / (np.sqrt(v_w_hat) + self.epsilon)
        self.bias -= learning_rate * m_b_hat / (np.sqrt(v_b_hat) + self.epsilon)

        return grad_input

    def reset_adam(self):
        """重置Adam优化器的状态"""
        self.m_w = np.zeros_like(self.weights)
        self.v_w = np.zeros_like(self.weights)
        self.m_b = np.zeros_like(self.bias)
        self.v_b = np.zeros_like(self.bias)
        self.t = 0
    def out(self):
        return self.weights
"""    def Relu(self):
        #self.output
        return np.maximum(0,self.output)"""
class ReLU():#输入layer'y
    def forward(self,layer_output):
        self.input=layer_output
        self.out=np.maximum(0,layer_output)
        return self.out
    #def forwdard(self):  这里有几个做法一个是将 relu 也写一个反向传播前向传播 但是感觉前向爨僰反向传播这个概念和ReLU不符合  不如直接在init中计算结果 然后写一个此函数的偏导
    # def get_o(self):
    #     return self.out
    # def get_b(self):
    #     return
    def backward(self,grad_output):
        grad_input = grad_output.copy()
        grad_input[self.input <=0] = 0#此ReLU在w>0时梯度为1,w<0时为1所以上一个神经网络的梯度结果可以直接这样传递
        return grad_input

if __name__ == '__main__':
    # 构建一个3层网络
    for random_seed in range(1000):
        np.random.seed(random_seed)
        layer1 = Layer(2, 4)  # 输入2维，隐藏层4维
        #Relu1 =
        relu1=ReLU()
        layer2 = Layer(4, 4)  # 中间层
        relu2=ReLU()
        layer3 = Layer(4, 1)  # 输出1维

        # 假数据（XOR问题）
        x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        y = np.array([[0], [1], [1], [0]])

        # 训练循环（使用Adam优化器）
        learning_rate = 0.01  # Adam通常用较小的学习率
        for epoch in range(200):
            # 前向
            h1 = layer1.forward(x)
            a1 = relu1.forward(h1)
            h2 = layer2.forward(a1)
            a2 = relu2.forward(h2)
            out = layer3.forward(a2)

            # 损失（均方误差）
            loss = np.mean((out - y) ** 2)

            # 反向 - 使用Adam
            grad = 2 * (out - y) / len(x)
            grad = layer3.backward_adam(grad, learning_rate)
            # grad = grad*a2.get_b  的但是这里给省略了因为都是1
            grad = relu2.backward(grad)
            grad = layer2.backward_adam(grad, learning_rate)
            grad = relu1.backward(grad)
            grad = layer1.backward_adam(grad, learning_rate)
            pass
            if epoch % 100 == 0 :
                if loss<0.1:
                    print(f"Epoch {epoch}, Loss: {loss:.6f}")
                    print(f"\n训练{epoch}，预测结果：")
                    # for i in range(len(x)):
                    #     # 重新前向传播单个样本
                    #     h1 = layer1.forward(x[i:i + 1])
                    #     a1 = relu1.forward(h1)
                    #     h2 = layer2.forward(a1)
                    #     a2 = relu2.forward(h2)
                    #     pred = layer3.forward(a2)
                    #     print(f"输入: {x[i]}, 预测: {pred[0][0]:.4f}, 期望: {y[i][0]},成功的seed:{random_seed}")
                    h1 = layer1.forward(x)
                    a1 = relu1.forward(h1)
                    h2 = layer2.forward(a1)
                    a2 = relu2.forward(h2)
                    out = layer3.forward(a2)
                    print(f'out={out},可行的seed={random_seed}')
                    print(f'{layer1.out()},{layer2.out()},{layer3.out()}')

                else:
                    pass
                    #print(random_seed)

        # print("\n训练完成，预测结果：")
        # for i in range(len(x)):
        #     print(f"输入: {x[i]}, 预测: {out[i][0]:.4f}, 期望: {y[i][0]}")