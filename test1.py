import numpy as np


class Layer:
    """全连接层，支持Adam优化器"""

    def __init__(self, input_size, output_size):
        self.weights = np.random.randn(input_size, output_size) * 0.01
        self.bias = np.zeros((1, output_size))

        # Adam优化器参数
        self.m_w = np.zeros((input_size, output_size))
        self.v_w = np.zeros((input_size, output_size))
        self.m_b = np.zeros((1, output_size))
        self.v_b = np.zeros((1, output_size))
        self.t = 0
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.epsilon = 1e-8

    def forward(self, input_data):
        self.input = input_data
        self.output = np.dot(input_data, self.weights) + self.bias
        return self.output

    def backward_adam(self, grad_output, learning_rate):
        # 计算梯度
        grad_weights = np.dot(self.input.T, grad_output)
        grad_bias = np.sum(grad_output, axis=0, keepdims=True)
        grad_input = np.dot(grad_output, self.weights.T)

        # 更新时间步
        self.t += 1

        # 更新一阶矩估计
        self.m_w = self.beta1 * self.m_w + (1 - self.beta1) * grad_weights
        self.m_b = self.beta1 * self.m_b + (1 - self.beta1) * grad_bias

        # 更新二阶矩估计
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


class ReLU:
    def forward(self, layer_output):
        self.input = layer_output
        self.out = np.maximum(0, layer_output)
        return self.out

    def backward(self, grad_output):
        grad_input = grad_output.copy()
        grad_input[self.input <= 0] = 0
        return grad_input


if __name__ == '__main__':
    # 构建网络
    layer1 = Layer(2, 4)
    relu1 = ReLU()
    layer2 = Layer(4, 4)
    relu2 = ReLU()
    layer3 = Layer(4, 1)

    # XOR数据
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([[0], [1], [1], [0]])

    # 训练循环
    learning_rate = 0.01
    for epoch in range(3000):  # 增加到3000轮
        # 前向传播
        h1 = layer1.forward(x)
        a1 = relu1.forward(h1)
        h2 = layer2.forward(a1)
        a2 = relu2.forward(h2)
        out = layer3.forward(a2)

        # 损失
        loss = np.mean((out - y) ** 2)

        # 反向传播
        grad = 2 * (out - y) / len(x)
        grad = layer3.backward_adam(grad, learning_rate)
        grad = relu2.backward(grad)
        grad = layer2.backward_adam(grad, learning_rate)
        grad = relu1.backward(grad)
        grad = layer1.backward_adam(grad, learning_rate)

        if epoch % 500 == 0:
            print(f"Epoch {epoch}, Loss: {loss:.6f}")

    # 训练完成后的预测（关键修正！）
    print("\n训练完成，预测结果：")
    for i in range(len(x)):
        # 重新前向传播单个样本
        h1 = layer1.forward(x[i:i + 1])
        a1 = relu1.forward(h1)
        h2 = layer2.forward(a1)
        a2 = relu2.forward(h2)
        pred = layer3.forward(a2)
        print(f"输入: {x[i]}, 预测: {pred[0][0]:.4f}, 期望: {y[i][0]}")