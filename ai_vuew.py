import numpy as np
import math
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import matplotlib.patches as patches


class Layer:
    """一个最简单的全连接层，支持Adam优化器"""

    def __init__(self, input_size, output_size):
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

    def forward(self, input_data):
        """前向传播：输入 -> 输出"""
        self.input = input_data
        self.o_w = self.input
        self.o_b = 1
        self.output = np.dot(input_data, self.weights) + self.bias
        return self.output

    def backward_sgd(self, grad_output, learning_rate):
        """SGD反向传播"""
        grad_weights = np.dot(self.input.T, grad_output)
        grad_bias = np.mean(grad_output, axis=0, keepdims=True)
        grad_input = np.dot(grad_output, self.weights.T)

        self.weights -= learning_rate * grad_weights
        self.bias -= learning_rate * grad_bias

        return grad_input

    def backward_adam(self, grad_output, learning_rate):
        """使用Adam优化器的反向传播"""
        grad_weights = np.dot(self.input.T, grad_output)
        grad_bias = np.mean(grad_output, axis=0, keepdims=True)
        grad_input = np.dot(grad_output, self.weights.T)

        self.t += 1

        self.m_w = self.beta1 * self.m_w + (1 - self.beta1) * grad_weights
        self.m_b = self.beta1 * self.m_b + (1 - self.beta1) * grad_bias

        self.v_w = self.beta2 * self.v_w + (1 - self.beta2) * (grad_weights ** 2)
        self.v_b = self.beta2 * self.v_b + (1 - self.beta2) * (grad_bias ** 2)

        m_w_hat = self.m_w / (1 - self.beta1 ** self.t)
        m_b_hat = self.m_b / (1 - self.beta1 ** self.t)
        v_w_hat = self.v_w / (1 - self.beta2 ** self.t)
        v_b_hat = self.v_b / (1 - self.beta2 ** self.t)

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


class ReLU():
    def forward(self, layer_output):
        self.input = layer_output
        self.out = np.maximum(0, layer_output)
        return self.out

    def backward(self, grad_output):
        grad_input = grad_output.copy()
        grad_input[self.input <= 0] = 0
        return grad_input


class Visualizer:
    """可视化训练过程"""

    def __init__(self):
        self.losses = []
        self.predictions = []
        self.epochs = []

        # 创建图形
        self.fig = plt.figure(figsize=(15, 5))

        # 损失曲线子图
        self.ax1 = self.fig.add_subplot(131)
        self.ax1.set_xlabel('Epoch')
        self.ax1.set_ylabel('Loss')
        self.ax1.set_title('Training Loss')
        self.ax1.grid(True, alpha=0.3)

        # 预测结果子图
        self.ax2 = self.fig.add_subplot(132)
        self.ax2.set_xlabel('Sample')
        self.ax2.set_ylabel('Value')
        self.ax2.set_title('Predictions vs Targets')
        self.ax2.grid(True, alpha=0.3)

        # 决策边界子图
        self.ax3 = self.fig.add_subplot(133)
        self.ax3.set_xlabel('x1')
        self.ax3.set_ylabel('x2')
        self.ax3.set_title('Decision Boundary')

        plt.tight_layout()

    def update(self, epoch, loss, predictions, targets, x_data):
        """更新可视化"""
        self.losses.append(loss)
        self.epochs.append(epoch)

        # 更新损失曲线
        self.ax1.clear()
        self.ax1.plot(self.epochs, self.losses, 'b-', linewidth=2)
        self.ax1.set_xlabel('Epoch')
        self.ax1.set_ylabel('Loss')
        self.ax1.set_title('Training Loss')
        self.ax1.grid(True, alpha=0.3)
        self.ax1.set_yscale('log')  # 使用对数坐标更清晰

        # 更新预测结果
        self.ax2.clear()
        x_pos = np.arange(len(targets))
        width = 0.35
        self.ax2.bar(x_pos - width / 2, targets.flatten(), width, label='Target', alpha=0.7, color='green')
        self.ax2.bar(x_pos + width / 2, predictions.flatten(), width, label='Prediction', alpha=0.7, color='red')
        self.ax2.set_xlabel('Sample')
        self.ax2.set_ylabel('Value')
        self.ax2.set_title(f'Predictions vs Targets (Epoch {epoch})')
        self.ax2.legend()
        self.ax2.set_xticks(x_pos)
        self.ax2.set_xticklabels([f'[{x[0]},{x[1]}]' for x in x_data])
        self.ax2.grid(True, alpha=0.3)

        # 更新决策边界
        self.ax3.clear()
        # 创建网格
        xx, yy = np.meshgrid(np.linspace(-0.5, 1.5, 100), np.linspace(-0.5, 1.5, 100))
        grid_points = np.c_[xx.ravel(), yy.ravel()]

        # 计算网格点的预测（使用传入的网络，这里需要在外部传递）
        # 决策边界将在外部绘制

        self.ax3.scatter(x_data[:, 0], x_data[:, 1],
                         c=targets.flatten(), cmap='RdBu', s=100,
                         edgecolors='black', linewidth=2, vmin=0, vmax=1)
        self.ax3.set_xlim(-0.5, 1.5)
        self.ax3.set_ylim(-0.5, 1.5)
        self.ax3.set_xlabel('x1')
        self.ax3.set_ylabel('x2')
        self.ax3.set_title(f'Data Points (Epoch {epoch})')
        self.ax3.grid(True, alpha=0.3)

        plt.pause(0.01)

    def draw_decision_boundary(self, model, x_data, targets):
        """绘制决策边界"""
        # 创建网格
        xx, yy = np.meshgrid(np.linspace(-0.5, 1.5, 100), np.linspace(-0.5, 1.5, 100))
        grid_points = np.c_[xx.ravel(), yy.ravel()]

        # 预测网格点
        predictions = model.predict(grid_points)
        Z = predictions.reshape(xx.shape)

        # 绘制决策边界
        self.ax3.clear()
        contour = self.ax3.contourf(xx, yy, Z, levels=20, cmap='RdBu', alpha=0.6)
        self.ax3.scatter(x_data[:, 0], x_data[:, 1],
                         c=targets.flatten(), cmap='RdBu', s=100,
                         edgecolors='black', linewidth=2, vmin=0, vmax=1)
        self.ax3.set_xlim(-0.5, 1.5)
        self.ax3.set_ylim(-0.5, 1.5)
        self.ax3.set_xlabel('x1')
        self.ax3.set_ylabel('x2')
        self.ax3.set_title('Decision Boundary')
        self.ax3.grid(True, alpha=0.3)

        # 添加颜色条
        if not hasattr(self, 'colorbar'):
            self.colorbar = plt.colorbar(contour, ax=self.ax3)
        else:
            self.colorbar.update_normal(contour)


class NeuralNetwork:
    """封装神经网络，便于可视化"""

    def __init__(self):
        self.layer1 = Layer(2, 32)
        self.relu1 = ReLU()
        self.layer2 = Layer(32, 4)
        self.relu2 = ReLU()
        self.layer3 = Layer(4, 1)

    def forward(self, x):
        """完整的前向传播"""
        h1 = self.layer1.forward(x)
        a1 = self.relu1.forward(h1)
        h2 = self.layer2.forward(a1)
        a2 = self.relu2.forward(h2)
        out = self.layer3.forward(a2)
        return out

    def backward(self, grad, learning_rate):
        """完整的反向传播"""
        grad = self.layer3.backward_adam(grad, learning_rate)
        grad = self.relu2.backward(grad)
        grad = self.layer2.backward_adam(grad, learning_rate)
        grad = self.relu1.backward(grad)
        grad = self.layer1.backward_adam(grad, learning_rate)
        return grad

    def predict(self, x):
        """预测"""
        return self.forward(x)

    def reset_adam(self):
        """重置Adam优化器"""
        self.layer1.reset_adam()
        self.layer2.reset_adam()
        self.layer3.reset_adam()


def train_with_visualization():
    """带可视化的训练"""
    # 创建网络和可视化器
    model = NeuralNetwork()
    viz = Visualizer()

    # 数据（XOR问题）
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([[0], [1], [1], [0]])

    # 训练参数
    learning_rate = 0.01
    epochs = 500
    print_interval = 50

    # 开启交互模式
    plt.ion()

    # 创建额外的图形用于决策边界动画
    fig_boundary = plt.figure(figsize=(6, 5))
    ax_boundary = fig_boundary.add_subplot(111)
    ax_boundary.set_xlabel('x1')
    ax_boundary.set_ylabel('x2')
    ax_boundary.set_title('Decision Boundary Evolution')

    # 记录每帧的决策边界
    boundaries = []

    for epoch in range(epochs):
        # 前向传播
        out = model.forward(x)

        # 计算损失
        loss = np.mean((out - y) ** 2)

        # 反向传播
        grad = 2 * (out - y) / len(x)
        model.backward(grad, learning_rate)

        # 定期更新可视化
        if epoch % print_interval == 0:
            print(f"Epoch {epoch}, Loss: {loss:.6f}")

            # 更新可视化
            viz.update(epoch, loss, out, y, x)

            # 绘制决策边界
            viz.draw_decision_boundary(model, x, y)

        # 记录损失用于最终绘图
        if epoch == epochs - 1 or epoch % 50 == 0:
            boundaries.append((epoch, out.copy()))

    # 最终的详细可视化
    print("\n训练完成！最终结果：")
    print("-" * 50)
    for i in range(len(x)):
        pred = model.predict(x[i:i + 1])[0][0]
        print(f"输入: {x[i]}, 预测: {pred:.4f}, 期望: {y[i][0]}, 误差: {abs(pred - y[i][0]):.4f}")

    # 绘制最终的结果
    plt.figure(figsize=(12, 5))

    # 损失曲线
    plt.subplot(1, 2, 1)
    plt.plot(viz.epochs, viz.losses, 'b-', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss Curve')
    plt.yscale('log')
    plt.grid(True, alpha=0.3)

    # 最终预测结果
    plt.subplot(1, 2, 2)
    final_out = model.forward(x)
    x_pos = np.arange(len(y))
    width = 0.35
    plt.bar(x_pos - width / 2, y.flatten(), width, label='Target', alpha=0.7, color='green')
    plt.bar(x_pos + width / 2, final_out.flatten(), width, label='Prediction', alpha=0.7, color='red')
    plt.xlabel('Sample')
    plt.ylabel('Value')
    plt.title('Final Predictions vs Targets')
    plt.legend()
    plt.xticks(x_pos, [f'[{x[i][0]},{x[i][1]}]' for i in range(len(x))])
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show(block=True)

    return model, viz


def create_animation():
    """创建训练过程的动画"""
    from matplotlib.animation import FuncAnimation, PillowWriter

    model = NeuralNetwork()

    # 数据
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([[0], [1], [1], [0]])

    learning_rate = 0.01
    epochs = 500

    # 存储每帧的数据
    frames_data = []
    losses = []

    for epoch in range(epochs):
        out = model.forward(x)
        loss = np.mean((out - y) ** 2)
        grad = 2 * (out - y) / len(x)
        model.backward(grad, learning_rate)

        if epoch % 5 == 0:  # 每5轮保存一帧
            frames_data.append({
                'epoch': epoch,
                'loss': loss,
                'predictions': out.copy(),
                'model_state': {
                    'w1': model.layer1.weights.copy(),
                    'w2': model.layer2.weights.copy(),
                    'w3': model.layer3.weights.copy()
                }
            })
            losses.append(loss)

    # 创建动画
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    def animate(frame_idx):
        frame = frames_data[frame_idx]
        epoch = frame['epoch']
        loss = frame['loss']
        predictions = frame['predictions']

        # 清空所有子图
        for ax in axes:
            ax.clear()

        # 1. 损失曲线
        axes[0].plot(range(0, epoch + 5, 5), losses[:frame_idx + 1], 'b-', linewidth=2)
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title(f'Training Loss (Epoch {epoch})')
        axes[0].grid(True, alpha=0.3)
        axes[0].set_yscale('log')

        # 2. 预测结果
        x_pos = np.arange(len(y))
        width = 0.35
        axes[1].bar(x_pos - width / 2, y.flatten(), width, label='Target', alpha=0.7, color='green')
        axes[1].bar(x_pos + width / 2, predictions.flatten(), width, label='Prediction', alpha=0.7, color='red')
        axes[1].set_xlabel('Sample')
        axes[1].set_ylabel('Value')
        axes[1].set_title(f'Predictions (Loss: {loss:.6f})')
        axes[1].legend()
        axes[1].set_xticks(x_pos)
        axes[1].set_xticklabels([f'[{x[i][0]},{x[i][1]}]' for i in range(len(x))])
        axes[1].grid(True, alpha=0.3)

        # 3. 决策边界（需要使用保存的模型状态临时恢复）
        # 为了简化，这里只显示数据点
        axes[2].scatter(x[:, 0], x[:, 1], c=y.flatten(), cmap='RdBu', s=100, edgecolors='black', linewidth=2)
        axes[2].set_xlim(-0.5, 1.5)
        axes[2].set_ylim(-0.5, 1.5)
        axes[2].set_xlabel('x1')
        axes[2].set_ylabel('x2')
        axes[2].set_title(f'Data Points (Epoch {epoch})')
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()

    anim = FuncAnimation(fig, animate, frames=len(frames_data), interval=50, repeat=False)
    plt.show()
    return anim


if __name__ == '__main__':
    # 运行带可视化的训练
    model, viz = train_with_visualization()

    # 可选：创建动画（会消耗更多资源）
    # anim = create_animation()
    # anim.save('training_animation.gif', writer=PillowWriter(fps=20))