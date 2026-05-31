#在a_3中被实现

import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import warnings
import os

warnings.filterwarnings('ignore')


# ==================== 数据加载器 ====================

class ThreeBallsDataset(Dataset):
    """三球运动数据集，加载生成的CSV文件"""

    def __init__(self, csv_file, scaler=None, mode='train'):
        """
        参数:
        csv_file: CSV数据文件路径
        scaler: 特征标准化器（训练集上拟合，验证/测试集上转换）
        mode: 'train', 'val', 'test'
        """
        self.data = pd.read_csv(csv_file)

        # 特征列：所有初始状态 + 时间
        self.feature_cols = [col for col in self.data.columns if not col.startswith('x') or '_t' not in col]
        # 标签列：最终位置
        self.label_cols = [f'x{i}_t' for i in range(1, 4)] + \
                          [f'y{i}_t' for i in range(1, 4)] + \
                          [f'z{i}_t' for i in range(1, 4)]

        # 提取特征和标签
        X = self.data[self.feature_cols].values.astype(np.float32)
        y = self.data[self.label_cols].values.astype(np.float32)

        # 标准化特征（对物理层训练很重要，帮助收敛）
        if mode == 'train':
            self.scaler = StandardScaler()
            X_scaled = self.scaler.fit_transform(X)
            self.scaler_used = self.scaler
        else:
            if scaler is None:
                raise ValueError("验证/测试集需要提供训练集的scaler")
            self.scaler = scaler
            X_scaled = self.scaler.transform(X)
            self.scaler_used = scaler

        self.X = torch.tensor(X_scaled, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

        print(f"{mode}集大小: {len(self.X)}")

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

    def get_scaler(self):
        return self.scaler_used


# ==================== 物理层模型 ====================

class PhysicalLayer(nn.Module):
    """
    物理层：从初始条件预测三球在时间t后的位置

    这个模型试图学习牛顿力学（刚体运动+碰撞）的隐式表示
    它的"物理事实"体现在能够准确预测未来状态的能力上
    """

    def __init__(self, input_dim=22, hidden_dims = [256, 512, 256, 128], output_dim = 9):
        """
        参数:
        input_dim: 输入特征维度
            - 3个球 × (x,y,z初始位置 + 质量 + 半径 + vx,vy,vz初始速度) = 3×10=30?
            - 等等，让我重新计算：
                每个球: 3位置 + 1质量 + 1半径 + 3速度 = 8维
                3个球: 24维
                + 1个时间t = 25维
        output_dim: 输出9维 (3个球 × 3坐标)
        x1_0,y1_0,z1_0,m1,r1,vx1_0,vy1_0,vz1_0,x2_0,y2_0,z2_0,m2,r2,vx2_0,vy2_0,vz2_0,x3_0,y3_0,z3_0,m3,r3,vx3_0,vy3_0,vz3_0,t,x1_t,y1_t,z1_t,x2_t,y2_t,z2_t,x3_t,y3_t,z3_t
        """
        super().__init__()

        # 修正输入维度：每个球8维 × 3 + 1时间 = 25  错误后修正为31
        self.input_dim = 31

        # 层次化架构：逐层抽象
        self.net = nn.Sequential(
            # 第1层：低级特征（原始物理量）
            nn.Linear(self.input_dim, hidden_dims[0]),
            nn.LayerNorm(hidden_dims[0]),  # LayerNorm帮助训练稳定
            nn.ReLU(),
            nn.Dropout(0.1),

            # 第2层：中级特征（组合物理量，如动量、能量）
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.LayerNorm(hidden_dims[1]),
            nn.ReLU(),
            nn.Dropout(0.1),

            # 第3层：高级特征（物体间交互）
            nn.Linear(hidden_dims[1], hidden_dims[2]),
            nn.LayerNorm(hidden_dims[2]),
            nn.ReLU(),

            # 第4层：抽象物理规律表示
            nn.Linear(hidden_dims[2], hidden_dims[3]),
            nn.ReLU(),

            # 输出层：预测最终位置
            nn.Linear(hidden_dims[3], output_dim)
        )

        # 记录各层输出，用于后续多尺度特征提取
        self.intermediate_outputs = []


    def forward(self, x, return_intermediate=False):
        """
        前向传播
        参数:
        x: 输入特征 (batch_size, input_dim)
        return_intermediate: 是否返回中间层输出（用于语言层训练）

        返回:
        如果return_intermediate=False: 最终位置预测
        如果return_intermediate=True: (最终位置, 中间层输出列表)
        """
        self.intermediate_outputs = []

        # 手动记录每一层的输出
        out = x
        for i, layer in enumerate(self.net):
            out = layer(out)
            # 记录特定层的输出（Linear层之后的输出，不包括Dropout）
            if isinstance(layer, nn.Linear) and i < len(self.net) - 2:
                # 保存每个Linear层后的激活（用于多尺度特征）
                self.intermediate_outputs.append(out.clone())

        if return_intermediate:
            return out, self.intermediate_outputs
        return out


class MultiScalePhysicalLayer(nn.Module):
    """
    多尺度物理层包装器：从不同深度提取特征并融合

    这个类包装PhysicalLayer，并提供多尺度特征提取接口，
    供后续语言层使用。
    """

    def __init__(self, physical_layer, extract_layers=[0, 1, 2]):
        """
        参数:
        physical_layer: 训练好的PhysicalLayer实例
        extract_layers: 要提取的层索引（0=第1个Linear后，1=第2个Linear后，2=第3个Linear后）
        """
        super().__init__()
        self.physical = physical_layer
        self.extract_layers = extract_layers

        # 冻结物理层参数
        for param in self.physical.parameters():
            param.requires_grad = False

    def forward(self, x):
        """
        前向传播，返回多尺度特征
        参数:
        x: 输入特征 (batch_size, input_dim)

        返回:
        拼接后的多尺度特征 (batch_size, total_features)
        """
        _, intermediates = self.physical(x, return_intermediate=True)

        # 提取指定层的特征
        extracted = [intermediates[i] for i in self.extract_layers if i < len(intermediates)]

        # 沿特征维度拼接
        if extracted:
            return torch.cat(extracted, dim=1)
        else:
            # 如果没有提取任何层，返回最后一层之前的状态
            return intermediates[-1] if intermediates else None


# ==================== 训练器 ====================

class PhysicalLayerTrainer:
    """物理层训练器"""

    def __init__(self, model, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model.to(device)
        self.device = device
        self.criterion = nn.MSELoss()  # 回归任务用MSE

    def train_epoch(self, train_loader, optimizer):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0

        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)

            optimizer.zero_grad()
            outputs = self.model(batch_X)
            loss = self.criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        return total_loss / len(train_loader)

    def validate(self, val_loader):
        """验证"""
        self.model.eval()
        total_loss = 0

        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                outputs = self.model(batch_X)
                loss = self.criterion(outputs, batch_y)
                total_loss += loss.item()

        return total_loss / len(val_loader)

    def train(self, train_loader, val_loader, epochs=100, lr=0.001, save_path='physical_layer.pth'):
        """完整训练流程"""
        optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-5)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)

        best_val_loss = float('inf')

        print("开始训练物理层...")
        print(f"time{time.time()}")
        print(f"设备: {self.device}")
        print(f"训练批次数: {len(train_loader)}")
        print(f"验证批次数: {len(val_loader)}")
        print("-" * 50)

        for epoch in range(epochs):
            train_loss = self.train_epoch(train_loader, optimizer)
            val_loss = self.validate(val_loader)

            scheduler.step(val_loss)

            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch + 1}/{epochs} - 训练损失: {train_loss:.6f}, 验证损失: {val_loss:.6f}")

            # 保存最佳模型
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'val_loss': val_loss
                }, save_path)

        print(f"\n训练完成！最佳验证损失: {best_val_loss:.6f}")
        return best_val_loss


# ==================== 主程序 ====================

def main():
    """主程序：生成数据 -> 训练物理层"""

    # 1. 生成数据（如果还没有生成的话）
    print("=" * 60)
    print("步骤1: 生成训练数据")
    print("=" * 60)

    # 这里使用你的ThreeBallsSimulator生成数据
    from point_phyfical import generate_training_data_batch  # 替换为你的文件名

    # 生成数据集（如果还没有生成）
    if not all(os.path.exists(f) for f in ['three_balls_train.csv', 'three_balls_val.csv', 'three_balls_test.csv']):
        print("生成新的数据集...")
        train_df, val_df, test_df = generate_training_data_batch(n_samples=10000)
    else:
        print("使用已存在的数据集...")
        train_df = pd.read_csv('three_balls_train.csv')
        val_df = pd.read_csv('three_balls_val.csv')
        test_df = pd.read_csv('three_balls_test.csv')

    # 2. 加载数据到PyTorch Dataset
    print("\n" + "=" * 60)
    print("步骤2: 加载数据")
    print("=" * 60)

    # 创建训练集（会拟合scaler）
    train_dataset = ThreeBallsDataset('three_balls_train.csv', mode='train')
    scaler = train_dataset.get_scaler()

    # 创建验证集和测试集（使用训练集的scaler）
    val_dataset = ThreeBallsDataset('three_balls_val.csv', scaler=scaler, mode='val')
    test_dataset = ThreeBallsDataset('three_balls_test.csv', scaler=scaler, mode='test')

    # 创建DataLoader
    batch_size = 64
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    print(f"Batch size: {batch_size}")

    # 3. 创建物理层模型
    print("\n" + "=" * 60)
    print("步骤3: 创建物理层模型")
    print("=" * 60)

    # 确定输入维度
    sample_X, _ = train_dataset[0]
    input_dim = sample_X.shape[0]
    output_dim = 9  # 3个球 × 3个坐标

    print(f"输入维度: {input_dim}")
    print(f"输出维度: {output_dim}")

    physical_model = PhysicalLayer(
        input_dim=input_dim,
        hidden_dims=[256, 512, 256, 128],
        output_dim=output_dim
    )

    print(physical_model)

    # 4. 训练物理层
    print("\n" + "=" * 60)
    print("步骤4: 训练物理层")
    print("=" * 60)

    trainer = PhysicalLayerTrainer(physical_model)
    best_loss = trainer.train(
        train_loader,
        val_loader,
        epochs=100,
        lr=0.001,
        save_path='physical_layer_model.pth'
    )

    # 5. 创建多尺度特征提取器（为语言层准备）
    print("\n" + "=" * 60)
    print("步骤5: 创建多尺度物理层特征提取器")
    print("=" * 60)

    # 加载最佳模型
    checkpoint = torch.load('physical_layer_model.pth')
    physical_model.load_state_dict(checkpoint['model_state_dict'])

    # 创建多尺度包装器
    multi_scale_physical = MultiScalePhysicalLayer(
        physical_model,
        extract_layers=[0, 1, 2]  # 提取前3个隐藏层输出
    )

    # 6. 测试物理层效果
    print("\n" + "=" * 60)
    print("步骤6: 测试物理层预测效果")
    print("=" * 60)

    physical_model.eval()
    test_loss = 0
    sample_predictions = []
    sample_targets = []

    with torch.no_grad():
        for i, (batch_X, batch_y) in enumerate(test_loader):
            batch_X, batch_y = batch_X.to(trainer.device), batch_y.to(trainer.device)
            outputs = physical_model(batch_X)
            loss = trainer.criterion(outputs, batch_y)
            test_loss += loss.item()

            if i < 5:  # 记录前5个batch的预测结果
                sample_predictions.append(outputs.cpu().numpy())
                sample_targets.append(batch_y.cpu().numpy())

    test_loss /= len(test_loader)
    print(f"测试集损失 (MSE): {test_loss:.6f}")

    # 显示一些预测示例
    print("\n预测示例（前3个样本）:")
    sample_pred = np.concatenate(sample_predictions, axis=0)[:3]
    sample_targ = np.concatenate(sample_targets, axis=0)[:3]

    for i in range(3):
        print(f"\n样本 {i + 1}:")
        print(f"  预测位置: {sample_pred[i]}")
        print(f"  真实位置: {sample_targ[i]}")
        print(f"  绝对误差: {np.abs(sample_pred[i] - sample_targ[i])}")

    # 7. 保存多尺度特征提取器供语言层使用
    print("\n" + "=" * 60)
    print("步骤7: 保存模型供语言层使用")
    print("=" * 60)

    torch.save({
        'physical_model_state_dict': physical_model.state_dict(),
        'scaler': scaler,
        'extract_layers': multi_scale_physical.extract_layers,
        'input_dim': input_dim,
        'output_dim': output_dim
    }, 'physical_layer_for_language.pth')

    print("物理层模型已保存到 physical_layer_for_language.pth")
    print("\n物理层训练完成！现在可以使用语言层在这个物理特征基础上进行训练。")


if __name__ == "__main__":
    main()