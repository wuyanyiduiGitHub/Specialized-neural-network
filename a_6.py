import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from sklearn.preprocessing import StandardScaler
import warnings
import os
import math
import pickle
import matplotlib.pyplot as plt
from datetime import datetime
warnings.filterwarnings('ignore')

from point_phyfical import ThreeBallsSimulator, TrainingDataGenerator


# ==================== 1. 物理层神经网络（时间演化单元） ====================

class PhysicsUnit(nn.Module):
    """
    物理层神经网络 L_a

    输入: 当前状态 S(t) = (位置, 速度, 质量, 半径) 共 3球 × (3位置+3速度+1质量+1半径) = 24维
    输出: 下一状态 S(t+Δt) 同样 24维

    性质: L_a 可以嵌套，多次调用 = 一次多步演化
    """

    def __init__(self, state_dim=24, hidden_dims=[256, 512, 256, 128]):
        super().__init__()

        self.state_dim = state_dim

        # 时间演化网络
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dims[0]),
            nn.LayerNorm(hidden_dims[0]),
            nn.ReLU(),
            nn.Dropout(0.1),

            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.LayerNorm(hidden_dims[1]),
            nn.ReLU(),
            nn.Dropout(0.1),

            nn.Linear(hidden_dims[1], hidden_dims[2]),
            nn.LayerNorm(hidden_dims[2]),
            nn.ReLU(),

            nn.Linear(hidden_dims[2], hidden_dims[3]),
            nn.ReLU(),

            nn.Linear(hidden_dims[3], state_dim)
        )

        # 记录各层输出（供语言层使用）
        self.layer_outputs = []
        self.hidden_dims = hidden_dims

    def forward(self, x, return_layer_outputs=False):
        """
        x: (batch, state_dim) 当前状态
        return_layer_outputs: 是否返回各隐藏层的输出

        返回:
        - 下一状态 (batch, state_dim)
        - 如果 return_layer_outputs=True，额外返回各层输出列表
        """
        layer_outputs = []
        out = x

        for i, layer in enumerate(self.net):
            out = layer(out)
            # 记录线性层后的输出（不包括最后的输出层）
            if isinstance(layer, nn.Linear) and i < len(self.net) - 1:
                layer_outputs.append(out.clone())

        if return_layer_outputs:
            return out, layer_outputs
        return out

    def step_n(self, x, n_steps, return_trajectory=False):
        """
        执行 n 步演化
        L_a(t0, n*tick) = L_a(...(L_a(t0, 1tick))...)

        参数:
        x: 初始状态
        n_steps: 步数
        return_trajectory: 是否返回中间状态

        返回:
        - 最终状态
        - 如果 return_trajectory=True，返回轨迹 [S0, S1, ..., Sn]
        """
        trajectory = [x]
        current = x

        for _ in range(n_steps):
            current = self(current)
            if return_trajectory:
                trajectory.append(current)

        if return_trajectory:
            return torch.stack(trajectory, dim=1)  # (batch, n_steps+1, state_dim)
        return current


# ==================== 2. 语言层神经网络 ====================

class LanguageLayer(nn.Module):
    """
    语言层神经网络

    输入: 物理层各隐藏层的输出集合（多次时间变换后的小球信息）
    输出: 预测的目标状态（位置、速度、加速度）

    训练时使用对应层的实际时间作为参考
    """

    def __init__(self, physics_unit, hidden_dims=[256, 512, 256, 128], time_encoding_dim=64):
        super().__init__()

        self.physics = physics_unit

        # 冻结物理层
        for param in self.physics.parameters():
            param.requires_grad = False

        # 各层维度
        self.layer_dims = hidden_dims
        total_feature_dim = sum(hidden_dims)

        # 时间编码器（用于区分不同时间步的信息）
        self.time_encoder = self._make_time_encoder(time_encoding_dim)

        # 特征融合 + 状态回归
        combined_dim = total_feature_dim + time_encoding_dim

        self.state_predictor = nn.Sequential(
            nn.Linear(combined_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 27)  # 9位置 + 9速度 + 9加速度
        )

    def _make_time_encoder(self, d_model):
        """时间位置编码"""
        return nn.Sequential(
            nn.Linear(1, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model)
        )

    def forward(self, x, t_normalized, return_layer_outputs=False):
        """
        参数:
        x: 初始状态 (batch, 24)
        t_normalized: 归一化的时间 (batch, 1)，范围 [0, 1]
        return_layer_outputs: 是否返回物理层各层输出

        返回:
        state: (batch, 27) 预测的位置+速度+加速度
        """
        # 通过物理层，获取各隐藏层输出
        _, layer_outputs = self.physics(x, return_layer_outputs=True)

        # 拼接所有层输出
        concat_features = torch.cat(layer_outputs, dim=1)

        # 时间编码
        time_encoding = self.time_encoder(t_normalized)

        # 融合
        combined = torch.cat([concat_features, time_encoding], dim=1)

        # 预测状态
        state = self.state_predictor(combined)

        if return_layer_outputs:
            return state, layer_outputs
        return state


# ==================== 3. 数据生成器（生成时间序列轨迹） ====================

class TrajectoryDataGenerator:
    """生成时间序列轨迹数据"""

    def __init__(self, n_samples=5000, dt=0.01, t_max=2.0, steps_per_sample=5, random_seed=42):
        np.random.seed(random_seed)

        self.dt = dt
        self.t_max = t_max
        self.steps_per_sample = steps_per_sample
        self.simulator = ThreeBallsSimulator(dt=dt, t_max=t_max)
        self.generator = TrainingDataGenerator(dt=dt, t_max=t_max)

        print(f"生成轨迹数据 ({n_samples} 个样本，每个 {steps_per_sample} 步)...")

        self.trajectories = []  # 每个样本: (n_steps+1, 24) 的状态序列
        self.initial_states_list = []  # 存储初始状态
        self.times_list = []  # 存储时间点
        self.target_states_list = []  # 存储目标状态（27维）

        for i in range(n_samples):
            # 生成随机初始条件
            pos0, vel0, masses, radii = self.generator.generate_random_initial_conditions()

            # 编码初始状态
            init_state = self._encode_state(pos0, vel0, masses, radii)

            # 随机选择一个时间步
            step_idx = np.random.randint(1, steps_per_sample + 1)
            t = step_idx * dt

            # 模拟 step_idx 步后的状态
            trajectory = self._simulate_trajectory(init_state, pos0, vel0, masses, radii, steps_per_sample)

            # 存储
            self.trajectories.append(trajectory)
            self.initial_states_list.append(init_state)
            self.times_list.append([t])

            # 转换为27维目标状态（位置+速度+加速度）
            target_27d = self._to_27d_state(trajectory[step_idx])
            self.target_states_list.append(target_27d)

            if (i + 1) % 1000 == 0:
                print(f"  已生成 {i + 1}/{n_samples}")

        self.trajectories = np.array(self.trajectories)
        self.initial_states_list = np.array(self.initial_states_list)
        self.times_list = np.array(self.times_list)
        self.target_states_list = np.array(self.target_states_list)

        print(f"轨迹形状: {self.trajectories.shape}")
        print(f"初始状态形状: {self.initial_states_list.shape}")
        print(f"时间形状: {self.times_list.shape}")
        print(f"目标状态形状: {self.target_states_list.shape}")

        # 标准化
        self.scaler = StandardScaler()
        n_samples, n_steps, state_dim = self.trajectories.shape
        flat_traj = self.trajectories.reshape(-1, state_dim)
        self.scaler.fit(flat_traj)

        # 存储标准化后的数据
        self.trajectories_scaled = self.scaler.transform(flat_traj).reshape(n_samples, n_steps, state_dim)
        self.initial_states_scaled = self.scaler.transform(self.initial_states_list)

        # 目标状态单独标准化
        self.state_scaler = StandardScaler()
        self.target_states_scaled = self.state_scaler.fit_transform(self.target_states_list)

        # 时间不标准化，但保存原始值
        self.times = self.times_list

    def _encode_state(self, positions, velocities, masses, radii):
        """编码完整状态为24维向量"""
        state = []
        for i in range(3):
            state.extend(positions[i])  # 3位置
            state.append(masses[i])  # 1质量
            state.append(radii[i])  # 1半径
            state.extend(velocities[i])  # 3速度
        return np.array(state)

    def _to_27d_state(self, state_24d):
        """将24维状态转换为27维（位置+速度+加速度）"""
        positions = []
        velocities = []

        idx = 0
        for _ in range(3):
            positions.extend(state_24d[idx:idx + 3])  # 3位置
            idx += 3
            idx += 1  # 跳过质量
            idx += 1  # 跳过半径
            velocities.extend(state_24d[idx:idx + 3])  # 3速度
            idx += 3

        # 加速度用0作为占位
        accelerations = [0.0] * 9

        return np.array(positions + velocities + accelerations)

    def _simulate_trajectory(self, init_state, pos0, vel0, masses, radii, n_steps):
        """模拟离散时间轨迹"""
        states = [init_state]
        positions = list(pos0)
        velocities = list(vel0)

        for step in range(n_steps):
            new_positions = []
            new_velocities = []

            for i in range(3):
                new_pos = positions[i] + velocities[i] * self.dt
                new_vel = velocities[i]
                new_positions.append(new_pos)
                new_velocities.append(new_vel)

            new_state = self._encode_state(new_positions, new_velocities, masses, radii)
            states.append(new_state)

            positions = new_positions
            velocities = new_velocities

        return np.array(states)

    def get_scaler(self):
        return self.scaler

    def get_state_scaler(self):
        return self.state_scaler

    def get_sample(self, idx):
        """获取原始（未标准化）样本"""
        return {
            'init': self.initial_states_list[idx],
            'time': self.times_list[idx][0],
            'target': self.target_states_list[idx]
        }

    def get_scaled_sample(self, idx):
        """获取标准化后的样本"""
        return self.trajectories_scaled[idx]


# ==================== 4. 训练数据集 ====================
class PhysicsDataset(Dataset):
    """物理层训练数据集：输入当前状态，输出下一状态"""

    def __init__(self, trajectory_generator, mode='train', train_ratio=0.8):
        self.generator = trajectory_generator
        n = len(trajectory_generator.trajectories_scaled)
        n_train = int(n * train_ratio)

        if mode == 'train':
            self.indices = range(n_train)
        else:
            self.indices = range(n_train, n)

        self.n_steps = trajectory_generator.trajectories_scaled.shape[1] - 1
        print(f"{mode}集大小: {len(self.indices)}")

    def __len__(self):
        return len(self.indices) * self.n_steps

    def __getitem__(self, idx):
        traj_idx = idx // self.n_steps
        step_idx = idx % self.n_steps

        real_idx = self.indices[traj_idx]
        traj = self.generator.trajectories_scaled[real_idx]

        x = traj[step_idx]  # 当前状态
        y = traj[step_idx + 1]  # 下一状态

        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)


class LanguageDataset(Dataset):
    """语言层训练数据集：输入初始状态 + 目标时间，输出目标状态"""

    def __init__(self, trajectory_generator, mode='train', train_ratio=0.8):
        self.generator = trajectory_generator
        n = len(trajectory_generator.initial_states_scaled)
        n_train = int(n * train_ratio)

        if mode == 'train':
            self.indices = range(n_train)
        else:
            self.indices = range(n_train, n)

        print(f"{mode}集大小: {len(self.indices)}")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = self.indices[idx]

        x = self.generator.initial_states_scaled[real_idx]
        t = self.generator.times[real_idx]
        y = self.generator.target_states_scaled[real_idx]

        return (
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(t, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32)
        )
# class PhysicsDataset(Dataset):
#     """物理层训练数据集：输入当前状态，输出下一状态"""
#
#     def __init__(self, trajectory_generator, mode='train', train_ratio=0.8):
#         self.generator = trajectory_generator
#         n = len(trajectory_generator.trajectories_scaled)
#         n_train = int(n * train_ratio)
#
#         if mode == 'train':
#             self.indices = range(n_train)
#         else:
#             self.indices = range(n_train, n)
#
#         print(f"{mode}集大小: {len(self.indices)}")
#
#     def __len__(self):
#         # 每个轨迹有 n_steps 个 (S_t, S_{t+1}) 对
#         n_steps = self.generator.trajectories_scaled.shape[1] - 1
#         return len(self.indices) * n_steps
#
#     def __getitem__(self, idx):
#         n_steps = self.generator.trajectories_scaled.shape[1] - 1
#         traj_idx = idx // n_steps
#         step_idx = idx % n_steps
#
#         real_idx = self.indices[traj_idx]
#         traj = self.generator.trajectories_scaled[real_idx]
#
#         x = traj[step_idx]  # 当前状态
#         y = traj[step_idx + 1]  # 下一状态
#
#         return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
#
#
# class LanguageDataset(Dataset):
#     """语言层训练数据集：输入初始状态 + 目标时间，输出目标状态"""
#
#     def __init__(self, trajectory_generator, mode='train', train_ratio=0.8):
#         self.generator = trajectory_generator
#         n = len(trajectory_generator.trajectories_scaled)
#         n_train = int(n * train_ratio)
#
#         if mode == 'train':
#             self.indices = range(n_train)
#         else:
#             self.indices = range(n_train, n)
#
#         self.n_steps = trajectory_generator.trajectories_scaled.shape[1] - 1
#         print(f"{mode}集大小: {len(self.indices)}")
#
#     def __len__(self):
#         # 每个轨迹有 n_steps 个时间点（除了初始状态）
#         return len(self.indices) * self.n_steps
#
#     def __getitem__(self, idx):
#         traj_idx = idx // self.n_steps
#         step_idx = idx % self.n_steps + 1  # +1 因为时间从1开始
#
#         real_idx = self.indices[traj_idx]
#         traj = self.generator.trajectories_scaled[real_idx]
#
#         x = traj[0]  # 初始状态
#         t = step_idx / self.n_steps  # 归一化时间，范围 (0, 1]
#         y = traj[step_idx]  # 目标状态（完整24维）
#
#         # 目标状态需要转换为27维（位置+速度+加速度）
#         y_full = self._to_full_state(y)
#
#         return (
#             torch.tensor(x, dtype=torch.float32),
#             torch.tensor([t], dtype=torch.float32),
#             torch.tensor(y_full, dtype=torch.float32)
#         )
#
#     def _to_full_state(self, state_24d):
#         """将24维状态转换为27维（位置+速度+加速度）"""
#         # 24维: [p1, m1, r1, v1, p2, m2, r2, v2, p3, m3, r3, v3]
#         # 转换为: [p1, p2, p3, v1, v2, v3, a1, a2, a3]
#
#         positions = []
#         velocities = []
#
#         idx = 0
#         for _ in range(3):
#             positions.extend(state_24d[idx:idx + 3])  # 3位置
#             idx += 3
#             idx += 1  # 跳过质量
#             idx += 1  # 跳过半径
#             velocities.extend(state_24d[idx:idx + 3])  # 3速度
#             idx += 3
#
#         # 加速度用差分近似（这里用0作为占位，实际应该从模拟器获取）
#         accelerations = [0.0] * 9
#
#         return np.array(positions + velocities + accelerations)
#

# ==================== 5. 训练函数 ====================



def train_physics_unit(model, train_loader, val_loader, epochs=50, lr=0.001, device='cpu'):
    """训练物理层神经网络，记录损失"""
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    # 记录损失
    train_losses = []
    val_losses = []

    print("\n训练物理层神经网络 L_a")
    print("任务: S(t) → S(t+Δt)")
    print("-" * 50)

    for epoch in range(epochs):
        # 训练
        model.train()
        total_train_loss = 0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)

            optimizer.zero_grad()
            pred_y = model(batch_x)
            loss = criterion(pred_y, batch_y)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()

        avg_train_loss = total_train_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        # 验证
        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                pred_y = model(batch_x)
                loss = criterion(pred_y, batch_y)
                total_val_loss += loss.item()

        avg_val_loss = total_val_loss / len(val_loader)
        val_losses.append(avg_val_loss)

        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch + 1}/{epochs} - Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}")

    return model, train_losses, val_losses


def train_language_layer(model, train_loader, val_loader, epochs=50, lr=0.001, device='cpu'):
    """训练语言层神经网络，记录损失"""
    model = model.to(device)
    optimizer = optim.Adam(model.state_predictor.parameters(), lr=lr)
    criterion = nn.MSELoss()

    train_losses = []
    val_losses = []

    print("\n训练语言层神经网络")
    print("输入: 物理层各层输出 + 时间编码")
    print("输出: 位置+速度+加速度")
    print("-" * 50)

    for epoch in range(epochs):
        # 训练
        model.train()
        total_train_loss = 0
        for batch_x, batch_t, batch_y in train_loader:
            batch_x, batch_t, batch_y = batch_x.to(device), batch_t.to(device), batch_y.to(device)

            optimizer.zero_grad()
            pred_y = model(batch_x, batch_t)
            loss = criterion(pred_y, batch_y)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()

        avg_train_loss = total_train_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        # 验证
        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for batch_x, batch_t, batch_y in val_loader:
                batch_x, batch_t, batch_y = batch_x.to(device), batch_t.to(device), batch_y.to(device)
                pred_y = model(batch_x, batch_t)
                loss = criterion(pred_y, batch_y)
                total_val_loss += loss.item()

        avg_val_loss = total_val_loss / len(val_loader)
        val_losses.append(avg_val_loss)

        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch + 1}/{epochs} - Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}")

    return model, train_losses, val_losses


def plot_losses(physics_train_loss, physics_val_loss, language_train_loss, language_val_loss, save_dir='./results'):
    """绘制损失曲线"""
    os.makedirs(save_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # 物理层损失
    axes[0].plot(physics_train_loss, label='Train Loss', color='blue')
    axes[0].plot(physics_val_loss, label='Validation Loss', color='red')
    axes[0].set_title('Physical Layer Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('MSE Loss')
    axes[0].legend()
    axes[0].grid(True)

    # 语言层损失
    axes[1].plot(language_train_loss, label='Train Loss', color='blue')
    axes[1].plot(language_val_loss, label='Validation Loss', color='red')
    axes[1].set_title('Language Layer Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('MSE Loss')
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(f'{save_dir}/loss_curves.png', dpi=150)
    plt.show()
    print(f"损失曲线已保存到 {save_dir}/loss_curves.png")


def save_metrics(metrics, save_dir='./results'):
    """保存指标到JSON文件"""
    os.makedirs(save_dir, exist_ok=True)

    import json
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    with open(f'{save_dir}/metrics_{timestamp}.json', 'w') as f:
        json.dump(metrics, f, indent=2)

    print(f"指标已保存到 {save_dir}/metrics_{timestamp}.json")



# ==================== 6. 模型管理器（修正版） ====================

class PhysicsModelManager:
    def __init__(self, model_dir='./models'):
        self.model_dir = model_dir
        os.makedirs(model_dir, exist_ok=True)
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        self.physics_unit = None
        self.language_layer = None
        self.scaler = None

    def train_physics_only(self, n_samples=5000, steps=5, epochs=50):
        """只训练物理层神经网络"""
        print("\n" + "=" * 60)
        print("训练物理层神经网络 L_a")
        print("=" * 60)

        # 生成轨迹数据
        data_gen = TrajectoryDataGenerator(n_samples=n_samples, steps_per_sample=steps)
        self.scaler = data_gen.get_scaler()

        # 创建数据集
        dataset = PhysicsDataset(data_gen, mode='train')
        train_loader = DataLoader(dataset, batch_size=64, shuffle=True)

        # 创建并训练模型
        self.physics_unit = PhysicsUnit(state_dim=24)
        self.physics_unit = train_physics_unit(
            self.physics_unit, train_loader, epochs, device=self.device
        )

        # 保存（分开保存模型和scaler）
        torch.save({
            'physics_state_dict': self.physics_unit.state_dict(),
        }, f'{self.model_dir}/physics_unit.pth')

        with open(f'{self.model_dir}/scaler.pkl', 'wb') as f:
            pickle.dump(self.scaler, f)

        print(f"\n保存到 {self.model_dir}/physics_unit.pth")
        print(f"Scaler保存到 {self.model_dir}/scaler.pkl")

    def train_language_only(self, n_samples=5000, steps=5, epochs=50, physics_path=None):
        """只训练语言层神经网络"""
        print("\n" + "=" * 60)
        print("训练语言层神经网络")
        print("=" * 60)

        # 加载物理层
        if physics_path is None:
            physics_path = f'{self.model_dir}/physics_unit.pth'

        # 加载模型权重（weights_only=False 解决scaler问题）
        checkpoint = torch.load(physics_path, map_location=self.device, weights_only=False)

        self.physics_unit = PhysicsUnit(state_dim=24)
        self.physics_unit.load_state_dict(checkpoint['physics_state_dict'])
        self.physics_unit.to(self.device)
        self.physics_unit.eval()

        # 加载scaler
        with open(f'{self.model_dir}/scaler.pkl', 'rb') as f:
            self.scaler = pickle.load(f)

        # 生成轨迹数据
        data_gen = TrajectoryDataGenerator(n_samples=n_samples, steps_per_sample=steps)
        data_gen.scaler = self.scaler  # 使用相同的scaler

        # 重新标准化数据（使用已保存的scaler）
        n_samples, n_steps, state_dim = data_gen.trajectories.shape
        flat_traj = data_gen.trajectories.reshape(-1, state_dim)
        data_gen.trajectories_scaled = self.scaler.transform(flat_traj).reshape(n_samples, n_steps, state_dim)

        # 创建数据集
        dataset = LanguageDataset(data_gen, mode='train')
        train_loader = DataLoader(dataset, batch_size=64, shuffle=True)

        # 创建并训练语言层
        self.language_layer = LanguageLayer(physics_unit=self.physics_unit)
        self.language_layer = train_language_layer(
            self.language_layer, train_loader, epochs, device=self.device
        )

        # 保存完整模型
        torch.save({
            'physics_state_dict': self.physics_unit.state_dict(),
            'language_state_dict': self.language_layer.state_dict(),
        }, f'{self.model_dir}/full_model.pth')

        # 保存scaler（如果还没有）
        with open(f'{self.model_dir}/scaler.pkl', 'wb') as f:
            pickle.dump(self.scaler, f)

        print(f"\n保存到 {self.model_dir}/full_model.pth")

    def load_model(self):
        """加载完整模型"""
        checkpoint = torch.load(f'{self.model_dir}/full_model.pth', map_location=self.device, weights_only=False)

        self.physics_unit = PhysicsUnit(state_dim=24)
        self.physics_unit.load_state_dict(checkpoint['physics_state_dict'])
        self.physics_unit.to(self.device)
        self.physics_unit.eval()

        self.language_layer = LanguageLayer(physics_unit=self.physics_unit)
        self.language_layer.load_state_dict(checkpoint['language_state_dict'])
        self.language_layer.to(self.device)
        self.language_layer.eval()

        # 加载scaler
        with open(f'{self.model_dir}/scaler.pkl', 'rb') as f:
            self.scaler = pickle.load(f)

        print("模型加载成功")









    def predict_state(self, initial_state, t_normalized):
        """预测指定时间的状态"""
        init_scaled = self.scaler.transform(initial_state.reshape(1, -1))
        init_tensor = torch.tensor(init_scaled, dtype=torch.float32).to(self.device)
        t_tensor = torch.tensor([[t_normalized]], dtype=torch.float32).to(self.device)

        with torch.no_grad():
            pred_state = self.language_layer(init_tensor, t_tensor)

        return pred_state.cpu().numpy()

    def step_n(self, initial_state, n_steps):
        """使用物理层执行n步演化"""
        state_scaled = self.scaler.transform(initial_state.reshape(1, -1))
        state_tensor = torch.tensor(state_scaled, dtype=torch.float32).to(self.device)

        with torch.no_grad():
            trajectory = self.physics_unit.step_n(state_tensor, n_steps, return_trajectory=True)

        # 反标准化
        n_points = trajectory.shape[1]
        flat = trajectory.cpu().numpy().reshape(-1, 24)
        flat_inv = self.scaler.inverse_transform(flat)
        return flat_inv.reshape(1, n_points, 24)[0]


# # ==================== 7. 主程序 ====================
#
# def main():
#     print("=" * 60)
#     print("物理层神经网络 L_a + 语言层神经网络")
#     print("=" * 60)
#     print("\n核心设计:")
#     print("  物理层 L_a: S(t) → S(t+Δt)，可嵌套")
#     print("  语言层: 从物理层各层输出 + 时间编码 → 完整状态")
#     print("=" * 60)
#
#     manager = PhysicsModelManager()
#
#     MODE = 'train_all'  # 'train_physics', 'train_language', 'train_all', 'test'
#
#     if MODE == 'train_physics':
#         manager.train_physics_only(n_samples=3000, steps=10, epochs=30)
#
#     elif MODE == 'train_language':
#         manager.train_language_only(n_samples=3000, steps=10, epochs=30)
#
#     elif MODE == 'train_all':
#         manager.train_physics_only(n_samples=3000, steps=10, epochs=30)
#         manager.train_language_only(n_samples=3000, steps=10, epochs=30)
#
#     elif MODE == 'test':
#         manager.load_model()
#
#         # 测试：用物理层执行多步演化
#         print("\n测试物理层嵌套性质: L_a(t0, 3Δt) = L_a(L_a(L_a(t0)))")
#
#         # 生成一个测试初始状态
#         gen = TrainingDataGenerator()
#         pos0, vel0, masses, radii = gen.generate_random_initial_conditions()
#         init_state = []
#         for i in range(3):
#             init_state.extend(pos0[i])
#             init_state.append(masses[i])
#             init_state.append(radii[i])
#             init_state.extend(vel0[i])
#         init_state = np.array(init_state)
#
#         # 方法1：一步3步
#         traj_direct = manager.step_n(init_state, 3)
#
#         # 方法2：分三步
#         s1 = manager.step_n(init_state, 1)[1]
#         s2 = manager.step_n(s1, 1)[1]
#         s3 = manager.step_n(s2, 1)[1]
#
#         print(f"\n初始状态 (前10维): {init_state[:10]}")
#         print(f"直接3步后 (前10维): {traj_direct[3][:10]}")
#         print(f"分3步后 (前10维): {s3[:10]}")
#
#         error = np.mean(np.abs(traj_direct[3] - s3))
#         print(f"\n嵌套误差: {error:.6f}")
#
#         if error < 1e-3:
#             print("✓ L_a 满足嵌套性质")
#         else:
#             print("✗ L_a 嵌套性质需要进一步训练")
#
#
# if __name__ == "__main__":
#     main()

# ==================== 修改主程序 ====================

# ==================== 传统对比模型 ====================

class TraditionalMLP(nn.Module):
    """
    传统MLP对比模型
    直接学习: 初始状态 + 时间 → 目标状态
    不使用嵌套的物理层结构
    """

    def __init__(self, input_dim=25, hidden_dims=[512, 256, 128], output_dim=27):
        super().__init__()

        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.3)
            ])
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x, t):
        """x: 初始状态 (24维), t: 时间 (1维) -> 拼接后25维输入"""
        combined = torch.cat([x, t], dim=1)
        return self.net(combined)


class PolynomialBaseline:
    """
    多项式基线模型
    使用多项式拟合位置-时间关系
    这是一个非神经网络的传统方法
    """

    def __init__(self, degree=3):
        self.degree = degree
        self.coefficients = None

    def fit(self, X, y):
        """
        X: (n_samples, 25) 初始状态+时间
        y: (n_samples, 27) 目标状态
        """
        from sklearn.preprocessing import PolynomialFeatures
        from sklearn.linear_model import Ridge

        self.poly = PolynomialFeatures(degree=self.degree, include_bias=False)
        X_poly = self.poly.fit_transform(X)

        # 为每个输出维度单独拟合
        self.models = []
        for i in range(y.shape[1]):
            model = Ridge(alpha=1.0)
            model.fit(X_poly, y[:, i])
            self.models.append(model)

    def predict(self, X):
        X_poly = self.poly.transform(X)
        predictions = np.array([model.predict(X_poly) for model in self.models]).T
        return predictions


class TraditionalModelManager:
    """传统模型管理器，用于与你的模型对比"""

    def __init__(self, model_dir='./traditional_models'):
        self.model_dir = model_dir
        os.makedirs(model_dir, exist_ok=True)
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = None

    def train_mlp(self, train_loader, val_loader, epochs=50, lr=0.001):
        """训练传统MLP"""
        print("\n" + "=" * 60)
        print("训练传统MLP对比模型")
        print("=" * 60)

        self.model = TraditionalMLP(input_dim=25, output_dim=27).to(self.device)
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        criterion = nn.MSELoss()

        train_losses = []
        val_losses = []

        for epoch in range(epochs):
            # 训练
            self.model.train()
            total_train_loss = 0
            for batch_x, batch_t, batch_y in train_loader:
                batch_x, batch_t, batch_y = batch_x.to(self.device), batch_t.to(self.device), batch_y.to(self.device)

                optimizer.zero_grad()
                pred_y = self.model(batch_x, batch_t)
                loss = criterion(pred_y, batch_y)
                loss.backward()
                optimizer.step()
                total_train_loss += loss.item()

            avg_train_loss = total_train_loss / len(train_loader)
            train_losses.append(avg_train_loss)

            # 验证
            self.model.eval()
            total_val_loss = 0
            with torch.no_grad():
                for batch_x, batch_t, batch_y in val_loader:
                    batch_x, batch_t, batch_y = batch_x.to(self.device), batch_t.to(self.device), batch_y.to(
                        self.device)
                    pred_y = self.model(batch_x, batch_t)
                    loss = criterion(pred_y, batch_y)
                    total_val_loss += loss.item()

            avg_val_loss = total_val_loss / len(val_loader)
            val_losses.append(avg_val_loss)

            if (epoch + 1) % 10 == 0:
                print(f"  Epoch {epoch + 1}/{epochs} - Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}")

        # 保存
        torch.save(self.model.state_dict(), f'{self.model_dir}/traditional_mlp.pth')

        return train_losses, val_losses

    def train_polynomial(self, train_data, val_data):
        """训练多项式基线模型"""
        print("\n" + "=" * 60)
        print("训练多项式基线模型")
        print("=" * 60)

        # 准备数据
        X_train = np.concatenate([train_data[0], train_data[1]], axis=1)  # 初始状态+时间
        y_train = train_data[2]

        X_val = np.concatenate([val_data[0], val_data[1]], axis=1)
        y_val = val_data[2]

        self.model = PolynomialBaseline(degree=3)
        self.model.fit(X_train, y_train)

        # 评估
        train_pred = self.model.predict(X_train)
        val_pred = self.model.predict(X_val)

        train_loss = np.mean((train_pred - y_train) ** 2)
        val_loss = np.mean((val_pred - y_val) ** 2)

        print(f"  训练损失: {train_loss:.6f}")
        print(f"  验证损失: {val_loss:.6f}")

        return train_loss, val_loss

    def predict(self, x, t):
        """预测"""
        if isinstance(self.model, TraditionalMLP):
            x_tensor = torch.tensor(x, dtype=torch.float32).to(self.device)
            t_tensor = torch.tensor(t, dtype=torch.float32).to(self.device)
            with torch.no_grad():
                pred = self.model(x_tensor, t_tensor)
            return pred.cpu().numpy()
        else:
            combined = np.concatenate([x, t], axis=1)
            return self.model.predict(combined)


def main():
    print("=" * 60)
    print("物理层神经网络 L_a + 语言层神经网络")
    print("与传统模型对比实验")
    print("=" * 60)

    manager = PhysicsModelManager()
    traditional_manager = TraditionalModelManager()

    # 参数配置
    N_SAMPLES = 3000
    STEPS = 10
    BATCH_SIZE = 64
    PHYSICS_EPOCHS = 30
    LANGUAGE_EPOCHS = 30

    # ========== 1. 生成共享数据 ==========
    print("\n【步骤1】生成共享数据集")
    print("-" * 40)

    data_gen = TrajectoryDataGenerator(n_samples=N_SAMPLES, steps_per_sample=STEPS)
    scaler = data_gen.get_scaler()

    # 物理层数据集（单步预测）
    physics_train_dataset = PhysicsDataset(data_gen, mode='train')
    physics_val_dataset = PhysicsDataset(data_gen, mode='val')
    physics_train_loader = DataLoader(physics_train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    physics_val_loader = DataLoader(physics_val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 语言层数据集（多步预测）
    language_train_dataset = LanguageDataset(data_gen, mode='train')
    language_val_dataset = LanguageDataset(data_gen, mode='val')
    language_train_loader = DataLoader(language_train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    language_val_loader = DataLoader(language_val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 传统模型需要的数据格式
    n_train = int(N_SAMPLES * 0.8)
    traditional_train_data = (
        data_gen.initial_states_scaled[:n_train],
        data_gen.times[:n_train],
        data_gen.target_states_scaled[:n_train]
    )
    traditional_val_data = (
        data_gen.initial_states_scaled[n_train:],
        data_gen.times[n_train:],
        data_gen.target_states_scaled[n_train:]
    )

    # ========== 2. 训练我们的模型 ==========
    print("\n【步骤2】训练我们的模型")
    print("-" * 40)

    # 2.1 训练物理层
    physics_unit = PhysicsUnit(state_dim=24)
    physics_unit, physics_train_loss, physics_val_loss = train_physics_unit(
        physics_unit, physics_train_loader, physics_val_loader,
        epochs=PHYSICS_EPOCHS, device=manager.device
    )

    # 2.2 训练语言层
    language_layer = LanguageLayer(physics_unit=physics_unit)
    language_layer, language_train_loss, language_val_loss = train_language_layer(
        language_layer, language_train_loader, language_val_loader,
        epochs=LANGUAGE_EPOCHS, device=manager.device
    )

    # 保存我们的模型
    os.makedirs('./models', exist_ok=True)
    torch.save({
        'physics_state_dict': physics_unit.state_dict(),
        'language_state_dict': language_layer.state_dict(),
    }, './models/our_model.pth')

    # ========== 3. 训练传统对比模型 ==========
    print("\n【步骤3】训练传统对比模型")
    print("-" * 40)

    # 3.1 传统MLP
    mlp_train_loss, mlp_val_loss = traditional_manager.train_mlp(
        language_train_loader, language_val_loader, epochs=LANGUAGE_EPOCHS
    )

    # 3.2 多项式基线
    poly_train_loss, poly_val_loss = traditional_manager.train_polynomial(
        traditional_train_data, traditional_val_data
    )

    # ========== 4. 最终评估 ==========
    print("\n【步骤4】最终评估对比")
    print("=" * 60)

    # 获取最终损失
    our_physics_final_loss = physics_val_loss[-1] if physics_val_loss else 0
    our_language_final_loss = language_val_loss[-1] if language_val_loss else 0
    mlp_final_loss = mlp_val_loss[-1] if mlp_val_loss else 0
    poly_final_loss = poly_val_loss if isinstance(poly_val_loss, float) else poly_val_loss

    print("\n模型对比结果:")
    print("-" * 60)
    print(f"{'模型':<30} {'验证损失 (MSE)':<20}")
    print("-" * 60)
    print(f"{'我们的模型-物理层':<30} {our_physics_final_loss:.6f}")
    print(f"{'我们的模型-语言层':<30} {our_language_final_loss:.6f}")
    print(f"{'传统MLP (对比)':<30} {mlp_final_loss:.6f}")
    print(f"{'多项式回归 (基线)':<30} {poly_final_loss:.6f}")
    print("-" * 60)

    # 判断是否更好
    improvement_mlp = ((mlp_final_loss - our_language_final_loss) / max(mlp_final_loss, 1e-8)) * 100
    improvement_poly = ((poly_final_loss - our_language_final_loss) / max(poly_final_loss, 1e-8)) * 100

    print(f"\n相对传统MLP改进: {improvement_mlp:.2f}%")
    print(f"相对多项式基线改进: {improvement_poly:.2f}%")

    # ========== 5. 可视化 ==========
    print("\n【步骤5】生成可视化图表")
    print("-" * 40)

    plot_losses(physics_train_loss, physics_val_loss, language_train_loss, language_val_loss)

    # 绘制模型对比图
    plt.figure(figsize=(10, 6))

    models = ['Our Model\n(Physics)', 'Our Model\n(Language)', 'Traditional\nMLP', 'Polynomial\nBaseline']
    losses = [our_physics_final_loss, our_language_final_loss, mlp_final_loss, poly_final_loss]
    colors = ['blue', 'green', 'orange', 'red']

    bars = plt.bar(models, losses, color=colors)
    plt.ylabel('Validation Loss (MSE)')
    plt.title('Model Comparison')
    plt.yscale('log')

    for bar, loss in zip(bars, losses):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                 f'{loss:.4f}', ha='center', va='bottom')

    plt.tight_layout()
    os.makedirs('./results', exist_ok=True)
    plt.savefig('./results/model_comparison.png', dpi=150)
    plt.show()

    # 保存指标
    metrics = {
        'our_model_physics_final_loss': our_physics_final_loss,
        'our_model_language_final_loss': our_language_final_loss,
        'traditional_mlp_final_loss': mlp_final_loss,
        'polynomial_baseline_final_loss': poly_final_loss,
        'improvement_over_mlp_percent': improvement_mlp,
        'improvement_over_poly_percent': improvement_poly,
    }

    save_metrics(metrics)

    print("\n实验完成！结果保存在 ./results/ 目录")




if __name__ == "__main__":
    main()

#
# def main():
#     print("=" * 60)
#     print("物理层神经网络 L_a + 语言层神经网络")
#     print("与传统模型对比实验")
#     print("=" * 60)
#
#     manager = PhysicsModelManager()
#     traditional_manager = TraditionalModelManager()
#
#     # 参数配置
#     N_SAMPLES = 3000
#     STEPS = 10
#     BATCH_SIZE = 64
#     PHYSICS_EPOCHS = 30
#     LANGUAGE_EPOCHS = 30
#
#     # ========== 1. 生成共享数据 ==========
#     print("\n【步骤1】生成共享数据集")
#     print("-" * 40)
#
#     data_gen = TrajectoryDataGenerator(n_samples=N_SAMPLES, steps_per_sample=STEPS)
#     scaler = data_gen.get_scaler()
#
#     # 划分训练/验证集
#     n_train = int(N_SAMPLES * 0.8)
#
#     # 物理层数据集（单步预测）
#     physics_train_dataset = PhysicsDataset(data_gen, mode='train')
#     physics_val_dataset = PhysicsDataset(data_gen, mode='val')
#     physics_train_loader = DataLoader(physics_train_dataset, batch_size=BATCH_SIZE, shuffle=True)
#     physics_val_loader = DataLoader(physics_val_dataset, batch_size=BATCH_SIZE, shuffle=False)
#
#     # 语言层数据集（多步预测）
#     language_train_dataset = LanguageDataset(data_gen, mode='train')
#     language_val_dataset = LanguageDataset(data_gen, mode='val')
#     language_train_loader = DataLoader(language_train_dataset, batch_size=BATCH_SIZE, shuffle=True)
#     language_val_loader = DataLoader(language_val_dataset, batch_size=BATCH_SIZE, shuffle=False)
#
#     # 传统模型需要的数据格式
#     traditional_train_data = (
#         data_gen.initial_states_scaled[:n_train],
#         data_gen.times[:n_train],
#         data_gen.target_states_scaled[:n_train]
#     )
#     traditional_val_data = (
#         data_gen.initial_states_scaled[n_train:],
#         data_gen.times[n_train:],
#         data_gen.target_states_scaled[n_train:]
#     )
#
#     # ========== 2. 训练我们的模型 ==========
#     print("\n【步骤2】训练我们的模型")
#     print("-" * 40)
#
#     # 2.1 训练物理层
#     physics_unit = PhysicsUnit(state_dim=24)
#     physics_unit, physics_train_loss, physics_val_loss = train_physics_unit(
#         physics_unit, physics_train_loader, physics_val_loader,
#         epochs=PHYSICS_EPOCHS, device=manager.device
#     )
#
#     # 2.2 训练语言层
#     language_layer = LanguageLayer(physics_unit=physics_unit)
#     language_layer, language_train_loss, language_val_loss = train_language_layer(
#         language_layer, language_train_loader, language_val_loader,
#         epochs=LANGUAGE_EPOCHS, device=manager.device
#     )
#
#     # 保存我们的模型
#     os.makedirs('./models', exist_ok=True)
#     torch.save({
#         'physics_state_dict': physics_unit.state_dict(),
#         'language_state_dict': language_layer.state_dict(),
#     }, './models/our_model.pth')
#
#     # ========== 3. 训练传统对比模型 ==========
#     print("\n【步骤3】训练传统对比模型")
#     print("-" * 40)
#
#     # 3.1 传统MLP
#     mlp_train_loss, mlp_val_loss = traditional_manager.train_mlp(
#         language_train_loader, language_val_loader, epochs=LANGUAGE_EPOCHS
#     )
#
#     # 3.2 多项式基线
#     poly_train_loss, poly_val_loss = traditional_manager.train_polynomial(
#         traditional_train_data, traditional_val_data
#     )
#
#     # ========== 4. 最终评估 ==========
#     print("\n【步骤4】最终评估对比")
#     print("=" * 60)
#
#     # 获取最终损失
#     our_physics_final_loss = physics_val_loss[-1] if physics_val_loss else 0
#     our_language_final_loss = language_val_loss[-1] if language_val_loss else 0
#     mlp_final_loss = mlp_val_loss[-1] if mlp_val_loss else 0
#     poly_final_loss = poly_val_loss if isinstance(poly_val_loss, float) else poly_val_loss
#
#     # 计算传统MLP的最终损失
#     print("\n模型对比结果:")
#     print("-" * 60)
#     print(f"{'模型':<30} {'验证损失 (MSE)':<20}")
#     print("-" * 60)
#     print(f"{'我们的模型-物理层':<30} {our_physics_final_loss:.6f}")
#     print(f"{'我们的模型-语言层':<30} {our_language_final_loss:.6f}")
#     print(f"{'传统MLP (对比)':<30} {mlp_final_loss:.6f}")
#     print(f"{'多项式回归 (基线)':<30} {poly_final_loss:.6f}")
#     print("-" * 60)
#
#     # 判断是否更好
#     improvement_mlp = ((mlp_final_loss - our_language_final_loss) / mlp_final_loss) * 100
#     improvement_poly = ((poly_final_loss - our_language_final_loss) / poly_final_loss) * 100
#
#     print(f"\n相对传统MLP改进: {improvement_mlp:.2f}%")
#     print(f"相对多项式基线改进: {improvement_poly:.2f}%")
#
#     # ========== 5. 可视化 ==========
#     print("\n【步骤5】生成可视化图表")
#     print("-" * 40)
#
#     plot_losses(physics_train_loss, physics_val_loss, language_train_loss, language_val_loss)
#
#     # 绘制模型对比图
#     plt.figure(figsize=(10, 6))
#
#     models = ['Our Model\n(Physics)', 'Our Model\n(Language)', 'Traditional\nMLP', 'Polynomial\nBaseline']
#     losses = [our_physics_final_loss, our_language_final_loss, mlp_final_loss, poly_final_loss]
#     colors = ['blue', 'green', 'orange', 'red']
#
#     bars = plt.bar(models, losses, color=colors)
#     plt.ylabel('Validation Loss (MSE)')
#     plt.title('Model Comparison')
#     plt.yscale('log')  # 使用对数尺度便于比较
#
#     # 添加数值标签
#     for bar, loss in zip(bars, losses):
#         plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
#                  f'{loss:.4f}', ha='center', va='bottom')
#
#     plt.tight_layout()
#     plt.savefig('./results/model_comparison.png', dpi=150)
#     plt.show()
#
#     # 保存指标
#     metrics = {
#         'our_model_physics_final_loss': our_physics_final_loss,
#         'our_model_language_final_loss': our_language_final_loss,
#         'traditional_mlp_final_loss': mlp_final_loss,
#         'polynomial_baseline_final_loss': poly_final_loss,
#         'improvement_over_mlp_percent': improvement_mlp,
#         'improvement_over_poly_percent': improvement_poly,
#         'physics_train_losses': physics_train_loss,
#         'physics_val_losses': physics_val_loss,
#         'language_train_losses': language_train_loss,
#         'language_val_losses': language_val_loss,
#         'mlp_train_losses': mlp_train_loss,
#         'mlp_val_losses': mlp_val_loss
#     }
#
#     save_metrics(metrics)
#
#     print("\n实验完成！结果保存在 ./results/ 目录")
#
#
# if __name__ == "__main__":
#     main()