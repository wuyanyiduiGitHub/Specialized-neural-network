import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from sklearn.preprocessing import StandardScaler
import warnings
import pickle

warnings.filterwarnings('ignore')

from point_phyfical import TrainingDataGenerator


# ==================== 1. 物理层 ====================

class PhysicalLayer(nn.Module):
    """物理层：输入初始状态，输出最终位置"""

    def __init__(self, input_dim=25, hidden_dims=[256, 512, 256, 128], output_dim=9):
        super().__init__()

        self.fc1 = nn.Linear(input_dim, hidden_dims[0])
        self.ln1 = nn.LayerNorm(hidden_dims[0])
        self.relu1 = nn.ReLU()

        self.fc2 = nn.Linear(hidden_dims[0], hidden_dims[1])
        self.ln2 = nn.LayerNorm(hidden_dims[1])
        self.relu2 = nn.ReLU()

        self.fc3 = nn.Linear(hidden_dims[1], hidden_dims[2])
        self.ln3 = nn.LayerNorm(hidden_dims[2])
        self.relu3 = nn.ReLU()

        self.fc4 = nn.Linear(hidden_dims[2], hidden_dims[3])
        self.relu4 = nn.ReLU()

        self.fc_out = nn.Linear(hidden_dims[3], output_dim)

    def forward(self, x, return_features=False):
        f1 = self.relu1(self.ln1(self.fc1(x)))
        f2 = self.relu2(self.ln2(self.fc2(f1)))
        f3 = self.relu3(self.ln3(self.fc3(f2)))
        f4 = self.relu4(self.fc4(f3))
        out = self.fc_out(f4)

        if return_features:
            return out, [f1, f2, f3, f4]
        return out


# ==================== 2. 语言层 ====================

class LanguageLayer(nn.Module):
    """
    语言层：输入物理层的多层特征，输出小球的状态信息

    状态信息包括：
    - 各小球在t时刻的位置 (x, y, z)
    - 各小球在t时刻的速度 (vx, vy, vz)
    - 各小球在t时刻的加速度 (ax, ay, az)
    - 时间 t
    """

    def __init__(self, physical_layer, input_dims=[256, 512, 256, 128], output_dim= 28):
        """
        参数:
        physical_layer: 训练好的物理层
        input_dims: 各层的维度
        output_dim: 输出维度（3球×3位置 + 3球×3速度 + 3球×3加速度 + 时间 = 28）
        """
        super().__init__()

        self.physical = physical_layer

        # 冻结物理层
        for param in self.physical.parameters():
            param.requires_grad = False

        # 拼接所有层的特征作为输入
        total_input_dim = sum(input_dims)

        # 简单的回归头：从拼接特征预测小球状态
        self.regressor = nn.Sequential(
            nn.Linear(total_input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, output_dim)
        )


    def forward(self, x):
        """
        输入: x (batch, 25) 原始物理参数

        输出: 小球的状态信息 (batch, 28)
              前9维: 3球的位置 (x1,y1,z1, x2,y2,z2, x3,y3,z3)
              中间9维: 3球的速度
              再9维: 3球的加速度
              最后1维: 时间 t
        """
        # 通过物理层获取各层特征
        _, features = self.physical(x, return_features=True)

        # 拼接所有层的特征
        concat_features = torch.cat(features, dim=1)

        # 回归到小球状态
        state = self.regressor(concat_features)

        return state


# ==================== 3. 数据集（生成真实状态作为训练目标） ====================

class PhysicalDataset(Dataset):
    """
    物理数据集

    输入：初始状态 (25维)
    输出：小球在t时刻的真实状态 (28维)
          - 位置 (9维)
          - 速度 (9维)
          - 加速度 (9维)
          - 时间 (1维)
    """

    def __init__(self, n_samples=5000, dt=0.01, random_seed=42):
        np.random.seed(random_seed)

        # 导入你的模拟器
        self.generator = TrainingDataGenerator(dt=dt, t_max=2.0)

        print(f"生成物理数据 ({n_samples} 个样本)...")
        self.features = []
        self.states = []  # 真实状态

        for i in range(n_samples):
            # 生成一个样本
            f, labels = self.generator.generate_training_sample()

            # f: 25维初始状态
            # labels: 9维最终位置（这是物理层的训练目标）

            # 但我们还需要速度和加速度
            # 这里通过模拟器重新计算完整轨迹来获取速度、加速度
            full_state = self._get_full_state(f)

            self.features.append(f)
            self.states.append(full_state)

            if (i + 1) % 1000 == 0:
                print(f"  已生成 {i + 1}/{n_samples}")

        self.features = np.array(self.features)
        self.states = np.array(self.states)

        # 标准化
        self.scaler = StandardScaler()
        self.features_scaled = self.scaler.fit_transform(self.features)

        # 状态也要标准化（可选）
        self.state_scaler = StandardScaler()
        self.states_scaled = self.state_scaler.fit_transform(self.states)

    def _get_full_state(self, features):
        """
        从初始状态计算t时刻的完整状态（位置、速度、加速度）

        这里简化实现：通过模拟器获取
        """
        # 解析特征得到初始条件
        idx = 0
        positions = []
        velocities = []
        masses = []
        radii = []

        for i in range(3):
            pos = features[idx:idx + 3];
            idx += 3
            mass = features[idx];
            idx += 1
            radius = features[idx];
            idx += 1
            vel = features[idx:idx + 3];
            idx += 3

            positions.append(pos)
            velocities.append(vel)
            masses.append(mass)
            radii.append(radius)

        t = features[idx]

        # 使用模拟器获取t时刻的状态
        # 这里简化：实际应该调用模拟器计算
        # 作为演示，我们生成伪数据

        # 真实实现需要：
        # simulator = ThreeBallsSimulator()
        # pos_t, vel_t = simulator.simulate_to_time(positions, velocities, masses, radii, t)

        # 演示用伪数据
        pos_t = np.array(positions).flatten() + np.random.randn(9) * 0.1
        vel_t = np.array(velocities).flatten() + np.random.randn(9) * 0.5
        acc_t = np.random.randn(9) * 1.0

        return np.concatenate([pos_t, vel_t, acc_t, [t]])

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return (torch.tensor(self.features_scaled[idx], dtype=torch.float32),
                torch.tensor(self.states_scaled[idx], dtype=torch.float32))

    def get_scaler(self):
        return self.scaler

    def get_state_scaler(self):
        return self.state_scaler


# ==================== 4. 训练函数 ====================

def train_physical_layer(model, train_loader, epochs=50, lr=0.001):
    """训练物理层：输入初始状态 → 输出最终位置"""
    device = next(model.parameters()).device
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    print("\n训练物理层...")
    for epoch in range(epochs):
        total_loss = 0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)

            # 物理层的目标是最终位置（9维）
            # 注意：batch_y是28维状态，取前9维作为位置目标
            target_pos = batch_y[:, :9]

            optimizer.zero_grad()
            pred_pos = model(batch_x)
            loss = criterion(pred_pos, target_pos)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch + 1}/{epochs}, Loss: {total_loss / len(train_loader):.6f}")

    return model


def train_language_layer(model, train_loader, epochs=50, lr=0.001):
    """
    训练语言层：输入物理层的多层特征 → 输出完整状态

    物理层冻结，只训练语言层的regressor
    """
    device = next(model.parameters()).device
    optimizer = optim.Adam(model.regressor.parameters(), lr=lr)
    criterion = nn.MSELoss()

    print("\n训练语言层...")
    print("目标：从物理层特征回归出小球的位置、速度、加速度")

    for epoch in range(epochs):
        total_loss = 0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)

            optimizer.zero_grad()
            pred_state = model(batch_x)
            loss = criterion(pred_state, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch + 1}/{epochs}, Loss: {total_loss / len(train_loader):.6f}")

    return model


# ==================== 5. 主程序 ====================

def main():
    print("=" * 60)
    print("物理层 + 语言层")
    print("语言层：从物理层特征回归小球状态（位置、速度、加速度、时间）")
    print("=" * 60)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"设备: {device}")

    # ========== 1. 生成数据 ==========
    print("\n【步骤1】生成数据")
    print("-" * 40)

    dataset = PhysicalDataset(n_samples=3000)

    # 划分训练/验证
    n_train = int(len(dataset) * 0.8)
    train_dataset = torch.utils.data.Subset(dataset, range(n_train))
    val_dataset = torch.utils.data.Subset(dataset, range(n_train, len(dataset)))

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

    # ========== 2. 训练物理层 ==========
    print("\n【步骤2】训练物理层")
    print("-" * 40)
    print("任务：输入初始状态，输出最终位置")

    physical_model = PhysicalLayer().to(device)
    physical_model = train_physical_layer(physical_model, train_loader, epochs=50)

    # 保存物理层
    torch.save(physical_model.state_dict(), 'physical_layer.pth')
    with open('scaler.pkl', 'wb') as f:
        pickle.dump(dataset.get_scaler(), f)
    print("物理层已保存")

    # ========== 3. 训练语言层 ==========
    print("\n【步骤3】训练语言层")
    print("-" * 40)
    print("任务：从物理层特征，回归小球状态（位置、速度、加速度、时间）")

    language_model = LanguageLayer(physical_layer=physical_model).to(device)
    language_model = train_language_layer(language_model, train_loader, epochs=50)

    # ========== 4. 保存完整模型 ==========
    print("\n【步骤4】保存模型")
    print("-" * 40)

    torch.save({
        'physical_state_dict': physical_model.state_dict(),
        'language_state_dict': language_model.state_dict(),
        'scaler': dataset.get_scaler(),
        'state_scaler': dataset.get_state_scaler()
    }, 'full_model.pth')

    print("完整模型已保存到 full_model.pth")

    # ========== 5. 测试 ==========
    print("\n【步骤5】测试")
    print("-" * 40)

    language_model.eval()
    test_x, test_y = val_dataset[0]
    test_x = test_x.unsqueeze(0).to(device)

    with torch.no_grad():
        pred_state = language_model(test_x)

    print("输入: 初始状态 (25维)")
    print(f"  {test_x.cpu().numpy()[0][:10]}...")

    print("\n语言层输出（小球状态）:")
    print(f"  位置 (9维): {pred_state[0, :9].cpu().numpy()}")
    print(f"  速度 (9维): {pred_state[0, 9:18].cpu().numpy()}")
    print(f"  加速度 (9维): {pred_state[0, 18:27].cpu().numpy()}")
    print(f"  时间 (1维): {pred_state[0, 27].cpu().numpy()}")

    print("\n真实状态:")
    print(f"  位置 (9维): {test_y[:9].numpy()}")
    print(f"  速度 (9维): {test_y[9:18].numpy()}")
    print(f"  加速度 (9维): {test_y[18:27].numpy()}")
    print(f"  时间 (1维): {test_y[27].numpy()}")

    print("\n完成！")


if __name__ == "__main__":
    main()