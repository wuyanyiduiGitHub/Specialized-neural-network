import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from sklearn.preprocessing import StandardScaler
import warnings
import pickle

warnings.filterwarnings('ignore')


# ==================== 1. 物理层 ====================

class PhysicalLayer(nn.Module):
    """物理层：预测三球最终位置"""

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


# ==================== 2. 语言层（极简） ====================

class LanguageLayer(nn.Module):
    """
    极简语言层：只做特征提取 + 预剪枝

    输入：原始物理参数
    输出：物理层后层特征（可选的线性变换）
    """

    def __init__(self, physical_layer, extract_layer=2, keep_ratio=0.5, output_dim=None):
        """
        参数:
        physical_layer: 训练好的物理层
        extract_layer: 从第几层提取特征 (0,1,2,3)
        keep_ratio: 剪枝保留比例
        output_dim: 可选的输出维度，None表示直接输出剪枝后的特征
        """
        super().__init__()

        self.physical = physical_layer
        self.extract_layer = extract_layer

        # 冻结物理层
        for param in self.physical.parameters():
            param.requires_grad = False

        # 该层的维度
        layer_dims = [256, 512, 256, 128]
        self.input_dim = layer_dims[extract_layer]

        # 剪枝保留索引
        self.register_buffer('keep_indices', None)
        self.keep_ratio = keep_ratio

        # 可选的输出投影
        if output_dim is not None:
            self.proj = nn.Linear(self.input_dim, output_dim)
        else:
            self.proj = None

    def set_keep_indices(self, keep_indices):
        """设置剪枝后要保留的神经元索引"""
        self.keep_indices = keep_indices
        self.input_dim = len(keep_indices)
        if self.proj is not None:
            self.proj = nn.Linear(self.input_dim, self.proj.out_features)

    def forward(self, x):
        """
        输入: x (batch, 25) 原始物理参数
        输出: 物理层后层特征
        """
        _, features = self.physical(x, return_features=True)
        feat = features[self.extract_layer]

        if self.keep_indices is not None:
            feat = feat[:, self.keep_indices]

        if self.proj is not None:
            feat = self.proj(feat)

        return feat


# ==================== 3. 数据生成 ====================

class PhysicalDataGenerator:
    """生成物理训练数据"""

    def __init__(self, n_samples=5000, dt=0.01, t_max=2.0, random_seed=42):
        np.random.seed(random_seed)

        # 导入你的模拟器
        from point_phyfical import TrainingDataGenerator
        self.generator = TrainingDataGenerator(dt=dt, t_max=t_max)
        self.n_samples = n_samples

        print(f"生成物理数据 ({n_samples} 个样本)...")
        self.features = []
        self.labels = []
        for i in range(n_samples):
            f, l = self.generator.generate_training_sample()
            self.features.append(f)
            self.labels.append(l)
            if (i + 1) % 1000 == 0:
                print(f"  已生成 {i + 1}/{n_samples}")

        self.features = np.array(self.features)
        self.labels = np.array(self.labels)

        # 标准化
        self.scaler = StandardScaler()
        self.features_scaled = self.scaler.fit_transform(self.features)

    def get_scaler(self):
        return self.scaler


# ==================== 4. 预剪枝计算 ====================

def compute_pruning_indices(model, dataloader, keep_ratio=0.5):
    """
    基于方差计算剪枝索引

    原理：保留方差大的神经元（信息量更大）
    """
    print(f"计算剪枝索引 (保留比例={keep_ratio})...")

    all_features = []
    device = next(model.parameters()).device

    model.eval()
    with torch.no_grad():
        for batch_x, _ in dataloader:
            batch_x = batch_x.to(device)
            features = model(batch_x)
            all_features.append(features.cpu().numpy())

    all_features = np.concatenate(all_features, axis=0)
    variances = np.var(all_features, axis=0)

    n_keep = int(len(variances) * keep_ratio)
    keep_indices = np.argsort(variances)[-n_keep:]

    print(f"  原始维度: {len(variances)} -> 剪枝后: {n_keep}")

    return torch.tensor(keep_indices, dtype=torch.long)


# ==================== 5. 训练 ====================

def train_physical_layer(model, train_loader, epochs=50, lr=0.001):
    """训练物理层"""
    device = next(model.parameters()).device
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    print("\n训练物理层...")
    for epoch in range(epochs):
        total_loss = 0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)

            optimizer.zero_grad()
            pred = model(batch_x)
            loss = criterion(pred, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        if (epoch + 1) % 10 == 0:
            avg_loss = total_loss / len(train_loader)
            print(f"  Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.6f}")

    return model


def extract_features(model, dataloader):
    """用语言层提取特征"""
    device = next(model.parameters()).device
    model.eval()

    all_features = []
    with torch.no_grad():
        for batch_x, _ in dataloader:
            batch_x = batch_x.to(device)
            features = model(batch_x)
            all_features.append(features.cpu().numpy())

    return np.concatenate(all_features, axis=0)


# ==================== 6. 主程序 ====================

def main():
    print("=" * 60)
    print("物理层 + 语言层（后层特征 + 预剪枝）")
    print("=" * 60)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"设备: {device}")

    # 参数配置
    EXTRACT_LAYER = 2  # 从第3层提取特征 (0,1,2,3)
    KEEP_RATIO = 0.5  # 剪枝保留比例
    OUTPUT_DIM = 64  # 输出维度（可选，None表示不压缩）
    BATCH_SIZE = 64
    PHYSICAL_EPOCHS = 50

    # ========== 1. 生成数据 ==========
    print("\n【步骤1】生成数据")
    print("-" * 40)

    data = PhysicalDataGenerator(n_samples=5000)

    # 划分训练/验证
    n_train = int(len(data.features) * 0.8)
    train_dataset = torch.utils.data.TensorDataset(
        torch.tensor(data.features_scaled[:n_train], dtype=torch.float32),
        torch.tensor(data.labels[:n_train], dtype=torch.float32)
    )
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    # ========== 2. 训练物理层 ==========
    print("\n【步骤2】训练物理层")
    print("-" * 40)

    physical_model = PhysicalLayer().to(device)
    physical_model = train_physical_layer(physical_model, train_loader, epochs=PHYSICAL_EPOCHS)

    # 保存
    torch.save(physical_model.state_dict(), 'physical_layer.pth')
    with open('scaler.pkl', 'wb') as f:
        pickle.dump(data.get_scaler(), f)
    print("物理层已保存")

    # ========== 3. 创建语言层并剪枝 ==========
    print("\n【步骤3】创建语言层")
    print("-" * 40)

    language_model = LanguageLayer(
        physical_layer=physical_model,
        extract_layer=EXTRACT_LAYER,
        keep_ratio=KEEP_RATIO,
        output_dim=OUTPUT_DIM
    ).to(device)

    print(f"提取层: 第{EXTRACT_LAYER + 1}层 (维度: {language_model.input_dim})")
    print(f"输出维度: {OUTPUT_DIM if OUTPUT_DIM else '不变'}")

    # 计算剪枝索引
    print("\n【步骤4】预剪枝")
    print("-" * 40)

    prune_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)
    keep_indices = compute_pruning_indices(language_model, prune_loader, KEEP_RATIO)
    language_model.set_keep_indices(keep_indices)
    language_model.to(device)

    # ========== 4. 提取特征 ==========
    print("\n【步骤5】提取特征")
    print("-" * 40)

    features = extract_features(language_model, train_loader)
    print(f"提取的特征形状: {features.shape}")

    # ========== 5. 保存 ==========
    print("\n【步骤6】保存模型")
    print("-" * 40)

    torch.save({
        'physical_state_dict': physical_model.state_dict(),
        'language_state_dict': language_model.state_dict(),
        'keep_indices': keep_indices,
        'extract_layer': EXTRACT_LAYER,
        'output_dim': OUTPUT_DIM,
        'scaler': data.get_scaler()
    }, 'full_model.pth')

    print("完整模型已保存到 full_model.pth")

    # ========== 6. 测试 ==========
    print("\n【步骤7】测试")
    print("-" * 40)

    language_model.eval()
    test_x = torch.tensor(data.features_scaled[0:1], dtype=torch.float32).to(device)
    output = language_model(test_x)
    print(f"输入: 物理参数 (1, 25)")
    print(f"输出: 语言层特征 (1, {output.shape[1]})")
    print(f"\n输出示例:\n{output[0, :10].cpu().detach().numpy()}")

    print("\n完成！")


if __name__ == "__main__":
    main()