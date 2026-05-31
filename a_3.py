import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import warnings
import os
import pickle

warnings.filterwarnings('ignore')

# 导入你的模块
from point_phyfical import TrainingDataGenerator
from speek import DataDescriptionGenerator


# ==================== 1. 物理层模型（与你之前的一致） ====================

class PhysicalLayer(nn.Module):
    """物理层：从初始条件预测三球位置"""

    def __init__(self, input_dim=25, hidden_dims=[256, 512, 256, 128], output_dim=9):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[0]),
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

            nn.Linear(hidden_dims[3], output_dim)
        )

        self.intermediate_outputs = []

    def forward(self, x, return_intermediate=False):
        self.intermediate_outputs = []
        out = x

        for i, layer in enumerate(self.net):
            out = layer(out)
            if isinstance(layer, nn.Linear) and i < len(self.net) - 2:
                self.intermediate_outputs.append(out.clone())

        if return_intermediate:
            return out, self.intermediate_outputs
        return out


class MultiScalePhysicalLayer(nn.Module):
    """多尺度物理层包装器"""

    def __init__(self, physical_layer, extract_layers=[0, 1, 2]):
        super().__init__()
        self.physical = physical_layer
        self.extract_layers = extract_layers

        for param in self.physical.parameters():
            param.requires_grad = False

    def forward(self, x):
        _, intermediates = self.physical(x, return_intermediate=True)
        extracted = [intermediates[i] for i in self.extract_layers if i < len(intermediates)]

        if extracted:
            return torch.cat(extracted, dim=1)
        return intermediates[-1] if intermediates else None


# ==================== 2. 扩展描述生成器（添加属性提取） ====================

class ExtendedDescriptionGenerator(DataDescriptionGenerator):
    """扩展你的描述生成器，添加属性提取功能"""

    def __init__(self):
        super().__init__()

        self.attribute_maps = {
            'mass_relation': {'equal': 0, 'slightly_unequal': 1, 'one_dominant': 2},
            'energy_level': {'low_energy': 0, 'medium_energy': 1, 'high_energy': 2},
            'collision': {'unlikely_collisions': 0, 'possible_collisions': 1, 'likely_collisions': 2},
            'motion_complexity': {'simple': 0, 'moderate': 1, 'complex': 2}
        }

        self.attr_keywords = {
            'mass_relation': {
                'equal': ['质量相等', '质量相同', '等质量'],
                'slightly_unequal': ['质量略大', '稍重', '略有差异'],
                'one_dominant': ['质量大', '较重', '质量优势', '明显更大']
            },
            'energy_level': {
                'low_energy': ['几乎静止', '缓慢', '低速'],
                'medium_energy': ['中速', '中等速度'],
                'high_energy': ['高速', '快速运动', '剧烈']
            },
            'collision': {
                'unlikely_collisions': ['不会发生碰撞', '无碰撞', '相距较远'],
                'possible_collisions': ['可能碰撞', '有机会碰撞'],
                'likely_collisions': ['可能发生碰撞', '碰撞预测', '将发生碰撞']
            },
            'motion_complexity': {
                'simple': ['主要沿', '单一方向', '简单'],
                'moderate': ['两个方向', '适中'],
                'complex': ['分解为', '三个方向', '复杂']
            }
        }

    def extract_attributes(self, description):
        """从描述中提取属性标签"""
        attributes = {}

        for attr_name, value_map in self.attr_keywords.items():
            found = False
            for value_name, keywords in value_map.items():
                for keyword in keywords:
                    if keyword in description:
                        attributes[attr_name] = self.attribute_maps[attr_name][value_name]
                        found = True
                        break
                if found:
                    break
            if not found:
                attributes[attr_name] = 0

        return attributes

    def row_to_dataframe(self, features, labels):
        """将特征向量转换为DataFrame行格式"""
        idx = 0
        row = {}

        for i in range(1, 4):
            row[f'x{i}_0'] = features[idx];
            idx += 1
            row[f'y{i}_0'] = features[idx];
            idx += 1
            row[f'z{i}_0'] = features[idx];
            idx += 1
            row[f'm{i}'] = features[idx];
            idx += 1
            row[f'r{i}'] = features[idx];
            idx += 1
            row[f'vx{i}_0'] = features[idx];
            idx += 1
            row[f'vy{i}_0'] = features[idx];
            idx += 1
            row[f'vz{i}_0'] = features[idx];
            idx += 1

        row['t'] = features[idx]

        for i in range(1, 4):
            row[f'x{i}_t'] = labels[(i - 1) * 3]
            row[f'y{i}_t'] = labels[(i - 1) * 3 + 1]
            row[f'z{i}_t'] = labels[(i - 1) * 3 + 2]

        return pd.Series(row)


# ==================== 3. 语言层数据集（使用物理层的多尺度特征） ====================

class LanguageLayerDataset(Dataset):
    """
    语言层数据集：
    1. 通过物理层提取多尺度特征
    2. 从描述生成器获取属性标签
    """

    def __init__(self, n_samples, physical_generator, desc_generator,
                 multi_scale_physical, scaler, mode='train', random_seed=42):

        self.physical_generator = physical_generator
        self.desc_generator = desc_generator
        self.multi_scale_physical = multi_scale_physical
        self.scaler = scaler
        self.device = next(multi_scale_physical.parameters()).device
        self.mode = mode

        np.random.seed(random_seed)

        # 生成数据
        print(f"生成 {mode} 集数据 ({n_samples} 个样本)...")
        self.samples = self._generate_samples(n_samples)
        print(f"{mode} 集生成完成")

    def _generate_samples(self, n_samples):
        """生成样本：物理特征 + 属性标签"""
        samples = []

        for i in range(n_samples):
            # 1. 生成原始物理数据
            features, labels = self.physical_generator.generate_training_sample()

            # 2. 标准化物理特征
            features_scaled = self.scaler.transform(features.reshape(1, -1)).flatten()

            # 3. 通过物理层提取多尺度特征
            with torch.no_grad():
                x_tensor = torch.tensor(features_scaled, dtype=torch.float32).unsqueeze(0).to(self.device)
                multi_features = self.multi_scale_physical(x_tensor)
                multi_features = multi_features.squeeze(0).cpu().numpy()

            # 4. 生成中文描述和属性标签
            row = self.desc_generator.row_to_dataframe(features, labels)
            description = self.desc_generator.generate_full_description(row, sample_id=i + 1)
            attributes = self.desc_generator.extract_attributes(description)

            samples.append({
                'multi_features': multi_features,
                'attributes': attributes,
                'description': description
            })

            if (i + 1) % 500 == 0:
                print(f"  已生成 {i + 1}/{n_samples}")

        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        x = torch.tensor(sample['multi_features'], dtype=torch.float32)

        y = {}
        for attr, value in sample['attributes'].items():
            y[attr] = torch.tensor(value, dtype=torch.long)

        return x, y, sample['description']


# ==================== 4. 语言层模型 ====================

class LanguageLayer(nn.Module):
    """语言层：从物理层的多尺度特征预测语义属性"""

    def __init__(self, input_dim, attribute_dims, hidden_dims=[256, 128]):
        super().__init__()

        self.attribute_dims = attribute_dims

        # 共享特征提取层
        shared_layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            shared_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.3)
            ])
            prev_dim = hidden_dim

        self.shared = nn.Sequential(*shared_layers)

        # 每个属性的分类头
        self.classifiers = nn.ModuleDict({
            attr: nn.Linear(prev_dim, num_classes)
            for attr, num_classes in attribute_dims.items()
        })

    def forward(self, x):
        features = self.shared(x)
        return {
            attr: classifier(features)
            for attr, classifier in self.classifiers.items()
        }


# ==================== 5. 语言层训练器 ====================

class LanguageLayerTrainer:
    def __init__(self, model, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model.to(device)
        self.device = device

    def train(self, train_loader, val_loader, epochs=50, lr=0.001, save_path='language_layer.pth'):
        optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

        best_val_acc = 0

        print(f"\n开始训练语言层...")
        print(f"设备: {self.device}")
        print("-" * 50)

        for epoch in range(epochs):
            # 训练
            self.model.train()
            train_loss = 0
            train_correct = {attr: 0 for attr in self.model.attribute_dims}
            train_total = {attr: 0 for attr in self.model.attribute_dims}

            for batch_x, batch_y, _ in train_loader:
                batch_x = batch_x.to(self.device)

                optimizer.zero_grad()
                outputs = self.model(batch_x)

                loss = 0
                for attr, logits in outputs.items():
                    targets = batch_y[attr].to(self.device)
                    loss += nn.CrossEntropyLoss()(logits, targets)

                    _, pred = logits.max(1)
                    train_correct[attr] += (pred == targets).sum().item()
                    train_total[attr] += targets.size(0)

                loss.backward()
                optimizer.step()
                train_loss += loss.item()

            # 验证
            self.model.eval()
            val_loss = 0
            val_correct = {attr: 0 for attr in self.model.attribute_dims}
            val_total = {attr: 0 for attr in self.model.attribute_dims}

            with torch.no_grad():
                for batch_x, batch_y, _ in val_loader:
                    batch_x = batch_x.to(self.device)
                    outputs = self.model(batch_x)

                    for attr, logits in outputs.items():
                        targets = batch_y[attr].to(self.device)
                        val_loss += nn.CrossEntropyLoss()(logits, targets).item()

                        _, pred = logits.max(1)
                        val_correct[attr] += (pred == targets).sum().item()
                        val_total[attr] += targets.size(0)

            train_acc = {attr: 100 * train_correct[attr] / max(train_total[attr], 1) for attr in
                         self.model.attribute_dims}
            val_acc = {attr: 100 * val_correct[attr] / max(val_total[attr], 1) for attr in self.model.attribute_dims}

            scheduler.step(val_loss)

            if (epoch + 1) % 10 == 0:
                avg_train_acc = sum(train_acc.values()) / len(train_acc)
                avg_val_acc = sum(val_acc.values()) / len(val_acc)
                print(f"Epoch {epoch + 1}/{epochs} - 训练准确率: {avg_train_acc:.1f}% - 验证准确率: {avg_val_acc:.1f}%")

            avg_val_acc = sum(val_acc.values()) / len(val_acc)
            if avg_val_acc > best_val_acc:
                best_val_acc = avg_val_acc
                torch.save(self.model.state_dict(), save_path)

        print(f"\n训练完成！最佳验证准确率: {best_val_acc:.1f}%")
        return best_val_acc


# ==================== 6. 主程序 ====================

def main():
    print("=" * 60)
    print("完整流程：训练物理层 → 提取多尺度特征 → 训练语言层")
    print("=" * 60)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # ========== 阶段一：训练物理层 ==========
    print("\n【阶段一】训练物理层")
    print("-" * 40)

    # 生成训练物理层的数据
    print("生成物理层训练数据...")
    physical_train_data = []
    physical_gen = TrainingDataGenerator(dt=0.01, t_max=2.0)

    for i in range(5000):
        features, labels = physical_gen.generate_training_sample()
        physical_train_data.append((features, labels))

    # 标准化
    X = np.array([d[0] for d in physical_train_data])
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 训练物理层
    physical_model = PhysicalLayer(input_dim=25, hidden_dims=[256, 512, 256, 128], output_dim=9)
    physical_model.to(device)

    optimizer = optim.Adam(physical_model.parameters(), lr=0.001)
    criterion = nn.MSELoss()

    print("训练物理层（预测位置）...")
    for epoch in range(50):
        epoch_loss = 0
        for i in range(0, len(X_scaled), 64):
            batch_x = torch.tensor(X_scaled[i:i + 64], dtype=torch.float32).to(device)
            batch_y = torch.tensor(np.array([d[1] for d in physical_train_data[i:i + 64]]), dtype=torch.float32).to(
                device)

            optimizer.zero_grad()
            outputs = physical_model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch + 1}/50, Loss: {epoch_loss / len(X_scaled) * 64:.6f}")

    # 保存物理层和scaler
    torch.save(physical_model.state_dict(), 'physical_layer.pth')
    with open('scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    print("物理层训练完成，已保存")

    # ========== 阶段二：创建多尺度特征提取器 ==========
    print("\n【阶段二】创建多尺度特征提取器")
    print("-" * 40)

    physical_model.eval()
    multi_scale_physical = MultiScalePhysicalLayer(physical_model, extract_layers=[0, 1, 2])
    multi_scale_physical.to(device)

    # 测试多尺度特征维度
    test_x = torch.randn(1, 25).to(device)
    test_features = multi_scale_physical(test_x)
    feature_dim = test_features.shape[1]
    print(f"多尺度特征维度: {feature_dim}")

    # ========== 阶段三：训练语言层 ==========
    print("\n【阶段三】训练语言层")
    print("-" * 40)

    desc_gen = ExtendedDescriptionGenerator()

    train_dataset = LanguageLayerDataset(
        n_samples=2000,
        physical_generator=physical_gen,
        desc_generator=desc_gen,
        multi_scale_physical=multi_scale_physical,
        scaler=scaler,
        mode='train',
        random_seed=42
    )

    val_dataset = LanguageLayerDataset(
        n_samples=500,
        physical_generator=physical_gen,
        desc_generator=desc_gen,
        multi_scale_physical=multi_scale_physical,
        scaler=scaler,
        mode='val',
        random_seed=123
    )

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

    language_model = LanguageLayer(
        input_dim=feature_dim,
        attribute_dims={
            'mass_relation': 3,
            'energy_level': 3,
            'collision': 3,
            'motion_complexity': 3
        },
        hidden_dims=[256, 128]
    )

    trainer = LanguageLayerTrainer(language_model, device)
    trainer.train(train_loader, val_loader, epochs=30, save_path='language_layer.pth')

    # ========== 测试 ==========
    print("\n【测试】语言层推理")
    print("-" * 40)

    language_model.eval()
    test_sample = train_dataset[0]
    test_x = test_sample[0].unsqueeze(0).to(device)

    attr_names = {
        'mass_relation': ['质量相等', '质量略有差异', '一个球明显更大'],
        'energy_level': ['低能量', '中等能量', '高能量'],
        'collision': ['不太可能碰撞', '可能碰撞', '很可能碰撞'],
        'motion_complexity': ['简单运动', '中等复杂度', '复杂运动']
    }

    with torch.no_grad():
        predictions = language_model(test_x)

    print("语言层预测结果:")
    for attr, logits in predictions.items():
        pred_id = logits.argmax().item()
        print(f"  {attr}: {attr_names[attr][pred_id]}")

    print(f"\n原始描述: {test_sample[2][:300]}...")
    print("\n完成！")


if __name__ == "__main__":
    main()