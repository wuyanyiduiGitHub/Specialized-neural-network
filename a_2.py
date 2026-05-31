import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
import warnings
import os

warnings.filterwarnings('ignore')

# 导入你的模块
from point_phyfical import ThreeBallsSimulator, TrainingDataGenerator
from speek import DataDescriptionGenerator  # 你刚刚提供的描述生成器


# ==================== 1. 数据集：实时生成物理数据 + 描述 ====================

class PhysicalToDescriptionDataset(Dataset):
    """
    直接使用你的生成器，实时生成训练数据

    流程：
    1. 用 TrainingDataGenerator 生成一个物理样本（初始条件 + 结果）
    2. 用 DataDescriptionGenerator 将物理数据转换为中文描述
    3. 从描述中提取属性标签作为训练目标
    """

    def __init__(self, n_samples=10000, physical_generator=None, desc_generator=None,
                 mode='train', random_seed=42):
        """
        参数:
        n_samples: 生成的样本数量
        physical_generator: TrainingDataGenerator 实例
        desc_generator: DataDescriptionGenerator 实例
        mode: 'train', 'val', 'test'
        random_seed: 随机种子
        """
        self.physical_generator = physical_generator or TrainingDataGenerator(dt=0.01, t_max=2.0)
        self.desc_generator = desc_generator or DataDescriptionGenerator()
        self.n_samples = n_samples
        self.mode = mode

        # 设置不同的随机种子以区分训练/验证/测试集
        np.random.seed(random_seed)

        # 预生成所有物理数据和描述
        print(f"生成 {mode} 集数据 ({n_samples} 个样本)...")
        self.data = self._generate_all_samples()
        print(f"{mode} 集生成完成")

    def _generate_all_samples(self):
        """生成所有样本的物理数据和描述"""
        samples = []

        for i in range(self.n_samples):
            # 1. 使用你的物理生成器生成一个训练样本
            features, labels = self.physical_generator.generate_training_sample()

            # 2. 构建一个临时DataFrame行（方便描述生成器使用）
            row = self._features_to_dataframe_row(features, labels)

            # 3. 使用你的描述生成器生成中文描述
            description = self.desc_generator.generate_full_description(row, sample_id=i + 1)

            # 4. 从描述中提取属性标签
            attributes = self.desc_generator.extract_attributes(description)  # 需要添加这个方法

            samples.append({
                'physical_features': features,  # 原始物理特征（25维）
                'description': description,  # 完整的中文描述
                'attributes': attributes  # 结构化的属性标签
            })

            if (i + 1) % 1000 == 0:
                print(f"  已生成 {i + 1}/{self.n_samples}")

        return samples

    def _features_to_dataframe_row(self, features, labels):
        """将特征向量转换为DataFrame行格式，供描述生成器使用"""
        # 解析特征
        # 球1: 3位置 + 1质量 + 1半径 + 3速度 = 8维
        # 球2: 8维
        # 球3: 8维
        # 最后1维: 时间 t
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

        # 标签是最终位置
        for i in range(1, 4):
            row[f'x{i}_t'] = labels[(i - 1) * 3];
            row[f'y{i}_t'] = labels[(i - 1) * 3 + 1]
            row[f'z{i}_t'] = labels[(i - 1) * 3 + 2]

        return pd.Series(row)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]

        # 物理特征（输入）
        x = torch.tensor(sample['physical_features'], dtype=torch.float32)

        # 属性标签（输出）
        y = {}
        for attr, value in sample['attributes'].items():
            y[attr] = torch.tensor(value, dtype=torch.long)

        return x, y, sample['description']


# ==================== 2. 扩展描述生成器（添加属性提取） ====================

class ExtendedDescriptionGenerator(DataDescriptionGenerator):
    """
    扩展你的描述生成器，添加属性提取功能
    """

    def __init__(self):
        super().__init__()

        # 定义属性到数值的映射
        self.attribute_maps = {
            'mass_relation': {'equal': 0, 'slightly_unequal': 1, 'one_dominant': 2},
            'energy_level': {'low_energy': 0, 'medium_energy': 1, 'high_energy': 2},
            'collision': {'unlikely_collisions': 0, 'possible_collisions': 1, 'likely_collisions': 2},
            'motion_complexity': {'simple': 0, 'moderate': 1, 'complex': 2}
        }

        # 从描述中提取属性的关键词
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
        """
        从生成的描述中提取结构化属性标签

        参数:
        description: 完整的中文描述文本

        返回:
        dict: 属性名 -> 数值标签
        """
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
                # 默认值
                attributes[attr_name] = 0

        return attributes


# ==================== 3. 语言层模型 ====================

class LanguageLayer(nn.Module):
    """
    语言层：从物理特征预测语义属性
    """

    def __init__(self, input_dim=25, hidden_dims=[128, 64], attribute_dims=None):
        """
        参数:
        input_dim: 物理特征维度（25维）
        hidden_dims: 隐藏层维度
        attribute_dims: 每个属性的类别数 {'mass_relation': 3, 'energy_level': 3, ...}
        """
        super().__init__()

        self.attribute_dims = attribute_dims or {
            'mass_relation': 3,
            'energy_level': 3,
            'collision': 3,
            'motion_complexity': 3
        }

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

        # 为每个属性创建独立的分类头
        self.classifiers = nn.ModuleDict({
            attr: nn.Linear(prev_dim, num_classes)
            for attr, num_classes in self.attribute_dims.items()
        })

    def forward(self, x):
        features = self.shared(x)
        return {
            attr: classifier(features)
            for attr, classifier in self.classifiers.items()
        }


# ==================== 4. 语言层训练器 ====================

class LanguageLayerTrainer:
    """语言层训练器"""

    def __init__(self, model, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model.to(device)
        self.device = device

    def train_epoch(self, train_loader, optimizer):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        correct_counts = {attr: 0 for attr in self.model.attribute_dims}
        total_counts = {attr: 0 for attr in self.model.attribute_dims}

        for batch_x, batch_y, _ in train_loader:
            batch_x = batch_x.to(self.device)

            optimizer.zero_grad()
            outputs = self.model(batch_x)

            total_loss_batch = 0
            for attr, logits in outputs.items():
                targets = batch_y[attr].to(self.device)
                loss = nn.CrossEntropyLoss()(logits, targets)
                total_loss_batch += loss

                # 计算准确率
                _, predicted = logits.max(1)
                correct_counts[attr] += (predicted == targets).sum().item()
                total_counts[attr] += targets.size(0)

            total_loss_batch.backward()
            optimizer.step()
            total_loss += total_loss_batch.item()

        # 计算各属性准确率
        accuracies = {
            attr: 100.0 * correct_counts[attr] / max(total_counts[attr], 1)
            for attr in self.model.attribute_dims
        }

        return total_loss / len(train_loader), accuracies

    def train(self, train_loader, val_loader, epochs=50, lr=0.001, save_path='language_layer.pth'):
        """完整训练流程"""
        optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

        best_val_acc = 0

        print("\n开始训练语言层...")
        print(f"设备: {self.device}")
        print(f"训练批次数: {len(train_loader)}")
        print(f"验证批次数: {len(val_loader)}")
        print("-" * 50)

        for epoch in range(epochs):
            train_loss, train_acc = self.train_epoch(train_loader, optimizer)

            # 验证
            self.model.eval()
            val_loss, val_acc = self._validate(val_loader)

            scheduler.step(val_loss)

            if (epoch + 1) % 5 == 0:
                print(f"Epoch {epoch + 1}/{epochs} - "
                      f"损失: {train_loss:.4f} - "
                      f"训练准确率: {train_acc} - "
                      f"验证准确率: {val_acc}")

            avg_val_acc = sum(val_acc.values()) / len(val_acc)
            if avg_val_acc > best_val_acc:
                best_val_acc = avg_val_acc
                torch.save(self.model.state_dict(), save_path)

        print(f"\n训练完成！最佳验证准确率: {best_val_acc:.2f}%")
        return best_val_acc

    def _validate(self, val_loader):
        """验证"""
        self.model.eval()
        total_loss = 0
        correct_counts = {attr: 0 for attr in self.model.attribute_dims}
        total_counts = {attr: 0 for attr in self.model.attribute_dims}

        with torch.no_grad():
            for batch_x, batch_y, _ in val_loader:
                batch_x = batch_x.to(self.device)
                outputs = self.model(batch_x)

                for attr, logits in outputs.items():
                    targets = batch_y[attr].to(self.device)
                    loss = nn.CrossEntropyLoss()(logits, targets)
                    total_loss += loss.item()

                    _, predicted = logits.max(1)
                    correct_counts[attr] += (predicted == targets).sum().item()
                    total_counts[attr] += targets.size(0)

        accuracies = {
            attr: 100.0 * correct_counts[attr] / max(total_counts[attr], 1)
            for attr in self.model.attribute_dims
        }

        return total_loss / len(val_loader), accuracies


# ==================== 5. 主程序 ====================

def main():
    """主程序：直接用你的生成器生成数据并训练语言层"""

    print("=" * 60)
    print("语言层训练：直接从物理数据生成描述并学习")
    print("=" * 60)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")

    # 1. 创建生成器实例
    print("\n步骤1: 初始化数据生成器")
    print("-" * 40)

    physical_gen = TrainingDataGenerator(dt=0.01, t_max=2.0)
    desc_gen = ExtendedDescriptionGenerator()

    # 2. 创建训练集和验证集
    print("\n步骤2: 生成训练数据")
    print("-" * 40)

    train_dataset = PhysicalToDescriptionDataset(
        n_samples=5000,
        physical_generator=physical_gen,
        desc_generator=desc_gen,
        mode='train',
        random_seed=42
    )

    val_dataset = PhysicalToDescriptionDataset(
        n_samples=1000,
        physical_generator=physical_gen,
        desc_generator=desc_gen,
        mode='val',
        random_seed=123
    )

    # 3. 创建数据加载器
    batch_size = 64
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # 4. 创建语言层模型
    print("\n步骤3: 创建语言层模型")
    print("-" * 40)

    language_model = LanguageLayer(
        input_dim=25,
        hidden_dims=[128, 64],
        attribute_dims={
            'mass_relation': 3,
            'energy_level': 3,
            'collision': 3,
            'motion_complexity': 3
        }
    )

    print(language_model)

    # 5. 训练
    print("\n步骤4: 训练语言层")
    print("-" * 40)

    trainer = LanguageLayerTrainer(language_model, device)
    trainer.train(
        train_loader,
        val_loader,
        epochs=30,
        lr=0.001,
        save_path='language_layer.pth'
    )

    # 6. 测试推理
    print("\n步骤5: 测试语言层推理")
    print("-" * 40)

    language_model.eval()
    test_sample = train_dataset[0]
    test_x = test_sample[0].unsqueeze(0).to(device)

    with torch.no_grad():
        predictions = language_model(test_x)

    print("\n输入：物理特征（25维）")
    print(f"  前10维: {test_sample[0][:10].tolist()}")
    print("\n语言层预测结果：")

    attr_names = {
        'mass_relation': ['质量相等', '质量略有差异', '一个球明显更大'],
        'energy_level': ['低能量', '中等能量', '高能量'],
        'collision': ['不太可能碰撞', '可能碰撞', '很可能碰撞'],
        'motion_complexity': ['简单运动', '中等复杂度', '复杂运动']
    }

    for attr, logits in predictions.items():
        pred_id = logits.argmax().item()
        print(f"  {attr}: {attr_names[attr][pred_id]}")

    print(f"\n原始描述: {test_sample[2][:200]}...")


if __name__ == "__main__":
    main()