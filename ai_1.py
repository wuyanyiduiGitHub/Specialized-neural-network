import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
import warnings
import os

warnings.filterwarnings('ignore')


class PhysicalToDescriptionDataset(Dataset):
    """物理特征 → 中文描述的配对数据集"""

    def __init__(self, physical_features, descriptions):
        """
        参数:
        physical_features: 多尺度物理特征 (n_samples, feature_dim)
        descriptions: 中文描述列表 (n_samples,)
        """
        self.physical_features = torch.tensor(physical_features, dtype=torch.float32)
        self.descriptions = descriptions

    def __len__(self):
        return len(self.physical_features)

    def __getitem__(self, idx):
        return self.physical_features[idx], self.descriptions[idx]


class SimpleLanguageLayer(nn.Module):
    """
    简化的语言层：将物理特征映射到语义标签

    输出可以是：
    1. 离散属性（分类）
    2. 描述向量（回归到描述空间）
    3. 直接生成文本（需要解码器）
    """

    def __init__(self, input_dim, num_classes, hidden_dims=[256, 128]):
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

        layers.append(nn.Linear(prev_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# 更实用的版本：多任务属性预测
class AttributePredictionLayer(nn.Module):
    """
    预测多个语义属性，而不是直接生成文本

    优点：
    - 输出是结构化的，易于评估
    - 每个属性都可以有明确的损失函数
    - 训练更稳定
    """

    def __init__(self, input_dim, attribute_dims):
        """
        参数:
        input_dim: 多尺度物理特征维度
        attribute_dims: {'mass_relation': 3, 'energy_level': 3, ...}
        """
        super().__init__()

        # 共享特征层
        self.shared = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
        )

        # 为每个属性创建独立的分类头
        self.classifiers = nn.ModuleDict({
            attr: nn.Linear(128, num_classes)
            for attr, num_classes in attribute_dims.items()
        })

    def forward(self, x):
        features = self.shared(x)
        return {
            attr: classifier(features)
            for attr, classifier in self.classifiers.items()
        }


class DescriptionAttributeExtractor:
    """
    从自然语言描述中提取结构化的属性标签

    这些标签可以作为监督信号，训练语言层理解物理概念的语义
    """

    def __init__(self):
        # 定义要提取的属性及其可能的值
        self.attributes = {
            'mass_relation': ['one_dominant', 'slightly_unequal', 'equal'],
            'energy_level': ['high_energy', 'medium_energy', 'low_energy'],
            'collision': ['likely_collisions', 'possible_collisions', 'unlikely_collisions'],
            'motion_complexity': ['complex', 'moderate', 'simple']
        }

        # 关键词映射
        self.keywords = {
            'mass_relation': {
                'one_dominant': ['质量大', '较重', '质量优势'],
                'slightly_unequal': ['质量略大', '稍重', '略有差异'],
                'equal': ['质量相等', '质量相同', '等质量']
            },
            'energy_level': {
                'high_energy': ['高速', '快速运动', '剧烈'],
                'medium_energy': ['中速', '中等速度'],
                'low_energy': ['低速', '几乎静止', '缓慢']
            },
            'collision': {
                'likely_collisions': ['可能发生碰撞', '碰撞预测', '将发生碰撞'],
                'possible_collisions': ['可能碰撞', '有机会碰撞'],
                'unlikely_collisions': ['不会发生碰撞', '无碰撞', '相距较远']
            },
            'motion_complexity': {
                'complex': ['分解为', '三个方向', '复杂'],
                'moderate': ['两个方向', '适中'],
                'simple': ['主要沿', '单一方向', '简单']
            }
        }

    def extract_from_description(self, description):
        """从描述文本中提取属性标签"""
        labels = {}

        for attr, values in self.attributes.items():
            for value in values:
                for keyword in self.keywords[attr][value]:
                    if keyword in description:
                        labels[attr] = value
                        break
                if attr in labels:
                    break
            if attr not in labels:
                labels[attr] = values[0]  # 默认值

        return labels

    def extract_batch(self, descriptions):
        """批量提取"""
        return [self.extract_from_description(desc) for desc in descriptions]


# 训练脚本
def train_language_layer():
    """训练语言层"""

    # 1. 从已生成的描述中提取属性标签
    # 使用你已有的 DescriptionAttributeExtractor
    #from speek import DataDescriptionGenerator

    attr_extractor = DescriptionAttributeExtractor()

    # 2. 准备数据
    # 假设已经提取好了多尺度物理特征和对应的描述
    physical_features = ...  # 从物理层提取
    descriptions = ...  # 从CSV/文本文件加载

    # 3. 从描述中提取属性标签
    attribute_labels = attr_extractor.extract_batch(descriptions)

    # 4. 编码标签为数字
    encoders = {}
    for attr in attr_extractor.attributes.keys():
        values = attr_extractor.attributes[attr]
        encoders[attr] = {v: i for i, v in enumerate(values)}

    # 5. 训练
    model = AttributePredictionLayer(
        input_dim=physical_features.shape[1],
        attribute_dims={attr: len(values) for attr, values in attr_extractor.attributes.items()}
    )

    # ... 训练循环


if __name__ == "__main__":
    train_language_layer()