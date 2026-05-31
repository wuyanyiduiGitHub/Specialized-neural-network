import numpy as np
import pandas as pd
from itertools import combinations
from point_phyfical import ThreeBallsSimulator,TrainingDataGenerator

class DataDescriptionGenerator:
    """将物理模拟数据转换为自然语言描述"""

    def __init__(self):
        self.direction_words = {
            'x': ['东', '右', '正X方向'],
            '-x': ['西', '左', '负X方向'],
            'y': ['北', '上', '正Y方向'],
            '-y': ['南', '下', '负Y方向'],
            'z': ['前', '外', '正Z方向'],
            '-z': ['后', '内', '负Z方向']
        }

    def describe_initial_state(self, row, sample_id=None):
        """描述系统的初始状态"""
        # 提取数据
        balls = []
        for i in range(1, 4):
            ball = {
                'id': i,
                'pos': (row[f'x{i}_0'], row[f'y{i}_0'], row[f'z{i}_0']),
                'mass': row[f'm{i}'],
                'radius': row[f'r{i}'],
                'vel': (row[f'vx{i}_0'], row[f'vy{i}_0'], row[f'vz{i}_0'])
            }
            balls.append(ball)

        t = row['t']

        # 构建描述
        description = []

        if sample_id is not None:
            description.append(f"【样本 {sample_id}】")

        # 描述初始配置
        description.append(f"\n初始时刻 (t=0)：")
        for ball in balls:
            vel_magnitude = np.linalg.norm(ball['vel'])
            vel_desc = self._describe_velocity(ball['vel'], vel_magnitude)

            description.append(
                f"  球{ball['id']}：质量 {ball['mass']:.2f}，半径 {ball['radius']:.2f}，"
                f"位于 ({ball['pos'][0]:.2f}, {ball['pos'][1]:.2f}, {ball['pos'][2]:.2f})，"
                f"初始速度 {vel_desc}"
            )

        # 描述球间关系
        description.append("\n初始球间关系：")
        for i, j in combinations(range(3), 2):
            ball_i = balls[i]
            ball_j = balls[j]
            distance = np.linalg.norm(np.array(ball_i['pos']) - np.array(ball_j['pos']))
            min_distance = ball_i['radius'] + ball_j['radius']
            gap = distance - min_distance

            if gap < 0.05:
                description.append(f"  球{ball_i['id']}和球{ball_j['id']}几乎接触（间距 {gap:.3f}）")
            elif gap < 0.3:
                description.append(f"  球{ball_i['id']}和球{ball_j['id']}距离较近（间距 {gap:.3f}）")
            else:
                description.append(f"  球{ball_i['id']}和球{ball_j['id']}相距较远（间距 {gap:.3f}）")

        description.append(f"\n模拟时间跨度：{t:.3f} 秒")

        return '\n'.join(description)

    def _describe_velocity(self, vel, magnitude):
        """描述速度向量"""
        if magnitude < 0.1:
            return "几乎静止"

        # 确定主要方向
        abs_vel = np.abs(vel)
        main_axis = np.argmax(abs_vel)
        main_dir = np.sign(vel[main_axis])

        axis_names = ['X', 'Y', 'Z']
        dir_names = {1: '正', -1: '负'}

        # 计算速度分解
        components = []
        for i, (v, axis) in enumerate(zip(vel, axis_names)):
            if abs(v) > magnitude * 0.3:  # 显著的分解
                dir_name = '正' if v > 0 else '负'
                components.append(f"{dir_name}{axis}方向 {abs(v):.2f}")

        if len(components) == 1:
            return f"主要沿{components[0]}，速率 {magnitude:.2f}"
        elif len(components) == 2:
            return f"速度分解为 {components[0]} 和 {components[1]}，合速率 {magnitude:.2f}"
        else:
            return f"速度分解为 {components[0]}、{components[1]} 和 {components[2]}，合速率 {magnitude:.2f}"

    def predict_collision_order(self, row):
        """预测碰撞发生的顺序（基于初始状态）"""
        balls = []
        for i in range(1, 4):
            ball = {
                'id': i,
                'pos': np.array([row[f'x{i}_0'], row[f'y{i}_0'], row[f'z{i}_0']]),
                'vel': np.array([row[f'vx{i}_0'], row[f'vy{i}_0'], row[f'vz{i}_0']]),
                'radius': row[f'r{i}'],
                'mass': row[f'm{i}']
            }
            balls.append(ball)

        # 估算每对球的碰撞时间
        collisions = []
        for i, j in combinations(range(3), 2):
            b1, b2 = balls[i], balls[j]
            delta_pos = b2['pos'] - b1['pos']
            delta_vel = b2['vel'] - b1['vel']

            a = np.dot(delta_vel, delta_vel)
            b = 2 * np.dot(delta_pos, delta_vel)
            c = np.dot(delta_pos, delta_pos) - (b1['radius'] + b2['radius']) ** 2

            if a > 0:
                discriminant = b ** 2 - 4 * a * c
                if discriminant >= 0:
                    t_collision = (-b - np.sqrt(discriminant)) / (2 * a)
                    if t_collision > 0 and t_collision < 5:
                        collisions.append((t_collision, b1['id'], b2['id'], b1['mass'], b2['mass']))

        if not collisions:
            return "预测：模拟时间内不会发生碰撞"

        collisions.sort(key=lambda x: x[0])
        desc = ["碰撞预测（基于初始速度，忽略后续碰撞影响）："]
        for t, id1, id2, m1, m2 in collisions[:3]:
            desc.append(f"  {t:.3f}秒时，球{id1}（质量{m1:.2f}）与球{id2}（质量{m2:.2f}）可能发生碰撞")

        return '\n'.join(desc)

    def describe_final_state(self, row):
        """描述最终状态"""
        description = [f"\n在 t={row['t']:.3f} 秒时："]

        for i in range(1, 4):
            x, y, z = row[f'x{i}_t'], row[f'y{i}_t'], row[f'z{i}_t']
            description.append(f"  球{i} 位于 ({x:.2f}, {y:.2f}, {z:.2f})")

        # 计算最终球间距离
        positions = [np.array([row[f'x{i}_t'], row[f'y{i}_t'], row[f'z{i}_t']]) for i in range(1, 4)]
        distances = []
        for i, j in combinations(range(3), 2):
            dist = np.linalg.norm(positions[i] - positions[j])
            distances.append(dist)

        description.append("\n最终球间距离：")
        for idx, ((i, j), dist) in enumerate(zip(combinations(range(1, 4), 2), distances)):
            description.append(f"  球{i}和球{j} 距离 {dist:.3f}")

            # 判断是否发生碰撞
            radii_sum = row[f'r{i}'] + row[f'r{j}']
            if dist <= radii_sum + 0.05:
                description.append(f"    ⚠️ 正在接触或刚分离")

        return '\n'.join(description)

    def generate_full_description(self, row, sample_id=None):
        """生成完整的自然语言描述"""
        desc_parts = []

        # 初始状态
        desc_parts.append(self.describe_initial_state(row, sample_id))

        # 碰撞预测
        desc_parts.append("\n" + "=" * 50)
        desc_parts.append(self.predict_collision_order(row))

        # 最终状态
        desc_parts.append("\n" + "=" * 50)
        desc_parts.append(self.describe_final_state(row))

        return '\n'.join(desc_parts)

    def describe_dataset_statistics(self, df):
        """描述整个数据集的统计特征"""
        stats = []
        stats.append("=" * 60)
        stats.append("数据集统计描述")
        stats.append("=" * 60)

        stats.append(f"\n总样本数：{len(df)}")
        stats.append(f"时间范围：{df['t'].min():.3f} 至 {df['t'].max():.3f} 秒")

        # 质量分布
        stats.append(f"\n质量分布：")
        for i in range(1, 4):
            m_col = f'm{i}'
            stats.append(f"  球{i}: {df[m_col].min():.2f} - {df[m_col].max():.2f} "
                         f"(平均 {df[m_col].mean():.2f})")

        # 半径分布
        stats.append(f"\n半径分布：")
        for i in range(1, 4):
            r_col = f'r{i}'
            stats.append(f"  球{i}: {df[r_col].min():.2f} - {df[r_col].max():.2f} "
                         f"(平均 {df[r_col].mean():.2f})")

        # 速度分布
        stats.append(f"\n初始速度统计：")
        all_speeds = []
        for i in range(1, 4):
            vx, vy, vz = df[f'vx{i}_0'], df[f'vy{i}_0'], df[f'vz{i}_0']
            speeds = np.sqrt(vx ** 2 + vy ** 2 + vz ** 2)
            all_speeds.extend(speeds)
            stats.append(f"  球{i}: 平均速率 {speeds.mean():.2f}, "
                         f"最大速率 {speeds.max():.2f}")

        # 位移统计
        stats.append(f"\n位移统计（模拟时间内）：")
        for i in range(1, 4):
            dx = df[f'x{i}_t'] - df[f'x{i}_0']
            dy = df[f'y{i}_t'] - df[f'y{i}_0']
            dz = df[f'z{i}_t'] - df[f'z{i}_0']
            displacements = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)
            stats.append(f"  球{i}: 平均位移 {displacements.mean():.2f}, "
                         f"最大位移 {displacements.max():.2f}")

        return '\n'.join(stats)

    def export_descriptions_to_file(self, df, output_file='data_descriptions.txt',
                                    max_samples=10):
        """将数据描述导出到文件"""
        with open(output_file, 'w', encoding='utf-8') as f:
            # 写入统计信息
            f.write(self.describe_dataset_statistics(df))
            f.write("\n\n")
            f.write("=" * 60)
            f.write("\n单个样本详细描述（前{}个）\n".format(min(max_samples, len(df))))
            f.write("=" * 60)

            # 写入样本描述
            for idx, (_, row) in enumerate(df.head(max_samples).iterrows()):
                f.write("\n\n")
                f.write(self.generate_full_description(row, sample_id=idx + 1))
                f.write("\n" + "-" * 60)

        print(f"自然语言描述已保存到 {output_file}")


# 使用示例
def demonstrate_data_description(csv_file='three_balls_demo.csv',out_csv_file='three_balls_descriptions.txt'):
    """演示如何使用数据描述生成器"""

    # 读取已生成的数据集
    try:
        df = pd.read_csv(csv_file)
        print("成功加载数据集")
    except FileNotFoundError:
        print("未找到数据文件，先生成演示数据...")
        from point_phyfical import TrainingDataGenerator
        generator = TrainingDataGenerator(dt=0.01, t_max=2.0)
        df = generator.generate_dataset(n_samples=20, output_file=csv_file)

    # 创建描述生成器
    desc_gen = DataDescriptionGenerator()

    # 1. 输出数据集统计信息
    print(desc_gen.describe_dataset_statistics(df))

    # 2. 展示单个样本的详细描述
    print("\n\n" + "=" * 60)
    print("单个样本详细描述示例")
    print("=" * 60)

    first_sample = df.iloc[0]
    print(desc_gen.generate_full_description(first_sample, sample_id=1))

    # 3. 导出所有描述到文件
    desc_gen.export_descriptions_to_file(df, out_csv_file, max_samples=5)

    # 4. 可选：对比几个不同场景的描述
    print("\n\n" + "=" * 60)
    print("不同场景对比（前3个样本）")
    print("=" * 60)

    for idx in range(min(3, len(df))):
        print(f"\n场景 {idx + 1}:")
        print("初始配置摘要：")
        row = df.iloc[idx]
        for i in range(1, 4):
            vel_mag = np.sqrt(row[f'vx{i}_0'] ** 2 + row[f'vy{i}_0'] ** 2 + row[f'vz{i}_0'] ** 2)
            print(f"  球{i}: 质量{row[f'm{i}']:.2f}, 半径{row[f'r{i}']:.2f}, "
                  f"速率{vel_mag:.2f}, 位置({row[f'x{i}_0']:.1f},{row[f'y{i}_0']:.1f})")
        print(f"  模拟时长: {row['t']:.3f}秒")
        print(f"  最终球1位置: ({row['x1_t']:.2f}, {row['y1_t']:.2f})")
        print("-" * 40)


if __name__ == "__main__":
    demonstrate_data_description()