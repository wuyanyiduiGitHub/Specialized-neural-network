import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from itertools import combinations
import warnings

warnings.filterwarnings('ignore')


class ThreeBallsSimulator:
    """
    三维空间中三个弹性球体的动力学模拟器
    碰撞为完全弹性碰撞，忽略碰撞时间和形变
    """

    def __init__(self, dt=0.001, t_max=5.0):
        """
        参数:
        dt: 时间步长 (秒)
        t_max: 最大模拟时间 (秒)
        """
        self.dt = dt
        self.t_max = t_max
        self.G = 0  # 关闭引力，只考虑碰撞

    def check_collision(self, pos1, pos2, r1, r2):
        """检测两个球体是否碰撞"""
        distance = np.linalg.norm(pos1 - pos2)
        return distance <= (r1 + r2)

    def resolve_collision(self, m1, m2, v1, v2, pos1, pos2, r1, r2):
        """
        处理完全弹性碰撞（一维碰撞分解法）
        返回碰撞后的速度
        """
        # 计算相对位置和速度
        delta_pos = pos2 - pos1
        delta_v = v2 - v1
        dist = np.linalg.norm(delta_pos)

        if dist == 0:
            return v1, v2

        # 碰撞法线方向
        n = delta_pos / dist

        # 相对速度在法线方向的分量
        v_rel_n = np.dot(delta_v, n)

        # 如果正在远离，不处理
        if v_rel_n > 0:
            return v1, v2

        # 完全弹性碰撞的速度变化
        # 动量守恒 + 能量守恒
        v1_new = v1 + (2 * m2 / (m1 + m2)) * v_rel_n * n
        v2_new = v2 - (2 * m1 / (m1 + m2)) * v_rel_n * n

        return v1_new, v2_new

    def euler_step(self, positions, velocities, masses, radii):
        """欧拉方法积分一步"""
        new_positions = positions + velocities * self.dt

        # 检测并处理碰撞（迭代处理直到无碰撞）
        max_iter = 10
        for _ in range(max_iter):
            collisions_occurred = False

            # 检查所有球对
            for i, j in combinations(range(3), 2):
                if self.check_collision(new_positions[i], new_positions[j],
                                        radii[i], radii[j]):
                    collisions_occurred = True
                    # 计算碰撞时间（线性插值）
                    t_collision = self.get_collision_time(
                        positions[i], velocities[i],
                        positions[j], velocities[j],
                        radii[i], radii[j]
                    )

                    if t_collision > 0 and t_collision < self.dt:
                        # 推进到碰撞时刻
                        positions_at_collision = positions + velocities * t_collision

                        # 处理碰撞
                        v_i_new, v_j_new = self.resolve_collision(
                            masses[i], masses[j],
                            velocities[i], velocities[j],
                            positions_at_collision[i], positions_at_collision[j],
                            radii[i], radii[j]
                        )

                        # 更新速度
                        velocities[i] = v_i_new
                        velocities[j] = v_j_new

                        # 从碰撞时刻积分到dt
                        remaining_time = self.dt - t_collision
                        new_positions = positions_at_collision + velocities * remaining_time
                        positions = positions_at_collision
                    else:
                        # 如果无法精确计算碰撞时间，直接处理
                        v_i_new, v_j_new = self.resolve_collision(
                            masses[i], masses[j],
                            velocities[i], velocities[j],
                            new_positions[i], new_positions[j],
                            radii[i], radii[j]
                        )
                        velocities[i] = v_i_new
                        velocities[j] = v_j_new
                        new_positions = positions + velocities * self.dt

            if not collisions_occurred:
                break

        return new_positions, velocities

    def get_collision_time(self, pos1, v1, pos2, v2, r1, r2):
        """计算两个球体发生碰撞的时间（二次方程求解）"""
        delta_pos = pos2 - pos1
        delta_v = v2 - v1

        a = np.dot(delta_v, delta_v)
        b = 2 * np.dot(delta_pos, delta_v)
        c = np.dot(delta_pos, delta_pos) - (r1 + r2) ** 2

        discriminant = b ** 2 - 4 * a * c

        if discriminant < 0 or a == 0:
            return -1

        sqrt_disc = np.sqrt(discriminant)
        t1 = (-b - sqrt_disc) / (2 * a)
        t2 = (-b + sqrt_disc) / (2 * a)

        # 返回最小的正解
        positive_times = [t for t in [t1, t2] if t > 0]
        if positive_times:
            return min(positive_times)
        return -1

    def simulate_trajectory(self, initial_positions, initial_velocities,
                            masses, radii, t_eval=None):
        """
        模拟运动轨迹

        参数:
        initial_positions: (3, 3) 数组，每个球的初始位置 (x,y,z)
        initial_velocities: (3, 3) 数组，每个球的初始速度
        masses: (3,) 数组，每个球的质量
        radii: (3,) 数组，每个球的半径
        t_eval: 需要输出的时间点数组，如果为None则均匀采样

        返回:
        trajectories: (N_t, 3, 3) 时间序列的位置
        velocities_seq: (N_t, 3, 3) 时间序列的速度
        times: (N_t,) 时间点
        """
        if t_eval is None:
            n_steps = int(self.t_max / self.dt) + 1
            t_eval = np.linspace(0, self.t_max, n_steps)

        trajectories = []
        velocities_seq = []

        pos = initial_positions.copy()
        vel = initial_velocities.copy()
        current_time = 0

        for target_time in t_eval:
            # 积分到目标时间
            while current_time < target_time - 1e-10:
                dt_step = min(self.dt, target_time - current_time)
                pos, vel = self.euler_step(pos, vel, masses, radii)
                current_time += dt_step

            trajectories.append(pos.copy())
            velocities_seq.append(vel.copy())

        return np.array(trajectories), np.array(velocities_seq), t_eval


class TrainingDataGenerator:
    """训练数据集生成器"""

    def __init__(self, dt=0.01, t_max=2.0, random_seed=42):
        """
        参数:
        dt: 模拟时间步长
        t_max: 每个轨迹的持续时间
        random_seed: 随机种子
        """
        self.dt = dt
        self.t_max = t_max
        self.simulator = ThreeBallsSimulator(dt=dt, t_max=t_max)
        np.random.seed(random_seed)

        # 模拟空间边界（为了生成合理的初始条件）
        self.space_bounds = [-5, 5]  # x,y,z 的范围

    def generate_random_initial_conditions(self, min_radius=0.2, max_radius=0.8,
                                           min_mass=0.5, max_mass=2.0,
                                           min_speed=0, max_speed=3.0):
        """
        生成随机的初始条件

        返回:
        positions: (3, 3) 初始位置
        velocities: (3, 3) 初始速度
        masses: (3,) 质量
        radii: (3,) 半径
        """
        # 确保球体不重叠且不超出边界
        max_attempts = 1000
        for _ in range(max_attempts):
            # 随机生成半径和质量
            radii = np.random.uniform(min_radius, max_radius, 3)
            masses = np.random.uniform(min_mass, max_mass, 3)

            # 随机生成位置（确保不重叠）
            positions = []
            for i in range(3):
                while True:
                    pos = np.random.uniform(self.space_bounds[0] + radii[i],
                                            self.space_bounds[1] - radii[i], 3)
                    overlap = False
                    for j, p_exist in enumerate(positions):
                        if np.linalg.norm(pos - p_exist) < (radii[i] + radii[j] + 0.1):
                            overlap = True
                            break
                    if not overlap:
                        positions.append(pos)
                        break

            # 随机生成速度
            speeds = np.random.uniform(min_speed, max_speed, 3)
            directions = np.random.randn(3, 3)
            directions = directions / np.linalg.norm(directions, axis=1, keepdims=True)
            velocities = speeds[:, np.newaxis] * directions

            # 检查初始是否碰撞
            positions_array = np.array(positions)
            for i, j in combinations(range(3), 2):
                dist = np.linalg.norm(positions_array[i] - positions_array[j])
                if dist < (radii[i] + radii[j]):
                    continue  # 重新生成

            return positions_array, velocities, masses, radii

        raise RuntimeError("无法生成非重叠的初始位置")

    def generate_training_sample(self, t_offset=0.5):
        """
        生成一个训练样本

        输出特征:
        - 球1的初始位置 (x1,y1,z1)
        - 球1的质量 m1
        - 球1的半径 r1
        - 球1的初始速度 (vx1,vy1,vz1)
        - 球2的初始位置 (x2,y2,z2)
        - 球2的质量 m2
        - 球2的半径 r2
        - 球2的初始速度 (vx2,vy2,vz2)
        - 球3的初始位置 (x3,y3,z3)
        - 球3的质量 m3
        - 球3的半径 r3
        - 球3的初始速度 (vx3,vy3,vz3)
        - 时间 t

        输出标签:
        - 球1的位置 (x1,y1,z1)
        - 球2的位置 (x2,y2,z2)
        - 球3的位置 (x3,y3,z3)
        """
        # 生成随机的初始条件
        pos0, vel0, masses, radii = self.generate_random_initial_conditions()

        # 随机选择时间点（避免只在起始点）
        t = np.random.uniform(0, self.t_max - t_offset)

        # 模拟到时间 t
        n_steps = int(t / self.dt) + 1
        t_eval = np.array([0, t])
        trajectories, _, _ = self.simulator.simulate_trajectory(
            pos0, vel0, masses, radii, t_eval
        )

        # 构造特征向量
        features = []
        # 每个球的初始状态 + 物理属性
        for i in range(3):
            features.extend(pos0[i])  # 初始位置
            features.extend([masses[i]])  # 质量
            features.extend([radii[i]])  # 半径
            features.extend(vel0[i])  # 初始速度

        features.append(t)  # 时间

        # 标签：最终位置
        labels = []
        for i in range(3):
            labels.extend(trajectories[1][i])  # t时刻的位置

        return np.array(features), np.array(labels)

    def generate_dataset(self, n_samples=10000, output_file='three_balls_dataset.csv'):
        """
        生成完整数据集

        参数:
        n_samples: 样本数量
        output_file: 输出CSV文件路径
        """
        feature_names = []
        label_names = []

        # 特征名称
        for i in range(1, 4):
            feature_names.extend([f'x{i}_0', f'y{i}_0', f'z{i}_0'])
            feature_names.append(f'm{i}')
            feature_names.append(f'r{i}')
            feature_names.extend([f'vx{i}_0', f'vy{i}_0', f'vz{i}_0'])
        feature_names.append('t')

        # 标签名称
        for i in range(1, 4):
            label_names.extend([f'x{i}_t', f'y{i}_t', f'z{i}_t'])

        # 生成数据
        data = []
        print(f"生成 {n_samples} 个训练样本...")

        for i in range(n_samples):
            if (i + 1) % 1000 == 0:
                print(f"  已生成 {i + 1}/{n_samples} 样本")

            features, labels = self.generate_training_sample()
            data.append(np.concatenate([features, labels]))

        # 保存到CSV
        column_names = feature_names + label_names
        df = pd.DataFrame(data, columns=column_names)
        df.to_csv(output_file, index=False)

        print(f"\n数据集已保存到 {output_file}")
        print(f"特征维度: {len(feature_names)}")
        print(f"标签维度: {len(label_names)}")

        # 打印统计信息
        print("\n数据集统计:")
        print(f"  样本数: {n_samples}")
        print(f"  时间范围: {df['t'].min():.3f} - {df['t'].max():.3f}")
        print(f"  位置范围: x: {df[[f'x{i}_t' for i in range(1, 4)]].min().min():.2f} - "
              f"{df[[f'x{i}_t' for i in range(1, 4)]].max().max():.2f}")

        return df


def generate_training_data_batch(n_samples=10000, output_prefix='three_balls'):
    """
    批量生成多个数据集（训练集、验证集、测试集）
    """
    # 生成训练集
    train_gen = TrainingDataGenerator(dt=0.01, t_max=2.0, random_seed=42)
    train_df = train_gen.generate_dataset(
        n_samples=int(n_samples * 0.7),
        output_file=f'{output_prefix}_train.csv'
    )

    # 生成验证集
    val_gen = TrainingDataGenerator(dt=0.01, t_max=2.0, random_seed=123)
    val_df = val_gen.generate_dataset(
        n_samples=int(n_samples * 0.15),
        output_file=f'{output_prefix}_val.csv'
    )

    # 生成测试集
    test_gen = TrainingDataGenerator(dt=0.01, t_max=2.0, random_seed=456)
    test_df = test_gen.generate_dataset(
        n_samples=int(n_samples * 0.15),
        output_file=f'{output_prefix}_test.csv'
    )

    return train_df, val_df, test_df


if __name__ == "__main__":
    # 示例1: 模拟一个特定的轨迹并可视化
    print("=" * 50)
    print("示例1: 模拟单个轨迹")
    print("=" * 50)

    sim = ThreeBallsSimulator(dt=0.01, t_max=3.0)

    # 定义三个球（例如：一大两小）
    positions = np.array([
        [0.0, 0.0, 0.0],  # 球1
        [2.0, 0.0, 0.0],  # 球2
        [0.0, 2.0, 0.0]  # 球3
    ])

    velocities = np.array([
        [1.0, 0.0, 0.0],  # 球1向右
        [-0.5, 0.0, 0.0],  # 球2向左
        [0.0, -0.8, 0.0]  # 球3向下
    ])

    masses = np.array([2.0, 1.0, 1.0])  # 球1更重
    radii = np.array([0.5, 0.4, 0.4])

    t_eval = np.linspace(0, 3.0, 301)
    traj, vel_seq, times = sim.simulate_trajectory(positions, velocities, masses, radii, t_eval)

    print("模拟完成!")
    print(f"轨迹形状: {traj.shape}")  # (时间步, 球数, 3)

    # 示例2: 生成训练数据集
    print("\n" + "=" * 50)
    print("示例2: 生成训练数据集")
    print("=" * 50)

    generator = TrainingDataGenerator(dt=0.01, t_max=2.0)

    # 生成一个小型数据集演示
    df = generator.generate_dataset(n_samples=100, output_file='three_balls_demo.csv')

    print("\n前5行数据预览:")
    print(df.head())

    print("\n数据列名:")
    print(list(df.columns))

    # 可选: 批量生成完整数据集
    # train, val, test = generate_training_data_batch(n_samples=10000)