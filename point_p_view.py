import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.animation import FuncAnimation
from scipy.spatial.distance import pdist, squareform
from itertools import combinations
import warnings
from point_phyfical import ThreeBallsSimulator,TrainingDataGenerator
warnings.filterwarnings('ignore')


class ThreeBallsVisualizer:
    """三维三球模拟可视化器"""

    def __init__(self, simulator=None):
        """
        参数:
        simulator: ThreeBallsSimulator实例，如果不提供则创建默认实例
        """
        if simulator is None:
            self.simulator = ThreeBallsSimulator(dt=0.01, t_max=5.0)
        else:
            self.simulator = simulator

    def plot_trajectory_3d(self, trajectories, radii, title="3D轨迹",
                           save_path=None, show_animation=False):
        """
        绘制3D轨迹图

        参数:
        trajectories: (n_timesteps, 3, 3) 时间序列的位置
        radii: (3,) 球的半径
        title: 图表标题
        save_path: 保存路径，如果为None则不保存
        show_animation: 是否显示动画
        """
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')

        colors = ['red', 'green', 'blue']
        labels = ['Ball 1', 'Ball 2', 'Ball 3']

        # 绘制轨迹
        for i in range(3):
            traj_i = trajectories[:, i, :]  # (n_timesteps, 3)
            ax.plot(traj_i[:, 0], traj_i[:, 1], traj_i[:, 2],
                    color=colors[i], linewidth=2, label=labels[i], alpha=0.7)

            # 标记起点和终点
            ax.scatter(traj_i[0, 0], traj_i[0, 1], traj_i[0, 2],
                       color=colors[i], s=100, marker='o', edgecolors='black')
            ax.scatter(traj_i[-1, 0], traj_i[-1, 1], traj_i[-1, 2],
                       color=colors[i], s=100, marker='s', edgecolors='black')

        # 设置坐标轴
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        ax.set_title(title)
        ax.legend()

        # 设置等比例坐标轴
        all_positions = trajectories.reshape(-1, 3)
        max_range = np.max(np.abs(all_positions)) * 1.2
        ax.set_xlim([-max_range, max_range])
        ax.set_ylim([-max_range, max_range])
        ax.set_zlim([-max_range, max_range])

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()

        if show_animation:
            self.animate_trajectory(trajectories, radii)

    def animate_trajectory(self, trajectories, radii, interval=50, save_path=None):
        """
        创建3D动画

        参数:
        trajectories: (n_timesteps, 3, 3) 时间序列的位置
        radii: (3,) 球的半径
        interval: 帧间隔(ms)
        save_path: 保存动画路径（需要ffmpeg）
        """
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')

        colors = ['red', 'green', 'blue']
        labels = ['Ball 1', 'Ball 2', 'Ball 3']

        # 创建球体艺术家对象
        spheres = []
        for i in range(3):
            sphere = self._create_sphere_mesh(0, 0, 0, radii[i], colors[i], alpha=0.6)
            spheres.append(ax.add_collection3d(sphere))

        # 创建轨迹线
        traj_lines = []
        for i in range(3):
            line, = ax.plot([], [], [], color=colors[i], linewidth=2,
                            label=labels[i], alpha=0.5)
            traj_lines.append(line)

        # 设置坐标轴
        all_positions = trajectories.reshape(-1, 3)
        max_range = np.max(np.abs(all_positions)) * 1.2
        ax.set_xlim([-max_range, max_range])
        ax.set_ylim([-max_range, max_range])
        ax.set_zlim([-max_range, max_range])
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        ax.set_title('Three Balls Collision Simulation')
        ax.legend()

        # 初始化函数
        def init():
            for sphere in spheres:
                sphere.remove()
            for line in traj_lines:
                line.set_data([], [])
                line.set_3d_properties([])
            return spheres + traj_lines

        # 动画更新函数
        def update(frame):
            # 更新球体位置
            for i, sphere in enumerate(spheres):
                sphere.remove()
                new_sphere = self._create_sphere_mesh(
                    trajectories[frame, i, 0],
                    trajectories[frame, i, 1],
                    trajectories[frame, i, 2],
                    radii[i], colors[i], alpha=0.6
                )
                spheres[i] = ax.add_collection3d(new_sphere)

            # 更新轨迹线
            for i, line in enumerate(traj_lines):
                traj_x = trajectories[:frame + 1, i, 0]
                traj_y = trajectories[:frame + 1, i, 1]
                traj_z = trajectories[:frame + 1, i, 2]
                line.set_data(traj_x, traj_y)
                line.set_3d_properties(traj_z)

            return spheres + traj_lines

        # 创建动画
        anim = FuncAnimation(fig, update, frames=len(trajectories),
                             init_func=init, interval=interval, blit=False)

        plt.show()

        if save_path:
            anim.save(save_path, writer='ffmpeg', fps=20, dpi=100)
            print(f"动画已保存到 {save_path}")

        return anim

    def _create_sphere_mesh(self, x, y, z, radius, color, alpha=0.6):
        """创建球体网格用于3D可视化"""
        u = np.linspace(0, 2 * np.pi, 20)
        v = np.linspace(0, np.pi, 20)

        sphere_x = radius * np.outer(np.cos(u), np.sin(v)) + x
        sphere_y = radius * np.outer(np.sin(u), np.sin(v)) + y
        sphere_z = radius * np.outer(np.ones(np.size(u)), np.cos(v)) + z

        return Poly3DCollection([], alpha=alpha, facecolor=color)

    def plot_distance_matrix(self, trajectories, radii, save_path=None):
        """
        绘制球心之间距离随时间变化图

        参数:
        trajectories: (n_timesteps, 3, 3) 时间序列的位置
        radii: (3,) 球的半径
        save_path: 保存路径
        """
        n_timesteps = len(trajectories)
        distances = np.zeros((n_timesteps, 3))

        for t in range(n_timesteps):
            pos_t = trajectories[t]
            distances[t, 0] = np.linalg.norm(pos_t[0] - pos_t[1])
            distances[t, 1] = np.linalg.norm(pos_t[0] - pos_t[2])
            distances[t, 2] = np.linalg.norm(pos_t[1] - pos_t[2])

        fig, axes = plt.subplots(3, 1, figsize=(10, 8))
        pairs = ['(1,2)', '(1,3)', '(2,3)']
        colors = ['red', 'green', 'blue']

        for i, (ax, pair, color) in enumerate(zip(axes, pairs, colors)):
            ax.plot(distances[:, i], color=color, linewidth=2)
            ax.axhline(y=radii[0] + radii[1] if i == 0 else
            radii[0] + radii[2] if i == 1 else
            radii[1] + radii[2],
                       color='black', linestyle='--', label='碰撞阈值')
            ax.set_xlabel('时间步')
            ax.set_ylabel('距离 (m)')
            ax.set_title(f'球{pair}之间的距离')
            ax.legend()
            ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()

    def plot_energy_conservation(self, trajectories, velocities, masses,
                                 radii, save_path=None):
        """
        检查能量守恒

        参数:
        trajectories: (n_timesteps, 3, 3) 时间序列的位置
        velocities: (n_timesteps, 3, 3) 时间序列的速度
        masses: (3,) 球的质量
        radii: (3,) 球的半径
        save_path: 保存路径
        """
        n_timesteps = len(trajectories)
        kinetic_energy = np.zeros(n_timesteps)
        potential_energy = np.zeros(n_timesteps)

        # 注意：这里简化处理，没有势能（由于G=0），所以只计算动能
        for t in range(n_timesteps):
            v_t = velocities[t]
            kinetic_energy[t] = 0.5 * np.sum(masses[:, np.newaxis] * v_t ** 2)

        fig, axes = plt.subplots(2, 1, figsize=(10, 8))

        # 动能图
        axes[0].plot(kinetic_energy, 'b-', linewidth=2)
        axes[0].set_xlabel('时间步')
        axes[0].set_ylabel('动能 (J)')
        axes[0].set_title('系统动能随时间变化')
        axes[0].grid(True, alpha=0.3)

        # 能量变化百分比
        energy_change = np.abs((kinetic_energy - kinetic_energy[0]) / kinetic_energy[0]) * 100
        axes[1].plot(energy_change, 'r-', linewidth=2)
        axes[1].set_xlabel('时间步')
        axes[1].set_ylabel('能量变化 (%)')
        axes[1].set_title('能量守恒误差')
        axes[1].grid(True, alpha=0.3)
        axes[1].axhline(y=1, color='black', linestyle='--', label='1% 误差线')
        axes[1].legend()

        print(f"能量守恒检查:")
        print(f"  初始动能: {kinetic_energy[0]:.4f} J")
        print(f"  最终动能: {kinetic_energy[-1]:.4f} J")
        print(f"  相对误差: {energy_change[-1]:.4f}%")

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()

    def plot_momentum_conservation(self, velocities, masses, save_path=None):
        """
        检查动量守恒

        参数:
        velocities: (n_timesteps, 3, 3) 时间序列的速度
        masses: (3,) 球的质量
        save_path: 保存路径
        """
        n_timesteps = len(velocities)
        total_momentum = np.zeros((n_timesteps, 3))

        for t in range(n_timesteps):
            v_t = velocities[t]
            total_momentum[t] = np.sum(masses[:, np.newaxis] * v_t, axis=0)

        fig, axes = plt.subplots(3, 1, figsize=(10, 8))
        components = ['X', 'Y', 'Z']
        colors = ['red', 'green', 'blue']

        for i, (ax, comp, color) in enumerate(zip(axes, components, colors)):
            ax.plot(total_momentum[:, i], color=color, linewidth=2)
            ax.axhline(y=total_momentum[0, i], color='black',
                       linestyle='--', label=f'初始值: {total_momentum[0, i]:.3f}')
            ax.set_xlabel('时间步')
            ax.set_ylabel(f'动量 ({comp}分量)')
            ax.set_title(f'{comp}方向动量守恒')
            ax.legend()
            ax.grid(True, alpha=0.3)

            # 显示变化
            change = np.abs(total_momentum[:, i] - total_momentum[0, i])
            print(f"{comp}方向动量变化: max = {np.max(change):.6f}, "
                  f"mean = {np.mean(change):.6f}")

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()


class TrainingDataVisualizer:
    """训练数据集可视化器"""

    def __init__(self, dataframe):
        """
        参数:
        dataframe: 包含训练数据的DataFrame
        """
        self.df = dataframe

    def plot_feature_distribution(self, features=None, save_path=None):
        """
        绘制特征分布直方图

        参数:
        features: 要绘制的特征列表，如果为None则绘制所有特征
        save_path: 保存路径
        """
        if features is None:
            # 选择关键特征
            features = ['x1_0', 'y1_0', 'z1_0', 'm1', 'r1', 'vx1_0', 't']

        n_features = len(features)
        n_cols = 3
        n_rows = (n_features + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
        axes = axes.flatten() if n_rows > 1 else [axes]

        for i, feature in enumerate(features):
            if i < len(axes):
                self.df[feature].hist(ax=axes[i], bins=50, edgecolor='black', alpha=0.7)
                axes[i].set_xlabel(feature)
                axes[i].set_ylabel('频数')
                axes[i].set_title(f'{feature} 分布')
                axes[i].grid(True, alpha=0.3)

        # 隐藏多余的子图
        for i in range(len(features), len(axes)):
            axes[i].set_visible(False)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()

    def plot_correlation_matrix(self, features=None, save_path=None):
        """
        绘制特征相关性矩阵

        参数:
        features: 要分析的特征列表
        save_path: 保存路径
        """
        if features is None:
            # 选择关键特征
            features = ['x1_0', 'y1_0', 'z1_0', 'm1', 'r1', 'vx1_0', 'vy1_0', 'vz1_0',
                        'x2_0', 'm2', 'r2', 'x3_0', 'm3', 'r3', 't']

        corr_matrix = self.df[features].corr()

        fig, ax = plt.subplots(figsize=(12, 10))
        im = ax.imshow(corr_matrix, cmap='coolwarm', vmin=-1, vmax=1)

        # 添加颜色条
        plt.colorbar(im, ax=ax)

        # 设置刻度
        ax.set_xticks(np.arange(len(features)))
        ax.set_yticks(np.arange(len(features)))
        ax.set_xticklabels(features, rotation=45, ha='right')
        ax.set_yticklabels(features)

        # 添加数值文本
        for i in range(len(features)):
            for j in range(len(features)):
                text = ax.text(j, i, f'{corr_matrix.iloc[i, j]:.2f}',
                               ha="center", va="center", color="black", fontsize=8)

        ax.set_title('特征相关性矩阵')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()

    def plot_sample_trajectory(self, sample_index=0, simulator=None, save_path=None):
        """
        从数据集中选择一个样本进行可视化

        参数:
        sample_index: 样本索引
        simulator: ThreeBallsSimulator实例
        save_path: 保存路径
        """
        if simulator is None:
            simulator = ThreeBallsSimulator(dt=0.01, t_max=2.0)

        # 提取样本数据
        sample = self.df.iloc[sample_index]

        # 重构初始条件
        positions = np.zeros((3, 3))
        velocities = np.zeros((3, 3))
        masses = np.zeros(3)
        radii = np.zeros(3)

        for i in range(3):
            positions[i, 0] = sample[f'x{i + 1}_0']
            positions[i, 1] = sample[f'y{i + 1}_0']
            positions[i, 2] = sample[f'z{i + 1}_0']
            masses[i] = sample[f'm{i + 1}']
            radii[i] = sample[f'r{i + 1}']
            velocities[i, 0] = sample[f'vx{i + 1}_0']
            velocities[i, 1] = sample[f'vy{i + 1}_0']
            velocities[i, 2] = sample[f'vz{i + 1}_0']

        t = sample['t']

        # 模拟到时间t
        t_eval = np.linspace(0, t, 100)
        traj, vel_seq, times = simulator.simulate_trajectory(
            positions, velocities, masses, radii, t_eval
        )

        # 获取标签中的最终位置
        true_positions = np.array([
            [sample['x1_t'], sample['y1_t'], sample['z1_t']],
            [sample['x2_t'], sample['y2_t'], sample['z2_t']],
            [sample['x3_t'], sample['y3_t'], sample['z3_t']]
        ])

        # 可视化
        visualizer = ThreeBallsVisualizer(simulator)

        fig = plt.figure(figsize=(15, 5))

        # 子图1: 3D轨迹
        ax1 = fig.add_subplot(131, projection='3d')
        colors = ['red', 'green', 'blue']
        for i in range(3):
            traj_i = traj[:, i, :]
            ax1.plot(traj_i[:, 0], traj_i[:, 1], traj_i[:, 2],
                     color=colors[i], linewidth=2, alpha=0.7)
            ax1.scatter(traj_i[0, 0], traj_i[0, 1], traj_i[0, 2],
                        color=colors[i], s=50, marker='o')
            ax1.scatter(true_positions[i, 0], true_positions[i, 1],
                        true_positions[i, 2], color=colors[i], s=100, marker='x')

        ax1.set_xlabel('X')
        ax1.set_ylabel('Y')
        ax1.set_zlabel('Z')
        ax1.set_title(f'轨迹 (t={t:.3f}s)')

        # 子图2: 距离变化
        ax2 = fig.add_subplot(132)
        n_timesteps = len(traj)
        distances = np.zeros((n_timesteps, 3))
        for ti in range(n_timesteps):
            pos_t = traj[ti]
            distances[ti, 0] = np.linalg.norm(pos_t[0] - pos_t[1])
            distances[ti, 1] = np.linalg.norm(pos_t[0] - pos_t[2])
            distances[ti, 2] = np.linalg.norm(pos_t[1] - pos_t[2])

        for i, (pair, color) in enumerate(zip(['(1,2)', '(1,3)', '(2,3)'], colors)):
            ax2.plot(times, distances[:, i], color=color, label=f'Ball {pair}')
            ax2.axhline(y=radii[0] + radii[1] if i == 0 else
            radii[0] + radii[2] if i == 1 else
            radii[1] + radii[2],
                        color=color, linestyle='--', alpha=0.5)

        ax2.set_xlabel('时间 (s)')
        ax2.set_ylabel('距离 (m)')
        ax2.set_title('球心距离')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # 子图3: 预测vs真实（如果是机器学习模型）
        ax3 = fig.add_subplot(133)
        ax3.text(0.1, 0.5, f'样本 #{sample_index}\n\n'
                           f'初始位置1: {positions[0]}\n'
                           f'初始速度1: {velocities[0]}\n'
                           f'质量: {masses}\n'
                           f'半径: {radii}\n'
                           f'时间: {t:.3f}s\n\n'
                           f'最终位置1 (真实):\n{true_positions[0]}\n'
                           f'最终位置1 (模拟):\n{traj[-1, 0]}',
                 transform=ax3.transAxes, fontsize=10,
                 verticalalignment='top')
        ax3.axis('off')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()

        return traj, true_positions


# 在主程序中添加可视化示例
if __name__ == "__main__":
    # 示例1: 模拟单个轨迹并可视化
    print("=" * 50)
    print("示例1: 模拟单个轨迹并可视化")
    print("=" * 50)

    sim = ThreeBallsSimulator(dt=0.01, t_max=3.0)

    # 定义三个球
    positions = np.array([
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [0.0, 2.0, 0.0]
    ])

    velocities = np.array([
        [1.0, 0.0, 0.0],
        [-0.5, 0.0, 0.0],
        [0.0, -0.8, 0.0]
    ])

    masses = np.array([2.0, 1.0, 1.0])
    radii = np.array([0.5, 0.4, 0.4])

    t_eval = np.linspace(0, 3.0, 301)
    traj, vel_seq, times = sim.simulate_trajectory(positions, velocities, masses, radii, t_eval)

    print("模拟完成!")
    print(f"轨迹形状: {traj.shape}")

    # 可视化
    visualizer = ThreeBallsVisualizer(sim)

    # 绘制3D轨迹
    visualizer.plot_trajectory_3d(traj, radii, title="Three Balls Collision Trajectory")

    # 绘制距离矩阵
    visualizer.plot_distance_matrix(traj, radii)

    # 检查能量守恒
    visualizer.plot_energy_conservation(traj, vel_seq, masses, radii)

    # 检查动量守恒
    visualizer.plot_momentum_conservation(vel_seq, masses)

    # 示例2: 生成并可视化训练数据
    print("\n" + "=" * 50)
    print("示例2: 生成并可视化训练数据")
    print("=" * 50)

    generator = TrainingDataGenerator(dt=0.01, t_max=2.0, random_seed=42)
    df = generator.generate_dataset(n_samples=500, output_file='three_balls_demo.csv')

    # 可视化数据集
    data_viz = TrainingDataVisualizer(df)

    # 绘制特征分布
    data_viz.plot_feature_distribution()

    # 绘制相关性矩阵
    data_viz.plot_correlation_matrix()

    # 可视化一个样本的轨迹
    data_viz.plot_sample_trajectory(sample_index=0, simulator=sim)

    # 可选: 创建动画（需要ffmpeg）
    # visualizer.animate_trajectory(traj, radii, save_path='three_balls_animation.mp4')