import numpy as np
import matplotlib.pyplot as plt


def generate_points_with_min_distance(n_points, x_range, y_range, min_distance, max_attempts=5000):
    """
    生成指定数量的二维点，确保任意两点间距不小于min_distance。

    参数:
        n_points: 需要生成的点数
        x_range: x坐标范围 (min, max)
        y_range: y坐标范围 (min, max)
        min_distance: 两点间最小允许距离
        max_attempts: 每个点的最大尝试次数，超过则重置进度

    返回:
        points: 满足条件的点列表 (n_points, 2)
    """
    points = []
    attempts = 0

    while len(points) < n_points and attempts < max_attempts * n_points:
        # 随机生成一个候选点
        x_candidate = np.random.uniform(x_range[0], x_range[1])
        y_candidate = np.random.uniform(y_range[0], y_range[1])
        candidate = np.array([x_candidate, y_candidate])

        # 检查与已有点的距离
        too_close = False
        for p in points:
            if np.linalg.norm(candidate - p) < min_distance:
                too_close = True
                break

        if not too_close:
            points.append(candidate)
            attempts = 0  # 成功添加后重置尝试计数
        else:
            attempts += 1

        # 如果尝试次数过多，重置（防止陷入死循环）
        if attempts >= max_attempts:
            print(f"警告：达到最大尝试次数，重置进度。已生成 {len(points)} 个点。")
            points = []
            attempts = 0

    if len(points) < n_points:
        print(f"警告：仅生成了 {len(points)} 个点（目标 {n_points}），请增大范围或减小min_distance。")

    return np.array(points)

if __name__ == '__main__':

    # ========== 参数设置 ==========
    np.random.seed(42)  # 固定随机种子，保证可重复性（可注释掉获得不同结果）

    n_points = 5
    x_range = (0, 10)
    y_range = (0, 10)
    min_distance = 0.8  # 最小间距，数值越大点越稀疏

    # ========== 生成数据点 ==========
    points = generate_points_with_min_distance(n_points, x_range, y_range, min_distance)
    print(points)
    print(type(points))
    points_file='./point.npy'
    np.save(points_file,points)

    # ========== 可视化 ==========
    plt.figure(figsize=(8, 8))
    plt.scatter(points[:, 0], points[:, 1], c='red', s=50, alpha=0.7, edgecolors='k')
    plt.xlim(x_range)
    plt.ylim(y_range)
    plt.title(f"随机分布点（最小间距 ≥ {min_distance}）")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.axis('equal')  # 保证坐标轴等比例，避免视觉间距失真
    plt.show()

    # 可选：输出点坐标
    print("生成的点坐标：")
    for i, p in enumerate(points):
        print(f"点{i + 1}: ({p[0]:.3f}, {p[1]:.3f})")


    # 验证最小距离
    def check_min_distance(points, min_dist):
        for i in range(len(points)):
            for j in range(i + 1, len(points)):
                dist = np.linalg.norm(points[i] - points[j])
                if dist < min_dist - 1e-9:
                    print(f"违规：点{i + 1}和点{j + 1}距离 {dist:.4f} < {min_dist}")
        print("验证完成。")


    print("\n=== 间距验证 ===")
    check_min_distance(points, min_distance)