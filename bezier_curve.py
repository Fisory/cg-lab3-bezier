import taichi as ti
import numpy as np

# ---------------------------------------------------------------------------
# 初始化
# ---------------------------------------------------------------------------
ti.init(arch=ti.vulkan)

WIDTH = 800
HEIGHT = 800
MAX_CONTROL_POINTS = 100
NUM_SEGMENTS = 1000          # 曲线采样段数，采样点数 = NUM_SEGMENTS + 1

# ---------------------------------------------------------------------------
# GPU 缓冲区预分配
# ---------------------------------------------------------------------------
pixels            = ti.Vector.field(3, dtype=ti.f32, shape=(WIDTH, HEIGHT))
curve_points_field = ti.Vector.field(2, dtype=ti.f32, shape=NUM_SEGMENTS + 1)
gui_points        = ti.Vector.field(2, dtype=ti.f32, shape=MAX_CONTROL_POINTS)
gui_indices       = ti.field(dtype=ti.i32, shape=MAX_CONTROL_POINTS * 2)

# ---------------------------------------------------------------------------
# GPU Kernels
# ---------------------------------------------------------------------------

@ti.kernel
def clear_pixels():
    """并行清空像素缓冲区为黑色。"""
    for i, j in pixels:
        pixels[i, j] = ti.Vector([0.0, 0.0, 0.0])


@ti.kernel
def draw_curve_kernel(n: ti.i32):
    """
    基础版光栅化：从 curve_points_field 读取浮点坐标，点亮对应像素为绿色。
    for 循环在 GPU 上并行执行。
    """
    for i in range(n):
        pt = curve_points_field[i]
        x_pixel = ti.cast(pt[0] * WIDTH,  ti.i32)
        y_pixel = ti.cast(pt[1] * HEIGHT, ti.i32)
        if 0 <= x_pixel < WIDTH and 0 <= y_pixel < HEIGHT:
            pixels[x_pixel, y_pixel] = ti.Vector([0.0, 1.0, 0.0])


@ti.kernel
def draw_curve_kernel_aa(n: ti.i32):
    """
    反走样版光栅化：
    对每个精确浮点坐标，考察周围 3×3 像素邻域，
    依据欧氏距离做高斯衰减着色，实现平滑的抗锯齿曲线。
    """
    for i in range(n):
        pt = curve_points_field[i]
        fx = pt[0] * WIDTH
        fy = pt[1] * HEIGHT

        # 3×3 邻域扫描
        for dx in range(-2, 3):
            for dy in range(-2, 3):
                px = ti.cast(fx, ti.i32) + dx
                py = ti.cast(fy, ti.i32) + dy
                if 0 <= px < WIDTH and 0 <= py < HEIGHT:
                    # 像素中心到精确几何点的距离
                    dist2 = (ti.cast(px, ti.f32) + 0.5 - fx) ** 2 + \
                            (ti.cast(py, ti.f32) + 0.5 - fy) ** 2
                    # 高斯衰减权重，sigma ≈ 0.8
                    w = ti.exp(-dist2 / (2.0 * 0.64))
                    old = pixels[px, py]
                    # 用 max 混合，避免多点叠加时过曝
                    pixels[px, py] = ti.Vector([
                        ti.max(old[0], 0.0),
                        ti.max(old[1], w),
                        ti.max(old[2], 0.0),
                    ])


# ---------------------------------------------------------------------------
# CPU 算法：De Casteljau（贝塞尔曲线）
# ---------------------------------------------------------------------------

def de_casteljau(points, t):
    """纯 Python 递归实现 De Casteljau 算法，返回 [x, y]。"""
    if len(points) == 1:
        return points[0]
    next_points = []
    for i in range(len(points) - 1):
        p0 = points[i]
        p1 = points[i + 1]
        x = (1.0 - t) * p0[0] + t * p1[0]
        y = (1.0 - t) * p0[1] + t * p1[1]
        next_points.append([x, y])
    return de_casteljau(next_points, t)


# ---------------------------------------------------------------------------
# CPU 算法：均匀三次 B 样条（矩阵形式）
# ---------------------------------------------------------------------------

# 均匀三次 B 样条基矩阵（×1/6）
_BSPLINE_M = np.array([
    [-1,  3, -3,  1],
    [ 3, -6,  3,  0],
    [-3,  0,  3,  0],
    [ 1,  4,  1,  0],
], dtype=np.float64) / 6.0


def bspline_segment(p0, p1, p2, p3, t):
    """用矩阵形式计算均匀三次 B 样条单段上 t 处的坐标，t ∈ [0,1]。"""
    T = np.array([t**3, t**2, t, 1.0])
    Px = np.array([p0[0], p1[0], p2[0], p3[0]])
    Py = np.array([p0[1], p1[1], p2[1], p3[1]])
    x = T @ _BSPLINE_M @ Px
    y = T @ _BSPLINE_M @ Py
    return [x, y]


def compute_bspline_points(control_points, num_samples):
    """
    计算均匀三次 B 样条曲线的所有采样点。
    n 个控制点 → n-3 段，每段均匀采样。
    返回 shape=(num_samples+1, 2) 的 numpy 数组。
    """
    n = len(control_points)
    if n < 4:
        # 控制点不足 4 个时退化为贝塞尔
        pts = np.zeros((num_samples + 1, 2), dtype=np.float32)
        for k in range(num_samples + 1):
            t = k / num_samples
            pts[k] = de_casteljau(control_points, t)
        return pts

    num_segs = n - 3
    # 各段分配采样点数，按比例尽量均匀
    pts_per_seg = max(1, num_samples // num_segs)
    result = []
    for seg in range(num_segs):
        p0 = control_points[seg]
        p1 = control_points[seg + 1]
        p2 = control_points[seg + 2]
        p3 = control_points[seg + 3]
        # 最后一段多采一个点（t=1），其余段不含终点以防重叠
        count = pts_per_seg + (1 if seg == num_segs - 1 else 0)
        for k in range(count):
            t = k / pts_per_seg
            result.append(bspline_segment(p0, p1, p2, p3, t))

    # 保证恰好 num_samples+1 个点（截断或填充末尾）
    result_np = np.array(result, dtype=np.float32)
    out = np.zeros((num_samples + 1, 2), dtype=np.float32)
    actual = min(len(result_np), num_samples + 1)
    out[:actual] = result_np[:actual]
    if actual < num_samples + 1:
        out[actual:] = result_np[-1]
    return out


# ---------------------------------------------------------------------------
# 主程序
# ---------------------------------------------------------------------------

def main():
    window = ti.ui.Window(
        "Bezier / B-Spline Curve  |  LMB: Add Point  |  C: Clear  |  B: Toggle Mode  |  A: Toggle AA",
        (WIDTH, HEIGHT),
    )
    canvas = window.get_canvas()

    control_points = []
    mode_bspline   = False   # False = 贝塞尔，True = B 样条
    mode_aa        = True    # True  = 反走样开启

    while window.running:
        # ---- 事件处理 ----
        for e in window.get_events(ti.ui.PRESS):
            if e.key == ti.ui.LMB:
                if len(control_points) < MAX_CONTROL_POINTS:
                    pos = window.get_cursor_pos()
                    control_points.append(list(pos))
            elif e.key == 'c':
                control_points = []
            elif e.key == 'b':
                mode_bspline = not mode_bspline
                print(f"[Mode] {'B-Spline' if mode_bspline else 'Bezier'}")
            elif e.key == 'a':
                mode_aa = not mode_aa
                print(f"[AA] {'ON' if mode_aa else 'OFF'}")

        # ---- 清屏 ----
        clear_pixels()

        current_count = len(control_points)

        # ---- 曲线计算与 GPU 绘制 ----
        if current_count >= 2:
            # CPU 端计算所有采样点
            if mode_bspline:
                curve_points_np = compute_bspline_points(control_points, NUM_SEGMENTS)
            else:
                curve_points_np = np.zeros((NUM_SEGMENTS + 1, 2), dtype=np.float32)
                for t_int in range(NUM_SEGMENTS + 1):
                    t = t_int / NUM_SEGMENTS
                    curve_points_np[t_int] = de_casteljau(control_points, t)

            # 一次性传给 GPU
            curve_points_field.from_numpy(curve_points_np)

            # GPU 并行光栅化
            if mode_aa:
                draw_curve_kernel_aa(NUM_SEGMENTS + 1)
            else:
                draw_curve_kernel(NUM_SEGMENTS + 1)

        # ---- 显示 pixels ----
        canvas.set_image(pixels)

        # ---- 绘制控制点（对象池技巧）----
        if current_count > 0:
            np_points = np.full((MAX_CONTROL_POINTS, 2), -10.0, dtype=np.float32)
            np_points[:current_count] = np.array(control_points, dtype=np.float32)
            gui_points.from_numpy(np_points)
            canvas.circles(gui_points, radius=0.006, color=(1.0, 0.2, 0.2))

            # ---- 绘制控制多边形（灰线）----
            if current_count >= 2:
                np_indices = np.zeros(MAX_CONTROL_POINTS * 2, dtype=np.int32)
                indices = []
                for i in range(current_count - 1):
                    indices.extend([i, i + 1])
                np_indices[:len(indices)] = np.array(indices, dtype=np.int32)
                gui_indices.from_numpy(np_indices)
                canvas.lines(gui_points, width=0.002, indices=gui_indices, color=(0.5, 0.5, 0.5))

        window.show()


if __name__ == "__main__":
    main()
