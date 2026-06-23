学号：202411030128
姓名：付雄亮
专业：计算机科学与技术

# 计算机图形学实验三：贝塞尔曲线与 B 样条曲线

交互式曲线绘制程序，使用 Python + Taichi 实现，支持 GPU 并行渲染、反走样和 B 样条模式切换。

---

## 效果预览

### 基础贝塞尔曲线绘制

![贝塞尔曲线演示](assets/demo_bezier.gif)

### 反走样对比（A 键切换）

![反走样对比](assets/demo_antialias.gif)

### B 样条局部控制特性（B 键切换）

![B样条演示](assets/demo_bspline.gif)

---

## 功能说明

| 操作     | 效果                           |
| -------- | ------------------------------ |
| 鼠标左键 | 在画布上添加控制点（红色圆点） |
| `C`      | 清空所有控制点，重置画面       |
| `B`      | 贝塞尔模式 ↔ 均匀三次 B 样条模式 |
| `A`      | 开启 / 关闭反走样              |

控制点之间会自动连接灰色控制多边形，曲线颜色为绿色，最多支持 100 个控制点。

---

## 环境要求

- Python 3.11+
- 显卡需支持 Vulkan（大多数 NVIDIA / AMD / Intel 核显均支持）
- Windows 系统需注意：**安装路径不能包含中文字符**

---

## 安装与运行

本项目用 [uv](https://github.com/astral-sh/uv) 管理依赖。

### 1. 安装 uv

```powershell
powershell -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 2. 初始化虚拟环境

> **Windows 注意**：Taichi 的 Vulkan 渲染后端在运行时由 C++ 代码读取着色器（`.spv`）文件，不经过 Python，因此不支持路径含中文字符。需要把虚拟环境建在纯 ASCII 路径下。`run.ps1` 脚本已通过 `UV_PROJECT_ENVIRONMENT=C:\taichi_env` 自动处理了这一点。

```powershell
# 首次运行前，先在 ASCII 路径下建好虚拟环境并安装依赖
uv venv C:\taichi_env --python 3.11
$env:UV_PROJECT_ENVIRONMENT = "C:\taichi_env"; uv sync
```

### 3. 运行程序

```powershell
.\run.ps1
```

程序启动后，Taichi 会打印初始化日志（`Starting on arch=vulkan`），随后弹出 800×800 的交互窗口。

---

## 项目结构

```text
实验三/
├── bezier_curve.py      # 主程序
├── 参考代码.py           # 课程提供的参考实现
├── pyproject.toml       # uv 项目配置与依赖声明
├── .python-version      # Python 版本锁定（3.11）
├── assets/              # 演示截图与 GIF（待补充）
└── README.md
```

---

## 实现思路

### GPU 渲染架构

每帧的工作分两步：CPU 负责数学计算，GPU 负责画点。

CPU 把 1001 个采样点坐标算好，通过 `from_numpy` 一次性发到显存，然后调用 `@ti.kernel` 让 GPU 并行点亮像素。如果在 Python 循环里每算一个点就写一次显存，帧率会掉到个位数——这是实验要求里强调的"批处理"原则。

### De Casteljau 算法

递归实现。给定 n 个控制点和参数 t，每一层把相邻点做线性插值，直到剩下一个点，就是曲线上 t 处的坐标。实现在 `de_casteljau()` 函数里，约 10 行。

### 反走样

基础光栅化把浮点坐标截断成整数，斜线段会出现明显的阶梯。反走样版本（`draw_curve_kernel_aa`）对每个精确坐标考察 5×5 邻域，按高斯距离衰减给各像素分配亮度权重，sigma 取 0.8。多个采样点叠加时用 `max` 混合，防止中心过曝。

### 均匀三次 B 样条

用固定的基矩阵（B-spline Basis Matrix，除以 6 得到）做分段多项式求值，每 4 个相邻控制点定义一段。n 个控制点产生 n-3 段，段间自动 C² 连续。控制点少于 4 个时退化为贝塞尔，保持交互流畅。

B 样条的局部控制性在控制点多时最明显：拖动最后一个点，前几段完全不变。贝塞尔曲线则整条都会动。

---

## 已知问题

- Taichi 1.7.4 在 Windows 上，venv 路径含中文时 Vulkan 着色器加载失败，需用独立的 ASCII 路径 venv 绕过。
- `draw_curve_kernel_aa` 中的 `pixels[px, py]` 在多线程写入同一像素时存在数据竞争，Taichi 对此使用原子操作或最后写入策略，结果视觉上可接受。
- 控制点超过约 20 个后，贝塞尔曲线的 CPU 计算开始变慢（De Casteljau 是 O(n²) 的）；B 样条无此问题。
