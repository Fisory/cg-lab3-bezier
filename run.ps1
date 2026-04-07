# Taichi 的 Vulkan 着色器由 C++ 运行时加载，不支持中文路径。
# 通过 UV_PROJECT_ENVIRONMENT 将 venv 重定向到 ASCII 路径。
$env:UV_PROJECT_ENVIRONMENT = "C:\taichi_env"
uv run bezier_curve.py
