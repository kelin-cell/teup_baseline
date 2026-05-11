"""检查当前 Python 环境是否已经装好本项目需要的基础依赖。"""

from __future__ import annotations

# importlib 可以根据字符串导入包，比如导入 "numpy"、"torch"。
# 这里用它来做“包是否安装成功”的检查。
import importlib

# platform 用来读取 Python 版本、系统构建信息等。
import platform


# 每个包对应一个安装建议。
# 如果某个包导入失败，脚本会打印这里写好的 pip 命令。
PACKAGE_INSTALL_HINTS = {
    "numpy": "pip install -r requirements.txt",
    "pandas": "pip install -r requirements.txt",
    "sklearn": "pip install -r requirements.txt",
    "skrf": "pip install -r requirements.txt",
    "torch": "pip install -r requirements-torch-cpu.txt",
    "torch_geometric": "pip install torch_geometric",
}


def try_import(module_name: str):
    """尝试导入一个包；成功就返回包对象，失败就打印安装建议。"""
    try:
        # 等价于写 import numpy / import torch，但这里可以用变量控制包名。
        module = importlib.import_module(module_name)
    except ImportError as exc:
        # ImportError 表示这个包当前环境里没有安装，或者安装不完整。
        print(f"[MISSING] {module_name}: {exc}")
        print(f"          Suggested command: {PACKAGE_INSTALL_HINTS[module_name]}")
        return None

    # 能运行到这里，说明这个包可以正常导入。
    print(f"[OK] {module_name}")
    return module


def main() -> None:
    """按顺序执行环境检查。"""
    # 先打印 Python 版本，方便确认当前终端用的是哪个 Python。
    print(f"Python version: {platform.python_version()}")
    print(f"Python build: {platform.python_build()}")
    print()

    # 检查普通科学计算依赖。
    for module_name in ["numpy", "pandas", "sklearn", "skrf"]:
        try_import(module_name)

    # 单独检查 torch，因为我们还想打印 torch 版本和 CUDA 是否可用。
    torch = try_import("torch")
    if torch is not None:
        print(f"torch.__version__: {torch.__version__}")
        print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")

    # 单独检查 torch_geometric，因为它是图神经网络常用库。
    torch_geometric = try_import("torch_geometric")
    if torch_geometric is not None:
        print(f"torch_geometric.__version__: {torch_geometric.__version__}")

    print()
    print("Environment check completed.")


# 只有直接运行这个文件时，才会执行 main()。
# 如果以后别的 Python 文件 import 这个脚本，main() 不会自动运行。
if __name__ == "__main__":
    main()

