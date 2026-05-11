"""检查 .s4p 标签提取结果；这个脚本不训练模型。"""

from __future__ import annotations

# argparse 用来读取命令行参数，比如 --data-root 和 --save-plots。
import argparse

# sys 用来临时把 src/ 加入 Python 搜索路径，方便直接运行脚本。
import sys
from pathlib import Path

import numpy as np


# 当前文件在 scripts/ 下，所以父目录就是项目根目录。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"

# 直接运行 python scripts/03_check_labels.py 时，src 默认不在导入路径里。
# 加上这一行后，Python 才能找到 te_si_baseline.labels。
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from te_si_baseline.labels import extract_basic_4ch_label, validate_label_array


def parse_args() -> argparse.Namespace:
    """读取命令行参数。"""
    parser = argparse.ArgumentParser(description="Check labels extracted from .s4p files.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("../product_family_data"),
        help="Path to product_family_data.",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=5,
        help="Maximum number of .s4p files to check.",
    )
    parser.add_argument(
        "--save-plots",
        action="store_true",
        help="Save label curve plots to outputs/label_check_plots.",
    )
    return parser.parse_args()


def select_s4p_files(data_root: Path, max_files: int) -> list[Path]:
    """递归查找 .s4p 文件，并选择前 max_files 个。"""
    return sorted(data_root.rglob("*.s4p"))[:max_files]


def print_channel_stats(y: np.ndarray, channel_names: list[str]) -> None:
    """打印每个标签通道的 min、max、mean。"""
    for channel_index, channel_name in enumerate(channel_names):
        channel_values = y[:, channel_index]
        print(
            f"    {channel_name}: "
            f"min={channel_values.min():.6g}, "
            f"max={channel_values.max():.6g}, "
            f"mean={channel_values.mean():.6g}"
        )


def safe_plot_name(s4p_path: Path) -> str:
    """生成 Windows 兼容的图片文件名。"""
    sample_name = s4p_path.parent.name
    safe_name = "".join(char if char.isalnum() or char in "-_." else "_" for char in sample_name)
    return f"{safe_name}.png"


def save_label_plot(
    s4p_path: Path,
    frequency_ghz: np.ndarray,
    y: np.ndarray,
    channel_names: list[str],
    output_dir: Path,
) -> None:
    """保存一个样本的 4 通道标签曲线图。"""
    # 只有用户需要保存图片时才导入 matplotlib，避免普通检查启动变慢。
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / safe_plot_name(s4p_path)

    plt.figure(figsize=(10, 6))
    for channel_index, channel_name in enumerate(channel_names):
        plt.plot(frequency_ghz, y[:, channel_index], label=channel_name)

    plt.title(s4p_path.parent.name)
    plt.xlabel("Frequency (GHz)")
    plt.ylabel("Loss (dB)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

    print(f"    saved plot: {output_path}")


def check_one_s4p(s4p_path: Path, save_plots: bool, plot_dir: Path) -> None:
    """提取并检查一个 .s4p 文件的标签。"""
    print(f"  {s4p_path}")

    try:
        frequency_ghz, y, channel_names = extract_basic_4ch_label(s4p_path)
    except Exception as exc:
        print(f"    [ERROR] Failed to extract labels: {exc}")
        return

    print(f"    frequency shape: {frequency_ghz.shape}")
    print(f"    frequency min GHz: {frequency_ghz.min():.6g}")
    print(f"    frequency max GHz: {frequency_ghz.max():.6g}")
    print(f"    y shape: {y.shape}")
    print_channel_stats(y, channel_names)

    is_valid, message = validate_label_array(y)
    if is_valid:
        print("    validation: OK")
    else:
        print(f"    [WARNING] validation issue: {message}")

    if save_plots:
        try:
            save_label_plot(s4p_path, frequency_ghz, y, channel_names, plot_dir)
        except Exception as exc:
            print(f"    [ERROR] Failed to save plot: {exc}")


def main() -> None:
    """执行 .s4p 标签检查流程。"""
    args = parse_args()
    data_root = args.data_root.resolve()
    plot_dir = PROJECT_ROOT / "outputs" / "label_check_plots"

    print(f"Data root: {data_root}")
    if not data_root.exists():
        print(f"[MISSING] data-root does not exist: {data_root}")
        print("Label check completed.")
        return

    if not data_root.is_dir():
        print(f"[ERROR] data-root is not a directory: {data_root}")
        print("Label check completed.")
        return

    s4p_paths = select_s4p_files(data_root, args.max_files)
    if not s4p_paths:
        print("No .s4p files found.")
        print("Label check completed.")
        return

    print("Checking .s4p label extraction:")
    for s4p_path in s4p_paths:
        check_one_s4p(s4p_path, args.save_plots, plot_dir)

    print("Label check completed.")


if __name__ == "__main__":
    main()

