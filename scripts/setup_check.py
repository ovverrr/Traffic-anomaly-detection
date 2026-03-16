"""
环境配置检查脚本

"""

import sys
import subprocess
import shutil
from pathlib import Path

def check_python_version():
    """检查Python版本"""
    version = sys.version_info
    print(f"Python版本: {version.major}.{version.minor}.{version.micro}")
    if version.major >= 3 and version.minor >= 8:
        print("✓ Python版本符合要求 (>= 3.8)")
        return True
    else:
        print("✗ Python版本过低，需要 3.8+")
        return False

def check_tool(tool_name):
    """检查外部工具"""
    return shutil.which(tool_name) is not None

def check_environment():
    """完整环境检查"""
    print("="*60)
    print("环境配置检查")
    print("="*60)

    results = []

    # Python版本
    results.append(("Python 3.8+", check_python_version()))

    # 检查tshark
    tshark_found = check_tool("tshark")
    results.append(("tshark (Wireshark)", tshark_found))
    if not tshark_found:
        print("  提示: 如果需要解析PCAP，请安装Wireshark")

    # 检查基本项目结构
    base_files = [
        "main.py",
        "requirements.txt",
        "README.md",
        "src/preprocessing.py",
        "src/anomaly_detection.py"
    ]

    for file in base_files:
        exists = Path(file).exists()
        results.append((f"文件 {file}", exists))

    # 检查可选库
    optional_libs = [
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("scikit-learn", "sklearn"),
        ("matplotlib", "matplotlib"),
        ("seaborn", "seaborn"),
        ("plotly", "plotly"),
        ("pyshark", "pyshark")
    ]

    for pip_name, import_name in optional_libs:
        try:
            __import__(import_name)
            results.append((f"库 {pip_name}", True))
        except ImportError:
            results.append((f"库 {pip_name}", False))

    # 打印结果
    print("\n检查结果:")
    print("-"*60)
    all_pass = True
    for name, passed in results:
        status = "✓" if passed else "✗"
        print(f"{status} {name}")
        if not passed:
            all_pass = False

    print("-"*60)
    if all_pass:
        print("✓ 环境检查通过！")
        return True
    else:
        print("⚠ 存在一些问题，请查看上面的提示")
        return False

def install_dependencies():
    """安装依赖"""
    print("\n" + "="*60)
    print("安装依赖")
    print("="*60)

    print("\n即将安装以下包:")
    print("  numpy, pandas, scikit-learn, matplotlib, seaborn, plotly, pyshark")

    confirm = input("\n是否继续? [y/N]: ").lower().strip()
    if confirm not in ['y', 'yes']:
        print("取消安装")
        return

    packages = [
        "numpy pandas",
        "scikit-learn",
        "matplotlib seaborn plotly",
        "pyshark"
    ]

    for pkg_group in packages:
        cmd = f"pip install {pkg_group}"
        print(f"\n执行: {cmd}")
        try:
            subprocess.run(cmd, shell=True, check=True)
            print(f"✓ {pkg_group} 安装成功")
        except subprocess.CalledProcessError:
            print(f"✗ {pkg_group} 安装失败")

    print("\n依赖安装完成！")

def create_directories():
    """创建必要目录"""
    print("\n创建项目目录...")

    dirs = [
        "data/raw",
        "data/parsed",
        "data/merged",
        "results/models",
        "results/figures",
        "results/evaluation",
        "scripts"
    ]

    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
        print(f"✓ {d}")

def generate_config():
    """生成配置文件"""
    config = {
        "data_dir": "./data",
        "output_dir": "./results",
        "tshark_path": "D:/Wireshark/tshark.exe",
        "algorithm": "hybrid",
        "cv_folds": 5,
        "test_size": 0.2,
        "val_size": 0.1,
        "rtt_samples": 10
    }

    import json
    with open("config.json", "w") as f:
        json.dump(config, f, indent=2)

    print("\n✓ 已生成 config.json")

def quick_test():
    """快速测试"""
    print("\n" + "="*60)
    print("快速测试")
    print("="*60)

    try:
        print("\n正在测试导入...")
        from DeviceMap_v2 import get_device_info
        print("✓ DeviceMap_v2.py")

        from ServiceStruct import IpParams
        print("✓ ServiceStruct.py")

        from src.preprocessing import DataPreprocessor
        print("✓ src/preprocessing.py")

        from src.anomaly_detection import TraditionalAnomalyDetection
        print("✓ src/anomaly_detection.py")

        print("\n✓ 所有核心模块导入成功！")
        return True

    except Exception as e:
        print(f"\n✗ 导入失败: {e}")
        print("请检查文件命名和路径")
        return False

def main():
    """主函数"""
    print("""
╔══════════════════════════════════════════════════════════════╗
║          环境配置检查和设置工具                             ║
╚══════════════════════════════════════════════════════════════╝
""")

    while True:
        print("\n请选择操作:")
        print("1. 检查环境")
        print("2. 安装依赖")
        print("3. 创建目录")
        print("4. 生成配置文件")
        print("5. 快速测试")
        print("6. 完整设置（2+3+4+5）")
        print("0. 退出")

        choice = input("\n输入选项 [0-6]: ").strip()

        if choice == '1':
            check_environment()
        elif choice == '2':
            install_dependencies()
        elif choice == '3':
            create_directories()
        elif choice == '4':
            generate_config()
        elif choice == '5':
            quick_test()
        elif choice == '6':
            check_environment()
            install_dependencies()
            create_directories()
            generate_config()
            quick_test()
            print("\n✓ 完整设置完成！")
        elif choice == '0':
            break
        else:
            print("无效选项")

if __name__ == "__main__":
    main()
