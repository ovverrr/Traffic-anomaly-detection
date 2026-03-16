"""
快速启动脚本 - 帮助用户快速地运行示例

"""

import os
import sys
import subprocess

sys.path.append('.')
sys.path.append('./src')

def check_dependencies():
    """检查依赖是否安装"""
    print("正在检查依赖...")

    required = ['numpy', 'pandas', 'scikit-learn']
    optional = ['matplotlib', 'seaborn', 'plotly', 'pyshark', 'torch', 'tensorflow']

    missing_required = []
    missing_optional = []

    for pkg in required:
        try:
            __import__(pkg)
            print(f"✓ {pkg}")
        except ImportError:
            missing_required.append(pkg)
            print(f"✗ {pkg} (必须)")

    for pkg in optional:
        try:
            __import__(pkg)
            print(f"✓ {pkg}")
        except ImportError:
            missing_optional.append(pkg)
            print(f"  {pkg} (可选, 缺失)")

    if missing_required:
        print(f"\n⚠ 缺少必需依赖: {', '.join(missing_required)}")
        print("\n请运行: pip install " + " ".join(missing_required))
        return False

    if missing_optional:
        print(f"\n⚠ 缺少可选依赖: {', '.join(missing_optional)}")
        print("部分功能可能无法使用")

    return True

def run_demo():
    """运行演示"""
    print("\n" + "="*50)
    print("启动演示程序")
    print("="*50 + "\n")

    if not check_dependencies():
        print("\n依赖检查失败，请先安装必需的包")
        return

    try:
        from main import MultimodalAnomalyDetectionSystem

        system = MultimodalAnomalyDetectionSystem("./data", "./results")
        system.run_demo()

    except Exception as e:
        print(f"\n错误: {e}")
        print("\n请确保:")
        print("1. 所有文件都在正确的位置")
        print("2. 已安装所有必需的依赖")
        print("3. 有足够的磁盘空间")

def check_file_structure():
    """检查文件结构"""
    print("\n正在检查项目结构...")

    required_files = {
        'main.py': '主程序',
        'requirements.txt': '依赖列表',
        'README.md': '说明文档',
        'src/preprocessing.py': '预处理模块',
        'src/rtt_features.py': 'RTT模块',
        'src/multimodal_fusion.py': '融合模块',
        'src/anomaly_detection.py': '检测模块',
        'src/training.py': '训练模块',
        'src/visualization.py': '可视化模块',
    }

    missing = []
    for file, desc in required_files.items():
        if os.path.exists(file):
            print(f"✓ {desc}: {file}")
        else:
            print(f"✗ {desc}: {file} (缺失)")
            missing.append(file)

    if missing:
        print(f"\n⚠ 缺失文件: {', '.join(missing)}")
        return False

    print("\n✓ 项目结构完整")
    return True

def create_sample_data():
    """创建示例数据"""
    print("\n创建示例数据...")

    import numpy as np
    import pandas as pd
    from pathlib import Path

    data_dir = Path('./data')
    data_dir.mkdir(exist_ok=True)

    # 流量数据
    n = 500
    df = pd.DataFrame({
        'class_label': np.random.randint(0, 3, n),
        'device_name': [f"device_{i}" for i in np.random.randint(0, 3, n)],
        'ip_src': [f"192.168.137.{10+i}" for i in np.random.randint(0, 3, n)],
        'ip_dst': ['192.168.137.1'] * n,
        'ip_len': np.random.randint(60, 1500, n),
        'ip_chk': np.random.randint(0, 65535, n),
        'tcp_srcport': np.random.randint(1024, 65535, n),
        'tcp_dstport': np.random.randint(80, 443, n),
        'tcp_len': np.random.randint(0, 1400, n),
    })
    df.to_csv(data_dir / "demo_traffic.csv", index=False)

    # RTT数据
    rtt_data = [
        ['device_0'] + list(np.random.normal(50, 5, 20)),
        ['device_1'] + list(np.random.normal(55, 8, 20)),
        ['device_2'] + list(np.random.normal(45, 4, 20)),
    ]
    rtt_df = pd.DataFrame(rtt_data)
    rtt_df.to_csv(data_dir / "demo_rtt.csv", header=False, index=False)

    print("✓ 示例数据已创建")
    print(f"  流量数据: {data_dir / 'demo_traffic.csv'}")
    print(f"  RTT数据: {data_dir / 'demo_rtt.csv'}")

def show_welcome():
    """显示欢迎信息"""
    print("""

功能说明:
1. PCAP网络流量解析与特征提取
2. RTT主动特征采集与建模
3. 多模态特征融合 (被动 + 主动)
4. 异常检测算法 (传统ML + 深度学习)
5. 模型训练、评估与可视化
""")

def main():
    """主函数"""
    show_welcome()

    if not check_file_structure():
        print("\n⚠ 项目文件结构不完整")

    print("\n请选择操作:")
    print("1. 运行完整演示")
    print("2. 创建示例数据")
    print("3. 检查依赖")
    print("4. 退出")

    choice = input("\n输入选项 [1-4]: ").strip()

    if choice == '1':
        run_demo()
    elif choice == '2':
        create_sample_data()
    elif choice == '3':
        check_dependencies()
    elif choice == '4':
        print("再见!")
    else:
        print("无效选项")

if __name__ == "__main__":
    main()
