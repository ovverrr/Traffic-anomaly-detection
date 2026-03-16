"""
模块测试脚本 - 逐个测试各个模块

"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.append('.')
sys.path.append('./src')

def test_device_map():
    """测试设备映射模块"""
    print("\n[1] 测试 DeviceMap_v2")
    try:
        from DeviceMap_v2 import (
            get_device_info, get_device_class_name,
            print_device_summary, DEVICE_CLASSES
        )
        print(f"  设备类别定义: {DEVICE_CLASSES}")
        info = get_device_info("192.168.137.10")
        if info:
            print(f"  查询192.168.137.10: {info['name']}")
        print("  ✓ DeviceMap_v2 正常")
        return True
    except Exception as e:
        print(f"  ✗ 失败: {e}")
        return False

def test_structures():
    """测试数据结构"""
    print("\n[2] 测试 ServiceStruct")
    try:
        from ServiceStruct import IpParams, TcpParams, PacketFeatures
        ip = IpParams()
        ip.ip_len_ = 100
        ip.ip_src_ = "192.168.137.10"
        print(f"  创建IP参数: {ip.ip_src_}, 长度: {ip.ip_len_}")
        print("  ✓ ServiceStruct 正常")
        return True
    except Exception as e:
        print(f"  ✗ 失败: {e}")
        return False

def test_preprocessing():
    """测试预处理模块"""
    print("\n[3] 测试 src/preprocessing")
    try:
        from src.preprocessing import DataPreprocessor

        # 创建模拟数据
        X = np.random.randn(10, 5)
        y = np.random.randint(0, 2, 10)

        preprocessor = DataPreprocessor()
        X_scaled = preprocessor.scale_features(X)

        print(f"  原始数据: {X.shape}")
        print(f"  标准化后: {X_scaled.shape}")
        print("  ✓ preprocessing 正常")
        return True
    except Exception as e:
        print(f"  ✗ 失败: {e}")
        return False

def test_rtt_analyzer():
    """测试RTT分析器"""
    print("\n[4] 测试 src/rtt_features")
    try:
        from src.rtt_features import RTTAnalyzer
        import os

        # 检查测试数据
        test_csv = "./data/demo_rtt.csv"
        if os.path.exists(test_csv):
            analyzer = RTTAnalyzer()
            success = analyzer.load_from_file(test_csv, has_header=False)
            if success:
                analyzer.fit_distributions()
                print("  RTT分布拟合成功")
        else:
            # 使用模拟数据
            analyzer = RTTAnalyzer()
            analyzer.load_from_dict({
                'device_0': np.random.normal(50, 5, 100),
                'device_1': np.random.normal(60, 8, 100)
            })
            analyzer.fit_distributions()
            print("  使用模拟数据测试成功")

        print("  ✓ rtt_features 正常")
        return True
    except Exception as e:
        print(f"  ✗ 失败: {e}")
        return False

def test_fusion():
    """测试融合模块"""
    print("\n[5] 测试 src/multimodal_fusion")
    try:
        from src.multimodal_fusion import MultiModalFusion

        passive = np.random.randn(20, 10)
        active = np.random.randn(20, 5)
        labels = np.random.randint(0, 2, 20)

        fusion = MultiModalFusion('concat')
        fused, info = fusion.fit_transform(passive, active, labels)

        print(f"  融合前: {passive.shape} + {active.shape}")
        print(f"  融合后: {fused.shape}")
        print("  ✓ multimodal_fusion 正常")
        return True
    except Exception as e:
        print(f"  ✗ 失败: {e}")
        return False

def test_anomaly_detection():
    """测试异常检测"""
    print("\n[6] 测试 src/anomaly_detection")
    try:
        from src.anomaly_detection import (
            TraditionalAnomalyDetection,
            EnsembleAnomalyDetector
        )

        # 模拟数据
        normal = np.random.randn(50, 5)
        X = np.vstack([normal, np.random.uniform(-5, 5, (20, 5))])

        # 测试孤立森林
        detector = TraditionalAnomalyDetection('isolation_forest')
        detector.fit(normal)
        pred = detector.predict(X)
        anomalies = (pred == -1).sum()

        print(f"  检测到 {anomalies} 个异常样本")
        print("  ✓ anomaly_detection 正常")
        return True
    except Exception as e:
        print(f"  ✗ 失败: {e}")
        return False

def test_training():
    """测试训练模块"""
    print("\n[7] 测试 src/training")
    try:
        from src.training import ModelTrainer, ModelEvaluator

        X = np.random.randn(100, 10)
        y = np.random.randint(0, 3, 100)

        # 模拟训练
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        trainer = ModelTrainer()

        results = trainer.train_with_cv(model, X, y, cv=3)
        print(f"  CV F1: {results['cv_mean']:.3f}")
        print("  ✓ training 正常")
        return True
    except Exception as e:
        print(f"  ✗ 失败: {e}")
        return False

def test_pcap_parser():
    """测试PCAP解析器"""
    print("\n[8] 测试 PcapParser_v2")
    try:
        from PcapParser_v2 import PcapParserAdvanced
        parser = PcapParserAdvanced()
        print("  Parser创建成功")
        print("  ✓ PcapParser_v2 正常 (注意: 需要实际PCAP文件进行完整测试)")
        return True
    except Exception as e:
        print(f"  ✗ 失败: {e}")
        return False

def test_main_system():
    """测试主系统"""
    print("\n[9] 测试 main.py")
    try:
        from main import MultimodalAnomalyDetectionSystem
        system = MultimodalAnomalyDetectionSystem("./data", "./results")
        print("  主系统创建成功")
        print("  ✓ main.py 正常")
        return True
    except Exception as e:
        print(f"  ✗ 失败: {e}")
        return False

def main():
    """运行所有测试"""
    print("="*60)
    print("模块测试")
    print("="*60)

    tests = [
        test_device_map,
        test_structures,
        test_preprocessing,
        test_rtt_analyzer,
        test_fusion,
        test_anomaly_detection,
        test_training,
        test_pcap_parser,
        test_main_system
    ]

    results = []
    for test in tests:
        try:
            passed = test()
            results.append(passed)
        except Exception as e:
            print(f"  ✗ 测试异常: {e}")
            results.append(False)

    # 汇总
    print("\n" + "="*60)
    passed_count = sum(results)
    total_count = len(results)

    print(f"测试结果: {passed_count}/{total_count} 通过")
    print("="*60)

    if passed_count == total_count:
        print("✓ 所有模块测试通过！")
    else:
        print("⚠ 部分模块存在问题，请检查")

    return passed_count == total_count

if __name__ == "__main__":
    main()
