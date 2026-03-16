"""
主程序 



使用说明：
1. 确保已安装所有依赖: pip install -r requirements.txt
2. 准备pcap数据文件或csv特征文件
3. 运行: python main.py
"""

import os
import sys
import argparse
import time
from pathlib import Path
import warnings
import json
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

# 添加模块路径
sys.path.append('./')
sys.path.append('./src')

# 导入核心模块
from src.preprocessing import load_and_preprocess, DataPreprocessor
from src.rtt_features import RTTAnalyzer, merge_rtt_features_with_traffic
from src.multimodal_fusion import MultiModalFusion
from src.anomaly_detection import (
    TraditionalAnomalyDetection,
    EnsembleAnomalyDetector,
    AnomalyEnsembleWithClassification,
    get_algorithm_config
)
from src.training import ModelTrainer, ModelEvaluator, ModelPersistence, ModelSelector
from src.visualization import TrafficVisualizer, AnomalyResultVisualizer, plot_results_summary
from PcapParser_v2 import PcapParserAdvanced
from DeviceMap_v2 import print_device_summary, get_summary_stats


class MultimodalAnomalyDetectionSystem:
    """多模态异常检测主系统"""

    def __init__(self, data_dir: str = "./data", output_dir: str = "./results"):
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.models = {}
        self.results = {}

        print("=" * 60)
        print("多模态学习网络流量异常检测系统")
        print("=" * 60)
        print(f"数据目录: {self.data_dir}")
        print(f"输出目录: {self.output_dir}")
        print()

    def show_system_info(self):
        """显示系统信息"""
        print("\n=== 系统信息 ===")
        print_device_summary()
        stats = get_summary_stats()
        print(f"\n统计信息: {json.dumps(stats, indent=2, ensure_ascii=False)}")

    def preprocess_pcap(self, pcap_path: str, tshark_path: str = None) -> str:
        """
        步骤1: 处理PCAP文件，提取特征

        Args:
            pcap_path: PCAP文件路径
            tshark_path: tshark路径

        Returns:
            生成的CSV文件路径
        """
        print("\n" + "=" * 60)
        print("步骤 1: PCAP特征提取")
        print("=" * 60)

        parser = PcapParserAdvanced(
            tshark_path=tshark_path,
            target_csv_dir=str(self.data_dir / "parsed")
        )

        output_csv = str(self.data_dir / "parsed" / f"features_{int(time.time())}.csv")

        if parser.parse_single(pcap_path, output_csv):
            print(f"✓ 特征提取完成: {output_csv}")
            return output_csv
        else:
            print("✗ 特征提取失败")
            return None

    def add_rtt_features(self, traffic_csv: str, rtt_csv: str) -> str:
        """
        步骤2: 添加RTT主动特征

        Args:
            traffic_csv: 流量特征CSV
            rtt_csv: RTT数据CSV

        Returns:
            融合后的文件路径
        """
        print("\n" + "=" * 60)
        print("步骤 2: RTT特征融合")
        print("=" * 60)

        # 加载流量数据
        df = pd.read_csv(traffic_csv)
        print(f"流量数据: {df.shape}")

        # 加载RTT数据
        rtt_analyzer = RTTAnalyzer()
        rtt_analyzer.load_from_file(rtt_csv, has_header=False)
        rtt_analyzer.fit_distributions()

        # 融合特征
        num_rtt_samples = 10
        merged_df = merge_rtt_features_with_traffic(df, rtt_analyzer, num_rtt_samples)

        output_path = str(self.data_dir / "merged" / f"merged_{int(time.time())}.csv")
        Path(self.data_dir / "merged").mkdir(exist_ok=True)
        merged_df.to_csv(output_path, index=False)

        print(f"✓ RTT融合完成: {output_path}")
        print(f"新特征维度: {merged_df.shape}")
        return output_path

    def run_detection(self, data_path: str, algorithm: str = 'hybrid',
                     test_size: float = 0.2, val_size: float = 0.1) -> Dict:
        """
        步骤3: 执行异常检测

        Args:
            data_path: 数据文件路径
            algorithm: 算法类型
        """
        print("\n" + "=" * 60)
        print(f"步骤 3: 异常检测 (算法: {algorithm})")
        print("=" * 60)

        # 数据预处理
        print("\n[3.1] 数据预处理...")
        data_result = load_and_preprocess(
            data_path,
            test_size=test_size,
            val_size=val_size,
            handle_imbalance='undersample',
            scale=True
        )

        X_train, y_train = data_result['X_train'], data_result['y_train']
        X_val, y_val = data_result['X_val'], data_result['y_val']
        X_test, y_test = data_result['X_test'], data_result['y_test']

        # 多模态融合（检测RTT特征）
        n_features = X_train.shape[1]
        fusion_info = {'method': 'none'}

        # 自动检测是否需要融合（特征数较多时）
        if n_features > 30 and 'rtt_' in str(data_path):
            print("\n[3.2] 多模态特征融合...")
            # 分离原始特征和RTT特征
            rtt_cols = [i for i, c in enumerate(data_result['feature_names']) if 'rtt_' in c]
            other_cols = [i for i in range(len(data_result['feature_names'])) if i not in rtt_cols]

            if rtt_cols and other_cols:
                fusion = MultiModalFusion(fusion_method='concat')
                X_train_fused, fusion_info = fusion.fit_transform(
                    X_train[:, other_cols], X_train[:, rtt_cols], y_train
                )
                X_test_fused = fusion.transform(
                    X_test[:, other_cols], X_test[:, rtt_cols]
                )
                X_train, X_test = X_train_fused, X_test_fused
                print(f"融合后特征数: {X_train.shape[1]}")

        # 选择并训练算法
        print("\n[3.3] 模型训练...")
        trainer = ModelTrainer()

        if algorithm == 'traditional':
            # 传统方法对比
            models = {
                'IsolationForest': TraditionalAnomalyDetection('isolation_forest'),
                'OneClassSVM': TraditionalAnomalyDetection('oneclass_svm'),
                'LOF': TraditionalAnomalyDetection('lof')
            }

            all_metrics = {}
            for name, model in models.items():
                print(f"\n训练 {name}...")
                model.fit(X_train)
                evaluator = ModelEvaluator(model, name)
                metrics = evaluator.evaluate_all(X_test, y_test, plot=False)
                all_metrics[name] = self._extract_metrics(metrics)
                self.models[name] = model

            # 模型比较
            selector = ModelSelector(models)
            comparison_df = selector.compare_models(X_test, y_test)
            print("\n=== 模型对比 ===")
            print(comparison_df.to_string(index=False))

            self.results['model_comparison'] = comparison_df.to_dict('records')
            self.results['individual_metrics'] = all_metrics

        elif algorithm == 'ensemble':
            ensemble_results = trainer.train_ensemble(X_train, y_train,
                                                     methods=['isolation_forest', 'lof', 'oneclass_svm'])
            ensemble = ensemble_results['model']

            evaluator = ModelEvaluator(ensemble, 'Ensemble')
            metrics = evaluator.evaluate_all(X_test, y_test, plot=True)

            self.models['Ensemble'] = ensemble
            self.results['metrics'] = metrics
            self.results['training_time'] = ensemble_results['training_time']

        else:  # hybrid
            hybrid = AnomalyEnsembleWithClassification()
            hybrid.fit(X_train, y_train)

            evaluator = ModelEvaluator(hybrid, 'Hybrid')
            metrics = evaluator.evaluate_all(
                X_test, y_test,
                save_dir=str(self.output_dir / "evaluation"),
                plot=True
            )

            self.models['Hybrid'] = hybrid
            self.results['metrics'] = self._extract_metrics(metrics)
            self.results['feature_names'] = data_result['feature_names']

            # 保存模型
            ModelPersistence.save_model(
                hybrid,
                str(self.output_dir / "models" / "hybrid_model.pkl")
            )

        # 保存训练数据用于可视化
        self.results['X_test'] = X_test
        self.results['y_test'] = y_test

        return self.results

    def generate_reports(self):
        """生成报告和可视化"""
        print("\n" + "=" * 60)
        print("步骤 4: 生成报告和可视化")
        print("=" * 60)

        output_dir = self.output_dir / "figures"
        output_dir.mkdir(parents=True, exist_ok=True)

        # 绘制结果
        plot_results_summary(self.results, str(output_dir))

        # 生成性能报告
        if 'metrics' in self.results or 'model_comparison' in self.results:
            perf_report = self.output_dir / "performance_report.json"
            with open(perf_report, 'w') as f:
                json.dump(self.results, f, indent=2, ensure_ascii=False)
            print(f"✓ 性能报告已保存: {perf_report}")

        # 生成HTML报告
        from src.visualization import PerformanceDashboard
        dashboard = PerformanceDashboard()
        if 'metrics' in self.results:
            dashboard.update_metrics('Hybrid', self.results['metrics'])
        dashboard.generate_report(str(self.output_dir / "report.html"))

        print("✓ 所有报告完成")

    def _extract_metrics(self, metrics: Dict) -> Dict:
        """提取简化的指标"""
        return {
            'accuracy': metrics.get('accuracy', 0),
            'precision': metrics.get('precision_macro', 0),
            'recall': metrics.get('recall_macro', 0),
            'f1': metrics.get('f1_macro', 0),
            'auc': metrics.get('auc', None)
        }

    def run_demo(self):
        """运行完整演示流程"""
        print("\n" + "=" * 60)
        print("运行完整演示流程")
        print("=" * 60)

        # 检查数据文件
        traffic_csv = self.data_dir / "traffic.csv"
        rtt_csv = self.data_dir / "rtt.csv"

        if not traffic_csv.exists():
            print("提示: 未找到traffic.csv，将创建演示用模拟数据")
            self._create_demo_data()
            traffic_csv = self.data_dir / "demo_traffic.csv"
            rtt_csv = self.data_dir / "demo_rtt.csv"

        # 执行流程
        try:
            # 数据融合
            merged_csv = self.add_rtt_features(
                str(traffic_csv),
                str(rtt_csv)
            )

            # 异常检测
            print("\n选择算法: 1)传统方法对比  2)集成检测  3)混合方法 (默认: 3)")
            self.run_detection(merged_csv, algorithm='hybrid')

            # 生成报告
            self.generate_reports()

            print("\n" + "=" * 60)
            print("演示完成！")
            print("查看结果: ./results/")
            print("=" * 60)

        except Exception as e:
            print(f"\n演示失败: {e}")
            import traceback
            traceback.print_exc()

    def _create_demo_data(self):
        """创建演示数据"""
        print("创建演示数据...")

        np.random.seed(42)

        # 演示流量数据
        n_samples = 1000
        n_devices = 5

        data = {
            'class_label': np.random.randint(0, n_devices, n_samples),
            'device_name': [f"device_{i}" for i in np.random.randint(0, n_devices, n_samples)],
            'ip_src': [f"192.168.137.{i+10}" for i in np.random.randint(0, n_devices, n_samples)],
            'ip_dst': ['192.168.137.1'] * n_samples,
        }

        # 添加特征
        for i in range(20):
            data[f'feature_{i}'] = np.random.randn(n_samples) + np.random.randint(0, 5) * 0.5

        df = pd.DataFrame(data)
        df.to_csv(self.data_dir / "demo_traffic.csv", index=False)

        # 演示RTT数据
        rtt_data = []
        for i in range(n_devices):
            rtt_data.append([f"device_{i}"] + list(np.random.normal(50 + i * 5, 5, 20)))

        rtt_df = pd.DataFrame(rtt_data)
        rtt_df.to_csv(self.data_dir / "demo_rtt.csv", header=False, index=False)

        print("✓ 演示数据创建完成")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="多模态网络流量异常检测系统")
    parser.add_argument('--mode', type=str, default='demo',
                       choices=['demo', 'pcap', 'csv', 'info'],
                       help='运行模式: demo(演示), pcap(处理pcap), csv(直接处理csv), info(系统信息)')
    parser.add_argument('--pcap', type=str, help='PCAP文件路径')
    parser.add_argument('--tshark', type=str, default='D:/Wireshark/tshark.exe', help='tshark路径')
    parser.add_argument('--csv', type=str, help='CSV文件路径')
    parser.add_argument('--algorithm', type=str, default='hybrid', help='算法: traditional, ensemble, hybrid')
    parser.add_argument('--data_dir', type=str, default='./data', help='数据目录')
    parser.add_argument('--output_dir', type=str, default='./results', help='输出目录')

    args = parser.parse_args()

    # 创建系统
    system = MultimodalAnomalyDetectionSystem(args.data_dir, args.output_dir)

    # 模式处理
    if args.mode == 'info':
        system.show_system_info()

    elif args.mode == 'demo':
        system.run_demo()

    elif args.mode == 'pcap':
        if not args.pcap:
            print("错误: 请指定--pcap参数")
            return

        # 步骤1: PCAP处理
        csv_file = system.preprocess_pcap(args.pcap, args.tshark)

        if csv_file and args.rtt_csv:
            # 步骤2: RTT融合
            merged = system.add_rtt_features(csv_file, args.rtt_csv)
            # 步骤3: 检测
            system.run_detection(merged, algorithm=args.algorithm)
            system.generate_reports()

    elif args.mode == 'csv':
        if not args.csv:
            print("错误: 请指定--csv参数")
            return

        system.run_detection(args.csv, algorithm=args.algorithm)
        system.generate_reports()

    print("\n完成！")


if __name__ == "__main__":
    main()
