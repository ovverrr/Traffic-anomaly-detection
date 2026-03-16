"""
RTT主动特征采集模块

功能：
1. RTT数据采集和统计分析
2. RTT分布建模
3. 特征生成
4. 可视化分析


"""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Tuple
from pathlib import Path
import json
import pickle

# 尝试导入可视化库，提供优雅降级
try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    MPL_AVAILABLE = True
except ImportError:
    MPL_AVAILABLE = False

import sys
sys.path.append('..')
from DeviceMap_v2 import device_map, DEVICE_CLASSES


class RTTDistribution:
    """RTT分布模型类"""

    def __init__(self, timeout: int = 120, step: int = 10, prob: Optional[np.ndarray] = None):
        self.timeout = timeout
        self.step = step
        self.prob = prob
        self.bins = None
        self.counts = None

    def set(self, timeout: int, step: int, prob: np.ndarray):
        self.timeout = timeout
        self.step = step
        self.prob = prob

    def get_intervals(self) -> List[List[float]]:
        """获取区间列表"""
        left_pts = np.arange(0, self.timeout + 0.1, self.step)
        intervals = []
        for i in range(len(left_pts) - 1):
            intervals.append([left_pts[i], left_pts[i + 1]])
        return intervals

    def sample(self, size: int = 10) -> List[float]:
        """
        根据分布采样RTT值

        Args:
            size: 采样数量

        Returns:
            RTT值列表
        """
        if self.prob is None:
            return [self.timeout / 2] * size

        intervals = self.get_intervals()
        interval_indices = np.arange(len(intervals))

        # 根据概率选择区间
        sampled_intervals = np.random.choice(interval_indices, p=self.prob, size=size, replace=True)

        # 在每个区间内均匀采样
        samples = []
        for idx in sampled_intervals:
            interval = intervals[int(idx)]
            samples.append(np.random.uniform(interval[0], interval[1]))

        return samples

    def to_dict(self) -> Dict:
        return {
            'timeout': self.timeout,
            'step': self.step,
            'prob': self.prob.tolist() if self.prob is not None else None
        }

    @classmethod
    def from_dict(cls, data: Dict):
        dist = cls()
        dist.timeout = data['timeout']
        dist.step = data['step']
        dist.prob = np.array(data['prob']) if data['prob'] else None
        return dist


class RTTAnalyzer:
    """RTT分析器"""

    def __init__(self, device_mapping: Optional[Dict] = None):
        self.device_map = device_mapping or DEVICE_CLASSES
        self.rtt_data = {}  # device_name -> rtt_list
        self.distributions = {}  # class_idx -> RTTDistribution
        self.stats = {}

    def load_from_file(self, file_path: str, has_header: bool = False) -> bool:
        """
        从CSV文件加载RTT数据

        Args:
            file_path: 文件路径
            has_header: 是否包含表头

        Returns:
            是否成功加载
        """
        if not Path(file_path).exists():
            print(f"文件不存在: {file_path}")
            return False

        df = pd.read_csv(file_path, header=0 if has_header else None)
        print(f"加载RTT数据: {df.shape}")

        # 假设第一列是设备名，后面是RTT值
        for idx, row in df.iterrows():
            device_name = str(row.iloc[0])
            rtt_values = row.iloc[1:].dropna().values
            if len(rtt_values) > 0:
                self.rtt_data[device_name] = rtt_values.astype(float)

        print(f"加载了 {len(self.rtt_data)} 个设备的RTT数据")
        return True

    def load_from_dict(self, rtt_dict: Dict[str, np.ndarray]):
        """从字典加载RTT数据"""
        self.rtt_data = {k: np.array(v) for k, v in rtt_dict.items()}
        print(f"加载了 {len(self.rtt_data)} 个设备的RTT数据")

    def fit_distributions(self, timeout: int = 120, bin_width: int = 10):
        """
        拟合RTT分布

        Args:
            timeout: 超时间隔
            bin_width: 分区宽度
        """
        print(f"拟合RTT分布，超时: {timeout}ms, 分区宽度: {bin_width}ms")

        # 按类别分组RTT数据
        class_rtt = {}
        for class_idx in DEVICE_CLASSES:
            devices = [v['value'] for v in device_map.values() if v['class'] == class_idx]
            class_rtt[class_idx] = []
            for device in devices:
                if device in self.rtt_data:
                    class_rtt[class_idx].extend(self.rtt_data[device])

        # 拟合每个类别的分布
        for class_idx, rtt_list in class_rtt.items():
            if len(rtt_list) == 0:
                continue

            # 过滤有效RTT值
            rtt_list = [r for r in rtt_list if 0 < r < timeout]
            if len(rtt_list) == 0:
                continue

            # 创建直方图
            bins = np.arange(0, timeout + 0.1, bin_width)
            counts, _ = np.histogram(rtt_list, bins=bins)

            # 归一化得到概率分布
            if counts.sum() > 0:
                prob = counts / counts.sum()
            else:
                prob = np.ones(len(counts)) / len(counts)

            dist = RTTDistribution(timeout, bin_width, prob)
            dist.counts = counts
            dist.bins = bins

            self.distributions[class_idx] = dist

            # 计算统计信息
            self.stats[class_idx] = {
                'mean': np.mean(rtt_list),
                'std': np.std(rtt_list),
                'min': np.min(rtt_list),
                'max': np.max(rtt_list),
                'median': np.median(rtt_list),
                'count': len(rtt_list)
            }

        print(f"拟合完成，覆盖 {len(self.distributions)} 个类别")

    def get_rtt_features(self, device_name: str, num_samples: int = 10) -> np.ndarray:
        """
        为指定设备生成RTT特征

        Args:
            device_name: 设备名称（value）
            num_samples: 采样数量

        Returns:
            RTT特征向量
        """
        # 查找设备类别
        device_class = None
        for ip, info in device_map.items():
            if info['value'] == device_name:
                device_class = info['class']
                break

        if device_class is None:
            print(f"未知设备: {device_name}")
            return np.array([0] * num_samples)

        # 使用对应类别的分布进行采样
        if device_class in self.distributions:
            dist = self.distributions[device_class]
            # 如果该设备有真实RTT数据，以其统计数据为基础
            if device_name in self.rtt_data:
                real_rtt = self.rtt_data[device_name]
                if len(real_rtt) >= num_samples:
                    # 直接从真实数据中随机采样
                    samples = np.random.choice(real_rtt, size=num_samples, replace=True)
                else:
                    # 结合真实数据和分布
                    samples_from_real = np.random.choice(real_rtt, size=len(real_rtt), replace=True)
                    samples_from_dist = dist.sample(num_samples - len(real_rtt))
                    samples = np.concatenate([samples_from_real, samples_from_dist])
            else:
                # 使用分布采样
                samples = dist.sample(num_samples)
        else:
            # 没有分布数据，使用全局平均值
            global_mean = np.mean([rtt for rtt_list in self.rtt_data.values() for rtt in rtt_list])
            samples = [global_mean] * num_samples

        return np.array(samples)

    def get_combined_features(self, device_name: str, base_features: np.ndarray,
                              num_rtt_samples: int = 10) -> np.ndarray:
        """
        组合基础特征和RTT特征

        Args:
            device_name: 设备名称
            base_features: 原始特征向量
            num_rtt_samples: RTT采样数量

        Returns:
            组合后的特征向量
        """
        rtt_features = self.get_rtt_features(device_name, num_rtt_samples)
        combined = np.concatenate([base_features, rtt_features])
        return combined

    def export_distributions(self, output_path: str):
        """导出分布数据"""
        data = {
            'distributions': {k: v.to_dict() for k, v in self.distributions.items()},
            'stats': self.stats
        }
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"分布数据已导出到: {output_path}")

    def import_distributions(self, input_path: str):
        """导入分布数据"""
        with open(input_path, 'r') as f:
            data = json.load(f)
        self.distributions = {
            int(k): RTTDistribution.from_dict(v)
            for k, v in data['distributions'].items()
        }
        self.stats = {int(k): v for k, v in data['stats'].items()}
        print(f"已导入分布数据: {len(self.distributions)} 个类别")

    def plot_rtt_histogram(self, device_name: Optional[str] = None,
                          class_idx: Optional[int] = None,
                          bins: int = 50, figsize: Tuple[int, int] = (10, 6)):
        """绘制RTT直方图"""
        if not MPL_AVAILABLE:
            print("matplotlib未安装，跳过绘图")
            return

        plt.figure(figsize=figsize)

        if device_name and device_name in self.rtt_data:
            data = self.rtt_data[device_name]
            plt.hist(data, bins=bins, alpha=0.7, color='blue', edgecolor='black')
            plt.title(f"RTT分布: {device_name}")

        elif class_idx is not None and class_idx in DEVICE_CLASSES:
            # 获取该类别所有设备的RTT数据
            devices = [v['value'] for v in device_map.values() if v['class'] == class_idx]
            all_rtt = []
            for dev in devices:
                if dev in self.rtt_data:
                    all_rtt.extend(self.rtt_data[dev])

            if all_rtt:
                plt.hist(all_rtt, bins=bins, alpha=0.7, color='green', edgecolor='black')
                plt.title(f"RTT分布: {DEVICE_CLASSES[class_idx]} (类别 {class_idx})")
            else:
                print(f"类别 {class_idx} 没有RTT数据")
                return
        else:
            print("请指定device_name或class_idx")
            return

        plt.xlabel("RTT (ms)")
        plt.ylabel("频次")
        plt.grid(True, alpha=0.3)
        plt.show()

    def plot_comparison(self, class_indices: List[int], figsize: Tuple[int, int] = (12, 8)):
        """比较多个类别的RTT分布"""
        if not MPL_AVAILABLE:
            print("matplotlib未安装，跳过绘图")
            return

        plt.figure(figsize=figsize)

        for class_idx in class_indices:
            devices = [v['value'] for v in device_map.values() if v['class'] == class_idx]
            all_rtt = []
            for dev in devices:
                if dev in self.rtt_data:
                    all_rtt.extend(self.rtt_data[dev])

            if all_rtt:
                plt.hist(all_rtt, bins=50, alpha=0.5, label=f"{DEVICE_CLASSES[class_idx]}", density=True)

        plt.xlabel("RTT (ms)")
        plt.ylabel("密度")
        plt.title("不同设备类别的RTT分布对比")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()

    def print_stats(self):
        """打印统计信息"""
        print("=" * 60)
        print("RTT统计信息")
        print("=" * 60)

        for class_idx, stats in self.stats.items():
            class_name = DEVICE_CLASSES.get(class_idx, f"未知({class_idx})")
            print(f"{class_name}:")
            print(f"  均值: {stats['mean']:.2f}ms")
            print(f"  标准差: {stats['std']:.2f}ms")
            print(f"  范围: [{stats['min']:.2f}, {stats['max']:.2f}]")
            print(f"  中位数: {stats['median']:.2f}ms")
            print(f"  样本数: {stats['count']}")
            print()

        # 全局统计
        all_rtt = [rtt for rtt_list in self.rtt_data.values() for rtt in rtt_list]
        if all_rtt:
            print(f"全局统计:")
            print(f"  均值: {np.mean(all_rtt):.2f}ms")
            print(f"  标准差: {np.std(all_rtt):.2f}ms")
            print("=" * 60)


def merge_rtt_features_with_traffic(traffic_df: pd.DataFrame,
                                     rtt_analyzer: RTTAnalyzer,
                                     num_samples: int = 10) -> pd.DataFrame:
    """
    将RTT特征融合到流量数据中

    Args:
        traffic_df: 流量DataFrame (包含class_label和device_name)
        rtt_analyzer: RTT分析器
        num_samples: 每个样本的RTT采样数

    Returns:
        融合后的DataFrame
    """
    merged_rows = []

    for idx, row in traffic_df.iterrows():
        device_name = row['device_name']
        base_features = row.drop(['class_label', 'device_name']).values

        # 生成RTT特征
        rtt_features = rtt_analyzer.get_rtt_features(device_name, num_samples)

        # 创建新行
        new_row = {
            'class_label': row['class_label'],
            'device_name': device_name
        }

        # 添加原特征（使用原始名称）
        for i, val in enumerate(base_features):
            new_row[f'feat_{i}'] = val

        # 添加RTT特征
        for i, rtt_val in enumerate(rtt_features):
            new_row[f'rtt_{i}'] = rtt_val

        merged_rows.append(new_row)

    return pd.DataFrame(merged_rows)


if __name__ == "__main__":
    # 测试示例
    print("RTT特征模块测试")
    print("=" * 50)

    # 模拟RTT数据
    analyzer = RTTAnalyzer()

    # 模拟一些数据
    simulated_data = {
        'midea_fd_0476': np.random.normal(45, 5, 100),  # 加湿器
        'yeelink-light-color8_mibt51DC': np.random.normal(30, 3, 80),  # 灯泡
        'MiAiSoundbox-L05C': np.random.normal(55, 8, 120),  # 音箱
    }

    analyzer.load_from_dict(simulated_data)
    analyzer.fit_distributions(timeout=120, bin_width=10)
    analyzer.print_stats()

    # 测试采样
    print("\n采样测试:")
    samples = analyzer.get_rtt_features('MiAiSoundbox-L05C', 5)
    print(f"小米音箱RTT样本: {samples}")

    # 测试不存在的设备
    samples = analyzer.get_rtt_features('unknown_device', 5)
    print(f"未知设备RTT样本: {samples}")
