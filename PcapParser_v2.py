"""
PCAP解析模块 - 将pcap文件转换为CSV特征文件

功能：
1. pcap文件分割
2. 数据包特征提取 (IP, TCP, UDP, TLS层)
3. 设备识别和分类
4. CSV格式输出


"""

import os
import sys
import csv
import time
from typing import List, Tuple, Dict, Optional
from pathlib import Path

# 尝试导入必要的库，提供优雅降级
try:
    import pyshark
except ImportError:
    print("警告: pyshark 未安装，PCAP解析功能将受限")
    print("请运行: pip install pyshark")

try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False

from ServiceStruct import IpParams, TcpParams, UdpParams, TlsParams, PacketFeatures, FEATURE_NAMES
import DeviceMap_v2 as DeviceMap


class PcapParserAdvanced:
    """高级PCAP解析器，支持多协议特征提取"""

    def __init__(self,
                 pcap_path: Optional[str] = None,
                 tshark_path: Optional[str] = None,
                 target_csv_dir: Optional[str] = None,
                 base_filter: str = 'ip') -> None:
        """
        初始化解析器

        Args:
            pcap_path: PCAP文件路径
            tshark_path: tshark可执行文件路径 (Windows需要)
            target_csv_dir: 输出CSV目录
            base_filter: 基础过滤器
        """
        self.pcap_path = pcap_path
        self.tshark_path = tshark_path
        self.target_csv_dir = target_csv_dir
        self.base_filter = base_filter

        # 状态统计
        self.stats = {
            'total_packets': 0,
            'parsed_packets': 0,
            'skipped_packets': 0,
            'start_time': None,
            'end_time': None
        }

        self._setup_paths()

    def _setup_paths(self):
        """路径设置和验证"""
        if self.pcap_path:
            self.pcap_path = str(Path(self.pcap_path).as_posix())

        if self.target_csv_dir:
            self.target_csv_dir = str(Path(self.target_csv_dir).as_posix())
            Path(self.target_csv_dir).mkdir(parents=True, exist_ok=True)

        if self.tshark_path and not Path(self.tshark_path).exists():
            print(f"警告: tshark路径不存在: {self.tshark_path}")

    def split_pcap(self,
                   pcap_path: Optional[str] = None,
                   output_dir: Optional[str] = None,
                   packets_per_file: int = 10000) -> List[str]:
        """
        分割大型PCAP文件为多个小文件

        Args:
            pcap_path: 输入PCAP路径
            output_dir: 输出目录
            packets_per_file: 每个文件的包数

        Returns:
            分割后的文件路径列表
        """
        import subprocess

        in_file = pcap_path or self.pcap_path
        out_dir = output_dir or self.target_csv_dir or './data/split'

        if not in_file:
            raise ValueError("必须指定pcap_path")

        Path(out_dir).mkdir(parents=True, exist_ok=True)

        print(f"正在分割PCAP文件: {in_file}")
        print(f"每文件包数: {packets_per_file}")
        print(f"输出目录: {out_dir}")

        cmd = ["editcap", "-c", str(packets_per_file), in_file,
               str(Path(out_dir) / "split")]

        try:
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode == 0:
                # 获取生成的文件列表
                split_files = sorted(Path(out_dir).glob("split*.pcap*"))
                print(f"分割完成，生成 {len(split_files)} 个文件")
                return [str(f) for f in split_files]
            else:
                print(f"分割失败: {result.stderr}")
                return []
        except Exception as e:
            print(f"执行分割时出错: {e}")
            print("提示: editcap 可能需要安装 Wireshark")
            return []

    def extract_features(self, pkt) -> Optional[PacketFeatures]:
        """
        从数据包中提取特征

        Args:
            pkt: pyshark数据包对象

        Returns:
            PacketFeatures对象，失败则返回None
        """
        try:
            features = PacketFeatures()

            # 提取IP层特征
            if 'ip' in pkt:
                ip_pkt = pkt.ip
                features.ip_src = ip_pkt.src
                features.ip_dst = ip_pkt.dst

                # 设备识别
                features.class_label = DeviceMap.classify_device(features.ip_src)
                if features.class_label == -1:
                    features.class_label = DeviceMap.classify_device(features.ip_dst)

                features.device_name = DeviceMap.get_device_name(features.ip_src) if features.ip_src in DeviceMap.get_all_ips() else DeviceMap.get_device_name(features.ip_dst)

                # IP特征
                ip_features = [
                    int(ip_pkt.len) if ip_pkt.len else 0,
                    int(ip_pkt.checksum, 16) if ip_pkt.checksum else 0,
                    int(ip_pkt.version) if ip_pkt.version else 4,
                    int(ip_pkt.ttl) if ip_pkt.ttl else 0,
                    int(ip_pkt.flags_df) if ip_pkt.flags_df else 0,
                    int(ip_pkt.flags_mf) if ip_pkt.flags_mf else 0,
                    int(ip_pkt.flags_rb) if ip_pkt.flags_rb else 0,
                    int(ip_pkt.dsfield_dscp) if ip_pkt.dsfield_dscp else 0,
                    int(ip_pkt.dsfield_ecn) if ip_pkt.dsfield_ecn else 0,
                ]
                features.features.extend(ip_features)
            else:
                features.features.extend([0] * 9)

            # 提取TCP层特征
            if 'tcp' in pkt:
                tcp_pkt = pkt.tcp
                tcp_features = [
                    int(tcp_pkt.srcport) if tcp_pkt.srcport else 0,
                    int(tcp_pkt.dstport) if tcp_pkt.dstport else 0,
                    int(tcp_pkt.len) if tcp_pkt.len else 0,
                    int(tcp_pkt.checksum, 16) if tcp_pkt.checksum else 0,
                    int(tcp_pkt.window_size) if tcp_pkt.window_size else 0,
                    self._get_payload_sum(tcp_pkt.payload) if hasattr(tcp_pkt, 'payload') and tcp_pkt.payload else 0,
                    float(tcp_pkt.time_delta) if tcp_pkt.time_delta else 0,
                    float(tcp_pkt.time_relative) if tcp_pkt.time_relative else 0,
                ]
                features.features.extend(tcp_features)
            else:
                features.features.extend([0] * 8)

            # 提取UDP层特征
            if 'udp' in pkt:
                udp_pkt = pkt.udp
                udp_features = [
                    int(udp_pkt.srcport) if udp_pkt.srcport else 0,
                    int(udp_pkt.dstport) if udp_pkt.dstport else 0,
                    int(udp_pkt.length) if udp_pkt.length else 0,
                    int(udp_pkt.checksum, 16) if udp_pkt.checksum else 0,
                    self._get_payload_sum(udp_pkt.payload) if udp_pkt.payload else 0,
                    float(udp_pkt.time_delta) if udp_pkt.time_delta else 0,
                    float(udp_pkt.time_relative) if udp_pkt.time_relative else 0,
                ]
                features.features.extend(udp_features)
            else:
                features.features.extend([0] * 7)

            # 提取TLS层特征
            if 'tls' in pkt:
                tls_pkt = pkt.tls
                tls_len = 0
                if hasattr(tls_pkt, 'record_length') and tls_pkt.record_length:
                    try:
                        tls_len = int(tls_pkt.record_length)
                    except:
                        tls_len = 0
                features.features.append(tls_len)
            else:
                features.features.append(0)

            # 设置时间戳
            if hasattr(pkt, 'sniff_time'):
                features.timestamp = pkt.sniff_time
            elif hasattr(pkt, 'frame_info') and hasattr(pkt.frame_info, 'time'):
                features.timestamp = pkt.frame_info.time

            return features

        except Exception as e:
            print(f"特征提取错误: {e}")
            return None

    def _get_payload_sum(self, payload: str) -> int:
        """计算payload的前4字节的十六进制和"""
        if not payload:
            return 0
        try:
            # 以冒号分隔的十六进制字符串，取前4个
            bytes_list = payload.split(':')[:4]
            return sum(int(b, 16) for b in bytes_list if b)
        except:
            return 0

    def parse_single(self, pcap_path: str, output_csv: str) -> bool:
        """
        解析单个PCAP文件到CSV

        Args:
            pcap_path: 输入PCAP路径
            output_csv: 输出CSV路径

        Returns:
            是否成功
        """
        if not Path(pcap_path).exists():
            print(f"文件不存在: {pcap_path}")
            return False

        print(f"正在解析: {pcap_path}")
        print(f"输出到: {output_csv}")

        # 检查pyshark是否可用
        try:
            pyshark
        except NameError:
            print("错误: pyshark未安装，无法解析PCAP文件")
            print("请运行: pip install pyshark")
            return False

        self.stats['start_time'] = time.time()

        total_count = 0
        success_count = 0

        try:
            # 创建目录
            Path(output_csv).parent.mkdir(parents=True, exist_ok=True)

            # 写入CSV头部
            with open(output_csv, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(FEATURE_NAMES)

            # 读取并处理数据包
            cap = pyshark.FileCapture(
                input_file=pcap_path,
                tshark_path=self.tshark_path,
                only_summaries=False,
                display_filter=self.base_filter
            )

            # 处理进度显示
            if TQDM_AVAILABLE:
                # 由于无法预知总数，仅显示处理计数
                for packet in cap:
                    total_count += 1
                    features = self.extract_features(packet)
                    if features and features.features and len(features.features) == 28:
                        success_count += 1
                        self._append_to_csv(output_csv, features)
                    if total_count % 1000 == 0:
                        print(f"已处理: {total_count} 个包, 成功: {success_count}")
            else:
                for packet in cap:
                    total_count += 1
                    features = self.extract_features(packet)
                    if features and features.features and len(features.features) == 28:
                        success_count += 1
                        self._append_to_csv(output_csv, features)
                    if total_count % 1000 == 0:
                        print(f"已处理: {total_count} 个包, 成功: {success_count}")

            cap.close()

            self.stats['end_time'] = time.time()
            self.stats['total_packets'] = total_count
            self.stats['parsed_packets'] = success_count
            self.stats['skipped_packets'] = total_count - success_count

            print(f"\n处理完成!")
            print(f"总包数: {total_count}")
            print(f"成功解析: {success_count}")
            print(f"跳过: {total_count - success_count}")
            print(f"耗时: {self.stats['end_time'] - self.stats['start_time']:.2f}秒")

            return success_count > 0

        except Exception as e:
            print(f"解析PCAP时发生错误: {e}")
            import traceback
            traceback.print_exc()
            return False

    def _append_to_csv(self, csv_path: str, features: PacketFeatures):
        """追加特征到CSV文件"""
        # 构造CSV行数据
        row = [features.class_label, features.device_name, features.ip_src, features.ip_dst]
        row.extend(features.features)

        with open(csv_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(row)

    def parse_batch(self, pcap_files: List[str], output_dir: str) -> List[str]:
        """
        批量解析多个PCAP文件

        Args:
            pcap_files: PCAP文件列表
            output_dir: 输出目录

        Returns:
            生成的CSV文件列表
        """
        output_csvs = []

        for i, pcap_file in enumerate(pcap_files):
            csv_filename = Path(pcap_file).stem + f"_{i}.csv"
            csv_path = str(Path(output_dir) / csv_filename)

            if self.parse_single(pcap_file, csv_path):
                output_csvs.append(csv_path)

        return output_csvs

    def get_statistics(self) -> Dict:
        """获取解析统计信息"""
        return self.stats.copy()


if __name__ == "__main__":
    # 测试示例
    parser = PcapParserAdvanced(
        tshark_path="D:/Wireshark/tshark.exe"  # Windows示例
    )

    # 测试代码
    test_pcap = "./data/test.pcapng"
    output_dir = "./data/parsed"

    if Path(test_pcap).exists():
        print("测试模式: 解析单个文件")
        output_csv = str(Path(output_dir) / "test_output.csv")
        parser.parse_single(test_pcap, output_csv)
    else:
        print("测试文件不存在，进入交互模式")
        print("请在主程序中调用 PcapParserAdvanced 类")
