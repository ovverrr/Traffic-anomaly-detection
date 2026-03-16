"""
define the structures of protocols
most of the attributes are int, some are float
among these attributes, same are 2-value
for encoding of these protocols: 0 stands for not exists, 1 for exists


"""

from typing import Dict, List, Any, Optional
import numpy as np


class Params(object):
    """基础协议参数类"""
    def __init__(self) -> None:
        self.device_name_ = None  # str
        self.exist_ip_ = None     # int: 0 | 1
        self.exist_tcp_ = None    # int: 0 | 1
        self.exist_udp_ = None    # int: 0 | 1
        self.exist_tls_ = None    # int: 0 | 1

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {k: v for k, v in self.__dict__.items()}

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.to_dict()})"


class IpParams(Params):
    """IP协议参数"""
    def __init__(self) -> None:
        super().__init__()
        self.exist_ip_ = True
        self.ip_src_ = None              # 源IP地址
        self.ip_dst_ = None              # 目标IP地址
        self.ip_chk_ = None              # IP校验和
        self.ip_version_ = None          # IP版本
        self.ip_len_ = None              # IP包长度
        self.ip_ttl_ = None              # TTL
        self.ip_df_ = None               # Don't Fragment标志
        self.ip_mf_ = None               # More Fragments标志
        self.ip_rb_ = None               # Reserved标志
        self.ip_dscp_ = None             # DSCP (Differentiated Services Code Point)
        self.ip_ecn_ = None              # ECN (Explicit Congestion Notification)


class TcpParams(Params):
    """TCP协议参数"""
    def __init__(self) -> None:
        super().__init__()
        self.exist_tcp_ = True
        self.tcp_srcport_ = None         # 源端口
        self.tcp_dstport_ = None         # 目标端口
        self.tcp_chk_ = None             # TCP校验和
        self.tcp_load_ = None            # 负载(前缀和)
        self.tcp_len_ = None             # TCP长度
        self.tcp_winsize_ = None         # 窗口大小
        self.tcp_time_delta_ = None      # 时间间隔
        self.tcp_time_relative_ = None   # 相对时间
        self.tcp_flags_ = None           # TCP标志位
        self.tcp_seq_ = None             # 序列号
        self.tcp_ack_ = None             # 确认号


class UdpParams(Params):
    """UDP协议参数"""
    def __init__(self) -> None:
        super().__init__()
        self.exist_udp_ = True
        self.udp_srcport_ = None         # 源端口
        self.udp_dstport_ = None         # 目标端口
        self.udp_chk_ = None             # UDP校验和
        self.udp_load_ = None            # 负载(前缀和)
        self.udp_len_ = None             # UDP长度
        self.udp_time_delta_ = None      # 时间间隔
        self.udp_time_relative_ = None   # 相对时间


class TlsParams(Params):
    """TLS协议参数"""
    def __init__(self) -> None:
        super().__init__()
        self.exist_tls_ = True
        self.tls_len_ = None             # TLS记录长度
        self.tls_record_version_ = None  # TLS版本
        self.tls_record_content_type_ = None  # 内容类型


class PacketFeatures:
    """数据包特征集合类"""
    def __init__(self):
        self.class_label = -1            # 类别标签
        self.device_name = "none"        # 设备名称
        self.ip_src = None               # 源IP
        self.ip_dst = None               # 目标IP
        self.features = []               # 特征列表
        self.timestamp = None            # 时间戳

    def to_array(self) -> np.ndarray:
        """转换为numpy数组"""
        return np.array(self.features)

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'class_label': self.class_label,
            'device_name': self.device_name,
            'ip_src': self.ip_src,
            'ip_dst': self.ip_dst,
            'features': self.features,
            'timestamp': self.timestamp
        }


class TrafficSummary:
    """流量摘要统计信息"""
    def __init__(self):
        self.total_packets = 0
        self.total_bytes = 0
        self.protocol_distribution = {'TCP': 0, 'UDP': 0, 'ICMP': 0, 'OTHER': 0}
        self.device_flow = {}  # device -> packet count
        self.time_distribution = {}  # time bucket -> packet count

    def to_dict(self) -> Dict[str, Any]:
        return self.__dict__

# 全局特征名称映射（用于CSV列名）
FEATURE_NAMES = [
    'class_label', 'device_name', 'ip_src', 'ip_dst',
    'ip_len', 'ip_chk', 'ip_version', 'ip_ttl', 'ip_df', 'ip_mf',
    'ip_rb', 'ip_dscp', 'ip_ecn',
    'tcp_srcport', 'tcp_dstport', 'tcp_len', 'tcp_chk',
    'tcp_winsize', 'tcp_load', 'tcp_time_delta', 'tcp_time_relative',
    'udp_srcport', 'udp_dstport', 'udp_len', 'udp_chk',
    'udp_load', 'udp_time_delta', 'udp_time_relative',
    'tls_len'
]

# 协议特征数量
IP_FEATURE_COUNT = 11  # 从ip_len到ip_ecn (idx 4-14)
TCP_FEATURE_COUNT = 8  # 从tcp_srcport到tcp_time_relative (idx 13-20)
UDP_FEATURE_COUNT = 7  # 从udp_srcport到udp_time_relative (idx 21-27)
TLS_FEATURE_COUNT = 1  # tls_len (idx 28)



