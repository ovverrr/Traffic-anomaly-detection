"""
设备映射模块 - 将IP地址映射到具体的IoT设备信息



包含：
1. IP到设备的映射关系
2. 设备类别定义
3. 设备管理工具函数
"""

from typing import Dict, List, Optional, Tuple

# 设备类别定义
DEVICE_CLASSES = {
    0: "环境控制设备",  # 加湿器等
    1: "照明设备",     # 灯泡等
    2: "安防设备",     # 门铃、传感器等
    3: "插座设备",     # 智能插座
    4: "音箱设备",     # 智能音箱
    5: "摄像头设备",   # 摄像头
}

# 详细的设备映射表
device_map = {
    "192.168.137.240": {
        "name": "美的加湿器",
        "value": "midea_fd_0476",
        "class": 0,
        "type": "humidifier",
        "brand": "Midea"
    },
    "192.168.137.61": {
        "name": "Yeelight LED灯泡1S(彩光版本)",
        "value": "yeelink-light-color8_mibt51DC",
        "class": 1,
        "type": "light_bulb",
        "brand": "Yeelight"
    },
    "192.168.137.82": {
        "name": "linptech自发电WiFi门铃",
        "value": "linp-doorbell-g04_mibt17DB",
        "class": 2,
        "type": "doorbell",
        "brand": "Linptech"
    },
    "192.168.137.29": {
        "name": "三思全彩灯泡",
        "value": "Sansi:Lamp:C21BB-10W-RGB",
        "class": 1,
        "type": "light_bulb",
        "brand": "Sansi"
    },
    "192.168.137.2": {
        "name": "智能插座 Gosund CP1",
        "value": "cuco-plug-cp1_miap24E7",
        "class": 3,
        "type": "smart_plug",
        "brand": "Gosund"
    },
    "192.168.137.93": {
        "name": "米家智能插座2 蓝牙网关版",
        "value": "chuangmi-plug-212a01_mibtA962",
        "class": 3,
        "type": "smart_plug",
        "brand": "Xiaomi"
    },
    "192.168.137.10": {
        "name": "小爱音箱Play",
        "value": "MiAiSoundbox-L05C",
        "class": 4,
        "type": "smart_speaker",
        "brand": "Xiaomi"
    },
    "192.168.137.125": {
        "name": "荧飞智能高清摄像机",
        "value": "yingfei",
        "class": 5,
        "type": "camera",
        "brand": "Yingfei"
    },
    "192.168.137.131": {
        "name": "荧飞智能高清摄像机",
        "value": "yingfei",
        "class": 5,
        "type": "camera",
        "brand": "Yingfei"
    },
    "192.168.137.20": {
        "name": "海雀AI全景摄像头",
        "value": "haique",
        "class": 5,
        "type": "camera",
        "brand": "Haique"
    },
    "192.168.137.99": {
        "name": "海雀AI全景摄像头",
        "value": "haique",
        "class": 5,
        "type": "camera",
        "brand": "Haique"
    },
    "192.168.137.92": {
        "name": "小米智能摄像机(标准版2K)",
        "value": "xiaomi_camera2k",
        "class": 5,
        "type": "camera",
        "brand": "Xiaomi"
    },
    "192.168.137.83": {
        "name": "小米智能摄像机(标准版2K)",
        "value": "xiaomi_camera2k",
        "class": 5,
        "type": "camera",
        "brand": "Xiaomi"
    },
    "192.168.137.25": {
        "name": "华为AI音箱2e",
        "value": "HUAWEI-AI-Speaker",
        "class": 4,
        "type": "smart_speaker",
        "brand": "Huawei"
    },
    "192.168.137.107": {
        "name": "华为AI音箱2e",
        "value": "HUAWEI-AI-Speaker",
        "class": 4,
        "type": "smart_speaker",
        "brand": "Huawei"
    },
    "192.168.137.186": {
        "name": "小米AI音箱(第二代)",
        "value": "MiAiSoundbox-L1",
        "class": 4,
        "type": "smart_speaker",
        "brand": "Xiaomi"
    },
    "192.168.137.250": {
        "name": "小米AI音箱(第二代)",
        "value": "MiAiSoundbox-L1",
        "class": 4,
        "type": "smart_speaker",
        "brand": "Xiaomi"
    },
}

# 反向映射缓存
value_to_ip = {v["value"]: ip for ip, v in device_map.items()}
ip_to_value = {ip: v["value"] for ip, v in device_map.items()}


def get_device_info(ip: str) -> Optional[Dict]:
    """根据IP地址获取设备信息"""
    return device_map.get(ip)


def get_device_by_value(value: str) -> Optional[str]:
    """根据设备值获取IP地址"""
    return value_to_ip.get(value)


def get_device_class_name(class_idx: int) -> str:
    """获取类别名称"""
    return DEVICE_CLASSES.get(class_idx, "未知类别")


def get_all_ips() -> List[str]:
    """获取所有已知IP地址列表"""
    return list(device_map.keys())


def get_all_device_values() -> List[str]:
    """获取所有设备值列表"""
    return list(value_to_ip.keys())


def get_devices_by_class(class_idx: int) -> List[str]:
    """获取指定类别的所有设备IP"""
    return [ip for ip, info in device_map.items() if info["class"] == class_idx]


def get_devices_by_type(device_type: str) -> List[str]:
    """按设备类型筛选"""
    return [ip for ip, info in device_map.items() if info["type"] == device_type]


def get_devices_by_brand(brand: str) -> List[str]:
    """按品牌筛选"""
    return [ip for ip, info in device_map.items() if info["brand"] == brand]


def classify_device(ip: str) -> int:
    """
    根据IP地址获取设备类别

    Args:
        ip: IP地址

    Returns:
        类别索引，-1表示未知
    """
    info = device_map.get(ip)
    return info["class"] if info else -1


def get_device_name(ip: str) -> str:
    """
    根据IP地址获取设备名称

    Args:
        ip: IP地址

    Returns:
        设备名称，"none"表示未知
    """
    info = device_map.get(ip)
    return info["value"] if info else "none"


def print_device_summary():
    """打印设备统计摘要"""
    print("=" * 70)
    print("设备统计摘要")
    print("=" * 70)

    total_devices = len(device_map)
    print(f"总设备数: {total_devices}")
    print()

    # 按类别统计
    print("按类别统计:")
    for class_idx, class_name in DEVICE_CLASSES.items():
        devices = get_devices_by_class(class_idx)
        print(f"  {class_name}: {len(devices)} 台")
        for ip in devices:
            info = device_map[ip]
            print(f"    - {info['name']}")
    print()

    # 按品牌统计
    print("按品牌统计:")
    brands = {}
    for ip, info in device_map.items():
        brand = info['brand']
        brands[brand] = brands.get(brand, 0) + 1
    for brand, count in sorted(brands.items()):
        print(f"  {brand}: {count} 台")
    print("=" * 70)


def get_summary_stats() -> Dict[str, Any]:
    """获取统计信息"""
    stats = {
        "total_devices": len(device_map),
        "num_classes": len(DEVICE_CLASSES),
        "class_distribution": {},
        "brand_distribution": {},
        "type_distribution": {}
    }

    # 类别分布
    for class_idx in DEVICE_CLASSES:
        count = len(get_devices_by_class(class_idx))
        if count > 0:
            stats["class_distribution"][class_idx] = {
                "name": DEVICE_CLASSES[class_idx],
                "count": count
            }

    # 品牌分布
    brands = {}
    for ip, info in device_map.items():
        brand = info['brand']
        brands[brand] = brands.get(brand, 0) + 1
    stats["brand_distribution"] = brands

    # 类型分布
    types = {}
    for ip, info in device_map.items():
        dtype = info['type']
        types[dtype] = types.get(dtype, 0) + 1
    stats["type_distribution"] = types

    return stats


if __name__ == "__main__":
    # 运行测试
    print_device_summary()

    print("\n枚举所有可用设备:")
    for ip in get_all_ips():
        info = device_map[ip]
        class_name = get_device_class_name(info['class'])
        print(f"  {ip:16} -> {info['name']:25} [{class_name}]")

    print("\n测试查询功能:")
    test_ip = "192.168.137.10"
    print(f"IP {test_ip} 的设备信息: {get_device_info(test_ip)}")
    print(f"设备类别: {get_device_class_name(classify_device(test_ip))}")

    # 获取统计
    stats = get_summary_stats()
    print(f"\n统计字典: {stats}")
