# 基于多模态学习的网络流量异常检测系统



---



### 主要功能

1. **PCAP网络流量解析**: 从pcap文件中提取多维度网络特征
2. **主动特征采集**: RTT（往返时延）特征提取和分布建模
3. **多模态特征融合**: 结合被动流量特征和主动RTT特征
4. **异常检测算法**: 支持多种传统ML和深度学习异常检测算法
5. **模型训练与评估**: 完整的训练管道和性能评估
6. **数据可视化**: 丰富的图表和报告生成功能

### 系统架构

```
┌─────────────────────────────────────────────────┐
│          网络流量数据 (PCAP/CSV)                  │
└──────────────┬──────────────────────────────────┘
               │
               v
┌─────────────────────────────────────────────────┐
│      1. 数据预处理模块 (preprocessing.py)         │
│    - 特征提取 / 清理 / 标准化                     │
└──────────────┬──────────────────────────────────┘
               │
    ┌──────────┴──────────┐
    v                     v
┌─────────────┐   ┌──────────────┐
│ 被动流量特征 │   │  主动RTT特征  │
│ (流量数据)   │   │  (时延采集)   │
└──────┬──────┘   └──────┬───────┘
       │                 │
       └────────┬────────┘
                v
┌─────────────────────────────────────────────────┐
│      2. 多模态融合模块 (multimodal_fusion.py)     │
│    - 特征级融合 / 决策级融合                      │
└──────────────┬──────────────────────────────────┘
               │
               v
┌─────────────────────────────────────────────────┐
│      3. 异常检测模块 (anomaly_detection.py)       │
│    - 孤立森林 / 单类SVM / LOF                     │
│    - 自编码器 / 集成方法 / 混合方法               │
└──────────────┬──────────────────────────────────┘
               │
               v
┌─────────────────────────────────────────────────┐
│      4. 训练评估模块 (training.py)                │
│    - 交叉验证 / 超参数调优 / 模型持久化           │
└──────────────┬──────────────────────────────────┘
               │
               v
┌─────────────────────────────────────────────────┐
│      5. 可视化模块 (visualization.py)             │
│    - 结果展示 / 报告生成                          │
└─────────────────────────────────────────────────┘
```

## 目录结构

```
Traffic anomaly detection/
├── main.py                    # 主程序入口
├── requirements.txt          # Python依赖
├── README.md                 # 项目说明
│
├── 核心模块 (./src/)
│   ├── preprocessing.py      # 数据预处理
│   ├── rtt_features.py       # RTT特征提取
│   ├── multimodal_fusion.py  # 多模态融合
│   ├── anomaly_detection.py  # 异常检测算法
│   ├── training.py           # 模型训练评估
│   └── visualization.py      # 数据可视化
│
├── 基础模块 (./)
│   ├── PcapParser_v2.py      # PCAP解析器
│   ├── DeviceMap_v2.py       # 设备映射
│   ├── ServiceStruct.py      # 数据结构定义
│   └── Samples.py            # RTT采样
│
├── 数据目录 (./data/)
│   ├── raw/                  # 原始数据
│   ├── parsed/               # 解析后的特征
│   ├── merged/               # 融合后的数据
│   └── results/              # 运行结果
│
└── 输出目录 (./results/)
    ├── models/               # 模型文件
    ├── figures/              # 图表
    └── logs/                 # 日志
```

## 快速开始

### 环境要求

- Python 3.8+
- pip, git
- Windows/Linux/macOS

### 安装依赖

```bash
cd "C:\Users\Administrator\Desktop\网测\aa"

# 安装Python依赖
pip install -r requirements.txt

# 可选：安装可视化库（如果还没有安装）
pip install matplotlib seaborn plotly

# 可选：安装深度学习库（如需要自编码器）
pip install torch tensorflow  # 或 tensorflow-cpu
```

### 安装Wireshark（用于PCAP解析）

1. 下载并安装 [Wireshark](https://www.wireshark.org/)
2. 确保 `tshark.exe` 在以下位置：
   - Windows: `D:/Wireshark/tshark.exe` (默认路径)
   - 如果安装在其他位置，需要在运行时指定路径

### 运行演示程序

```bash
# 运行完整演示（使用模拟数据）
python main.py --mode demo

# 查看系统信息
python main.py --mode info
```

## 使用方法

### 方式1: 演示模式（推荐）

```bash
python main.py --mode demo
```

系统将自动生成模拟数据，执行完整的异常检测流程，并保存结果到 `./results/`。

### 方式2: 处理PCAP文件

```bash
python main.py --mode pcap \
  --pcap "path/to/your/data.pcapng" \
  --tshark "D:/Wireshark/tshark.exe" \
  --rtt_csv "path/to/rtt/data.csv" \
  --algorithm hybrid
```

### 方式3: 处理CSV文件（已有特征数据）

```bash
python main.py --mode csv \
  --csv "path/to/your/features.csv" \
  --algorithm hybrid
```

### 方式4: 获取系统信息

```bash
python main.py --mode info
```

## 数据格式

### 1. 流量特征CSV格式

```
class_label,device_name,ip_src,ip_dst,ip_len,ip_chk,...,[28个特征]
0,Midea_FD_0476,192.168.137.240,192.168.137.1,64,0x1234,...
1,yeelink-light-color8,192.168.137.61,192.168.137.1,128,0x5678,...
...
```

### 2. RTT数据格式（无表头）

```
device_name,rtt1,rtt2,rtt3,...,rtt20
MiAiSoundbox-L05C,45.2,48.1,43.5,...,52.3
Yeelight-Light,30.1,29.8,31.2,...,33.5
...
```

### 3. PCAP文件

支持标准的 `.pcap` 和 `.pcapng` 格式。

## 核心算法

### 被动特征（流量数据）
- IP层: 长度、TTL、校验和、标志位等
- TCP层: 端口、长度、窗口大小、校验和等
- UDP层: 端口、长度、校验和等
- TLS层: 记录长度

### 主动特征（RTT时延）
- RTT分布统计特征
- 时延概率分布
- 时间序列特征

### 融合策略
- **特征级融合**: 直接拼接或加权拼接
- **PCA降维**: 特征选择与融合
- **注意力机制**: 自适应权重

### 检测算法
- **传统方法**:
  - 孤立森林 (Isolation Forest)
  - 单类SVM (One-Class SVM)
  - 局部异常因子 (LOF)
- **深度学习**:
  - 自编码器 (Autoencoder)
- **集成方法**:
  - 多模型投票
  - 混合分类器

## 配置和自定义

### 算法选择

在 `main.py` 中修改：

```python
# 使用传统算法对比
system.run_detection(data_path, algorithm='traditional')

# 使用集成方法
system.run_detection(data_path, algorithm='ensemble')

# 使用混合方法（推荐）
system.run_detection(data_path, algorithm='hybrid')
```

### 超参数调优

在 `src/anomaly_detection.py` 中修改模型参数：

```python
# 孤立森林参数
detector = TraditionalAnomalyDetection(
    'isolation_forest',
    n_estimators=100,
    contamination=0.1,
    max_samples='auto'
)
```

### 特征选择

在 `src/preprocessing.py` 中：

```python
# 指定使用的特征列
preprocessor = DataPreprocessor(feature_columns=list(range(0, 28)))
```

## 结果输出

运行后，结果保存在 `./results/` 目录：

```
results/
├── models/
│   └── hybrid_model.pkl          # 训练好的模型
├── figures/
│   ├── confusion_matrix.png      # 混淆矩阵
│   ├── anomaly_dist.png          # 异常分布
│   ├── comparison.png            # 模型对比
│   └── ...
├── evaluation/
│   └── Hybrid_metrics.json       # 详细指标
├── performance_report.json       # 性能报告
└── report.html                   # HTML报告
```

### 性能指标

系统输出以下指标：
- Accuracy (准确率)
- Precision (精确率)
- Recall (召回率)
- F1-Score (F1分数)
- AUC-ROC (ROC曲线下面积)
- 混淆矩阵
- 按类别详细指标

## 代码模块说明

| 模块 | 功能 | 主要类/函数 |
|------|------|-------------|
| `DeviceMap_v2.py` | 设备映射和管理 | `device_map`, `get_device_info()` |
| `ServiceStruct.py` | 数据结构定义 | `IpParams`, `TcpParams`, `PacketFeatures` |
| `PcapParser_v2.py` | PCAP文件解析 | `PcapParserAdvanced` |
| `preprocessing.py` | 数据预处理 | `DataPreprocessor`, `load_and_preprocess()` |
| `rtt_features.py` | RTT特征提取 | `RTTAnalyzer`, `merge_rtt_features_with_traffic()` |
| `multimodal_fusion.py` | 多模态融合 | `MultiModalFusion`, `HierarchicalFusion` |
| `anomaly_detection.py` | 异常检测 | `TraditionalAnomalyDetection`, `EnsembleAnomalyDetector` |
| `training.py` | 模型训练评估 | `ModelTrainer`, `ModelEvaluator`, `ModelPersistence` |
| `visualization.py` | 数据可视化 | `TrafficVisualizer`, `AnomalyResultVisualizer` |
| `main.py` | 主程序入口 | `MultimodalAnomalyDetectionSystem` |

## 已知问题和注意事项

### 1. PCAP解析依赖
- 需要安装 Wireshark 和 tshark
- 大型PCAP文件可能导致内存不足，建议分片处理

### 2. 深度学习依赖
- TensorFlow/PyTorch是可选的
- 如果未安装，系统将使用传统ML方法

### 3. 数据质量
- RTT数据需要足够的样本量（建议>100个）
- 流量特征需要平衡的类别分布

### 4. Windows路径
- 注意使用正斜杠 `/` 或双反斜杠 `\\`
- 示例: `D:/Wireshark/tshark.exe`

## 问题排查

### 问题1: "tshark未找到"
**解决**: 确认Wireshark安装路径，使用 `--tshark` 参数指定

### 问题2: "pyshark导入错误"
**解决**: `pip install pyshark`

### 问题3: "可视化不显示"
**解决**: 安装相关库: `pip install matplotlib seaborn plotly`

### 问题4: "内存不足"
**解决**: 减少数据量或使用分块处理

## 性能优化建议

1. **使用PCA降维**: 减少特征维度
2. **抽样训练**: 使用小样本进行快速验证
3. **并行计算**: 设置 `n_jobs=-1` 使用多核
4. **模型缓存**: 保存训练好的模型，快速复用

## 扩展开发

### 添加新的异常检测算法

在 `anomaly_detection.py` 中：

```python
class CustomDetector:
    def __init__(self, params):
        # 初始化
        pass

    def fit(self, X):
        # 训练
        pass

    def predict(self, X):
        # 预测
        pass
```

### 添加新的特征提取器

在 `preprocessing.py` 中：

```python
def extract_custom_features(pcap_data):
    # 提取自定义特征
    return features
```


