"""
数据可视化模块

功能：
1. 流量数据可视化
2. 异常检测结果可视化
3. 多模态特征对比
4. 性能指标可视化

"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import json

# 可视化库
try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.subplots import make_subplots

    VIS_AVAILABLE = True
except ImportError:
    VIS_AVAILABLE = False
    print("警告: 可视化库未安装，请运行: pip install matplotlib seaborn plotly")

# 文件路径
import sys
sys.path.append('..')
from DeviceMap_v2 import DEVICE_CLASSES, device_map


class TrafficVisualizer:
    """流量数据可视化器"""

    def __init__(self, style: str = 'seaborn', figsize: Tuple[int, int] = (12, 8)):
        """
        Args:
            style: 绘图风格
            figsize: 默认图表大小
        """
        if VIS_AVAILABLE:
            plt.style.use(style)
            self.figsize = figsize
            self.colors = px.colors.qualitative.Set3

    def plot_feature_distribution(self, df: pd.DataFrame, feature_cols: List[str],
                                 by_class: bool = True, save_path: Optional[str] = None):
        """
        绘制特征分布
        """
        if not VIS_AVAILABLE:
            print("可视化库不可用")
            return

        n_features = len(feature_cols)
        n_cols = min(3, n_features)
        n_rows = (n_features + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
        axes = axes.flatten() if n_features > 1 else [axes]

        for idx, feature in enumerate(feature_cols):
            if idx >= len(axes):
                break

            ax = axes[idx]

            if by_class and 'class_label' in df.columns:
                # 按类别绘制
                for cls in sorted(df['class_label'].unique()):
                    subset = df[df['class_label'] == cls]
                    label = DEVICE_CLASSES.get(cls, f"Class {cls}")
                    ax.hist(subset[feature], bins=30, alpha=0.5, label=label)
                ax.legend()
            else:
                ax.hist(df[feature], bins=30, color='steelblue', edgecolor='black')

            ax.set_title(f"{feature}分布")
            ax.set_xlabel(feature)
            ax.set_ylabel("频次")
            ax.grid(True, alpha=0.3)

        # 隐藏多余的子图
        for idx in range(n_features, len(axes)):
            axes[idx].set_visible(False)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图表已保存: {save_path}")

        plt.show()

    def plot_feature_boxplot(self, df: pd.DataFrame, feature_cols: List[str],
                            save_path: Optional[str] = None):
        """绘制特征箱线图"""
        if not VIS_AVAILABLE:
            return

        plt.figure(figsize=self.figsize)

        # 选择子集特征
        if len(feature_cols) > 10:
            features = feature_cols[:10]
        else:
            features = feature_cols

        if 'class_label' in df.columns and len(df['class_label'].unique()) > 1:
            # 按类别显示
            plot_data = pd.melt(
                df[['class_label'] + features],
                id_vars='class_label',
                value_vars=features,
                var_name='feature',
                value_name='value'
            )
            sns.boxplot(x='feature', y='value', hue='class_label', data=plot_data)
            plt.legend(title='Class')
        else:
            # 整体显示
            plot_data = pd.melt(
                df[features],
                value_vars=features,
                var_name='feature',
                value_name='value'
            )
            sns.boxplot(x='feature', y='value', data=plot_data)

        plt.title("特征箱线图")
        plt.xticks(rotation=45)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"箱线图已保存: {save_path}")

        plt.show()

    def plot_correlation_heatmap(self, df: pd.DataFrame,
                                feature_cols: Optional[List[str]] = None,
                                save_path: Optional[str] = None):
        """绘制相关性热力图"""
        if not VIS_AVAILABLE:
            return

        if feature_cols is None:
            # 选择数值列
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            feature_cols = [c for c in numeric_cols if c not in ['class_label', 'device_name']]

        # 计算相关性
        corr = df[feature_cols].corr()

        # 修剪大小
        if len(feature_cols) > 20:
            corr = corr.iloc[:20, :20]

        plt.figure(figsize=(12, 10))
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, cmap='coolwarm', center=0, annot=True, fmt=".2f")

        plt.title("特征相关性热力图")
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"热力图已保存: {save_path}")

        plt.show()

    def plot_pairplot_sample(self, df: pd.DataFrame, feature_cols: List[str],
                            sample_size: int = 200, save_path: Optional[str] = None):
        """绘制抽样散点矩阵（使用Plotly）"""
        if not VIS_AVAILABLE:
            return

        # 抽样以避免过于密集
        if len(df) > sample_size:
            df_plot = df.sample(n=sample_size, random_state=42)
        else:
            df_plot = df

        # 选择前几个特征
        features = feature_cols[:5] if len(feature_cols) > 5 else feature_cols

        if 'class_label' in df_plot.columns:
            fig = px.scatter_matrix(
                df_plot,
                dimensions=features,
                color='class_label',
                title="特征散点矩阵",
                opacity=0.7
            )
            fig.update_traces(diagonal_visible=False)
        else:
            fig = px.scatter_matrix(
                df_plot,
                dimensions=features,
                title="特征散点矩阵"
            )

        if save_path:
            fig.write_html(save_path.replace('.png', '.html'))
            print(f"交互式图表已保存: {save_path.replace('.png', '.html')}")

        fig.show()


class AnomalyResultVisualizer:
    """异常检测结果可视化"""

    def __init__(self):
        pass

    def plot_anomaly_distribution(self, anomaly_scores: np.ndarray,
                                 true_labels: Optional[np.ndarray] = None,
                                 threshold: Optional[float] = None,
                                 save_path: Optional[str] = None):
        """绘制异常分数分布"""
        if not VIS_AVAILABLE:
            return

        plt.figure(figsize=(10, 6))

        if true_labels is not None:
            # 按真实标签显示
            normal_scores = anomaly_scores[true_labels == 0]
            anomaly_scores_pos = anomaly_scores[true_labels > 0]

            plt.hist(normal_scores, bins=50, alpha=0.6, label='正常', color='green', density=True)
            plt.hist(anomaly_scores_pos, bins=50, alpha=0.6, label='异常', color='red', density=True)
            plt.legend()
        else:
            plt.hist(anomaly_scores, bins=50, alpha=0.7, color='steelblue', density=True)

        if threshold is not None:
            plt.axvline(threshold, color='black', linestyle='--', linewidth=2, label=f'阈值={threshold:.3f}')
            plt.legend()

        plt.title("异常分数分布")
        plt.xlabel("异常分数")
        plt.ylabel("密度")
        plt.grid(True, alpha=0.3)

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"异常分布图已保存: {save_path}")

        plt.show()

    def plot_roc_pr_curves(self, y_true: np.ndarray, y_score: np.ndarray,
                          save_path: Optional[str] = None):
        """绘制ROC和PR曲线"""
        if not VIS_AVAILABLE:
            return

        from sklearn.metrics import roc_curve, precision_recall_curve, auc

        fpr, tpr, _ = roc_curve(y_true, y_score)
        roc_auc = auc(fpr, tpr)

        precision, recall, _ = precision_recall_curve(y_true, y_score)
        pr_auc = auc(recall, precision)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        # ROC曲线
        ax1.plot(fpr, tpr, color='darkorange', lw=2,
                label=f'ROC curve (AUC = {roc_auc:.3f})')
        ax1.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        ax1.set_xlim([0.0, 1.0])
        ax1.set_ylim([0.0, 1.05])
        ax1.set_xlabel('False Positive Rate')
        ax1.set_ylabel('True Positive Rate')
        ax1.set_title('Receiver Operating Characteristic')
        ax1.legend(loc="lower right")
        ax1.grid(True, alpha=0.3)

        # PR曲线
        ax2.plot(recall, precision, color='blue', lw=2,
                label=f'PR curve (AUC = {pr_auc:.3f})')
        ax2.set_xlim([0.0, 1.0])
        ax2.set_ylim([0.0, 1.05])
        ax2.set_xlabel('Recall')
        ax2.set_ylabel('Precision')
        ax2.set_title('Precision-Recall Curve')
        ax2.legend(loc="lower right")
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"ROC/PR曲线已保存: {save_path}")

        plt.show()

    def plot_confusion_matrix(self, cm: np.ndarray,
                             class_names: Optional[List[str]] = None,
                             save_path: Optional[str] = None):
        """绘制混淆矩阵"""
        if not VIS_AVAILABLE:
            return

        if class_names is None:
            class_names = [f"Class {i}" for i in range(cm.shape[0])]

        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names)
        plt.title("混淆矩阵")
        plt.xlabel("预测标签")
        plt.ylabel("真实标签")

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"混淆矩阵已保存: {save_path}")

        plt.show()

    def plot_comparison_results(self, results: Dict[str, Dict],
                               save_path: Optional[str] = None):
        """对比多个模型的结果"""
        if not VIS_AVAILABLE:
            return

        models = list(results.keys())
        metrics = ['accuracy', 'precision', 'recall', 'f1']

        x = np.arange(len(models))
        width = 0.2

        fig, ax = plt.subplots(figsize=(12, 6))

        for idx, metric in enumerate(metrics):
            values = [results[m].get(metric, 0) for m in models]
            ax.bar(x + idx * width, values, width, label=metric)

        ax.set_xlabel('Models')
        ax.set_ylabel('Score')
        ax.set_title('模型性能对比')
        ax.set_xticks(x + width * 1.5)
        ax.set_xticklabels(models, rotation=45)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"对比图已保存: {save_path}")

        plt.show()


class MultiModalVisualizer:
    """多模态特征可视化"""

    def plot_modality_comparison(self, passive_features: np.ndarray,
                                active_features: np.ndarray,
                                labels: np.ndarray,
                                save_path: Optional[str] = None):
        """比较两种模态的特征分布"""
        if not VIS_AVAILABLE:
            return

        # 选择前几个维度比较
        dims_to_show = min(4, passive_features.shape[1], active_features.shape[1])

        fig, axes = plt.subplots(2, dims_to_show, figsize=(4 * dims_to_show, 8))

        for dim in range(dims_to_show):
            if dims_to_show == 1:
                ax1, ax2 = axes
            else:
                ax1 = axes[0, dim]
                ax2 = axes[1, dim]

            # 被动特征
            for cls in np.unique(labels):
                subset = passive_features[labels == cls, dim]
                ax1.hist(subset, bins=20, alpha=0.5, label=f"Class {cls}")
            ax1.set_title(f"被动特征 - 维度 {dim}")
            ax1.legend()

            # 主动特征
            for cls in np.unique(labels):
                subset = active_features[labels == cls, dim]
                ax2.hist(subset, bins=20, alpha=0.5, label=f"Class {cls}")
            ax2.set_title(f"主动特征 - 维度 {dim}")
            ax2.legend()

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"多模态对比图已保存: {save_path}")

        plt.show()

    def plot_fusion_heatmap(self, fused_features: np.ndarray,
                           labels: np.ndarray,
                           save_path: Optional[str] = None):
        """绘制融合后特征的聚类热图"""
        if not VIS_AVAILABLE:
            return

        # 限制大小
        if fused_features.shape[0] > 50:
            idx = np.random.choice(fused_features.shape[0], 50, replace=False)
            features = fused_features[idx]
            labels_plot = labels[idx]
        else:
            features = fused_features
            labels_plot = labels

        # 距离矩阵
        from scipy.spatial.distance import pdist, squareform
        dist = squareform(pdist(features))

        # 按标签排序
        sorted_idx = np.argsort(labels_plot)
        dist_sorted = dist[sorted_idx][:, sorted_idx]

        plt.figure(figsize=(10, 8))
        sns.heatmap(dist_sorted, cmap='viridis', xticklabels=False, yticklabels=False)
        plt.title("融合特征距离矩阵（按类别排序）")

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"融合热图已保存: {save_path}")

        plt.show()


class PerformanceDashboard:
    """性能仪表板"""

    def __init__(self):
        self.metrics_history = {}

    def update_metrics(self, model_name: str, metrics: Dict):
        """更新指标"""
        if model_name not in self.metrics_history:
            self.metrics_history[model_name] = []
        self.metrics_history[model_name].append(metrics)

    def plot_training_curve(self, save_path: Optional[str] = None):
        """绘制训练曲线"""
        if not VIS_AVAILABLE or not self.metrics_history:
            return

        plt.figure(figsize=(12, 6))

        for model_name, history in self.metrics_history.items():
            if not history:
                continue

            # 提取指标
            epochs = list(range(1, len(history) + 1))
            f1_scores = [h.get('f1_macro', h.get('f1', 0)) for h in history]

            plt.plot(epochs, f1_scores, marker='o', label=model_name)

        plt.xlabel('Iteration')
        plt.ylabel('F1 Score')
        plt.title('训练曲线')
        plt.legend()
        plt.grid(True, alpha=0.3)

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"训练曲线已保存: {save_path}")

        plt.show()

    def generate_report(self, output_path: str):
        """生成HTML报告"""
        if not VIS_AVAILABLE:
            return

        # 简单的HTML报告生成
        html = """
        <html>
        <head>
            <title>异常检测实验报告</title>
            <style>
                body { font-family: Arial; margin: 20px; }
                .metric { color: #2c3e50; font-size: 20px; }
                .model { background: #f8f9fa; padding: 10px; margin: 10px 0; }
            </style>
        </head>
        <body>
            <h1>基于多模态学习的网络流量异常检测实验报告</h1>
            <h2>模型性能概览</h2>
        """

        for model_name, history in self.metrics_history.items():
            if history:
                latest = history[-1]
                html += f"""
                <div class="model">
                    <h3>{model_name}</h3>
                    <p class="metric">F1 Score: {latest.get('f1_macro', latest.get('f1', 0)):.4f}</p>
                    <p>Accuracy: {latest.get('accuracy', 0):.4f}</p>
                    <p>详细指标: {json.dumps(latest, indent=2, ensure_ascii=False)}</p>
                </div>
                """

        html += """
        </body>
        </html>
        """

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html)

        print(f"HTML报告已生成: {output_path}")


# 便捷函数
def plot_results_summary(results: Dict, output_dir: str = './results/figures'):
    """
    一站式绘制所有结果图表

    Args:
        results: 包含模型结果和数据的字典
        output_dir: 输出目录
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    if not VIS_AVAILABLE:
        print("可视化库未安装，跳过绘图")
        return

    vis = AnomalyResultVisualizer()

    # 如果有预测结果
    if 'y_pred' in results and 'y_true' in results:
        from sklearn.metrics import confusion_matrix

        cm = confusion_matrix(results['y_true'], results['y_pred'])
        vis.plot_confusion_matrix(
            cm,
            class_names=['Normal'] + [f"Anomaly {i}" for i in range(1, cm.shape[0])],
            save_path=f"{output_dir}/confusion_matrix.png"
        )

    # 如果有异常分数
    if 'anomaly_scores' in results:
        vis.plot_anomaly_distribution(
            results['anomaly_scores'],
            results.get('y_true'),
            save_path=f"{output_dir}/anomaly_dist.png"
        )

    # 如果有多个模型结果
    if 'model_comparison' in results:
        vis.plot_comparison_results(
            results['model_comparison'],
            save_path=f"{output_dir}/comparison.png"
        )

    print(f"所有图表已保存到: {output_dir}")


if __name__ == "__main__":
    print("可视化模块测试")
    print("=" * 50)

    if VIS_AVAILABLE:
        # 模拟测试数据
        np.random.seed(42)
        n = 500
        df = pd.DataFrame({
            'feature_1': np.random.randn(n),
            'feature_2': np.random.randn(n) + 0.5,
            'feature_3': np.random.randn(n) * 2,
            'class_label': np.random.randint(0, 3, n)
        })

        # 测试可视化
        tv = TrafficVisualizer()
        tv.plot_feature_distribution(df, ['feature_1', 'feature_2', 'feature_3'])

        # 测试异常可视化
        av = AnomalyResultVisualizer()
        scores = np.random.exponential(1, n)
        av.plot_anomaly_distribution(scores, df['class_label'])
    else:
        print("请安装可视化库: pip install matplotlib seaborn plotly")
