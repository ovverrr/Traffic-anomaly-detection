"""
多模态特征融合模块

功能：
1. 多模态特征对齐和融合（被动流量 + 主动RTT）
2. 特征级融合策略
3. 决策级融合策略
4. 特征选择和降维


"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional, Union
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.preprocessing import StandardScaler

import warnings
warnings.filterwarnings('ignore')


class MultiModalFusion:
    """多模态特征融合器"""

    def __init__(self, fusion_method: str = 'concat', use_pca: bool = False):
        """
        初始化融合器

        Args:
            fusion_method: 融合方法 ('concat', 'weight', 'pca', 'attention')
            use_pca: 是否使用PCA降维
        """
        self.fusion_method = fusion_method
        self.use_pca = use_pca

        self.pca = None
        self.scaler = None
        self.feature_weights = None
        self.fusion_scaler = None

        # 记录各个模态的特征数量
        self.modal_sizes = {}

    def fit_transform(self,
                     passive_features: np.ndarray,
                     active_features: np.ndarray,
                     labels: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Dict]:
        """
        融合特征并进行训练

        Args:
            passive_features: 被动流量特征 (n_samples, n_passive_features)
            active_features: 主动RTT特征 (n_samples, n_active_features)
            labels: 标签（用于训练加权融合）

        Returns:
            fused_features: 融合后的特征
            info: 融合信息
        """
        passive_features = np.array(passive_features)
        active_features = np.array(active_features)

        n_samples, n_passive = passive_features.shape
        n_samples_active, n_active = active_features.shape

        if n_samples != n_samples_active:
            raise ValueError(f"样本数不匹配: {n_passive} vs {n_samples_active}")

        self.modal_sizes = {
            'passive': n_passive,
            'active': n_active,
            'total': n_passive + n_active
        }

        # 标准化各模态特征
        if self.scaler is None:
            self.scaler = StandardScaler()

        passive_scaled = self.scaler.fit_transform(passive_features)
        active_scaled = self.scaler.fit_transform(active_features)

        fused_features, fusion_info = self._fuse(passive_scaled, active_scaled, labels)

        # 如果需要PCA降维
        if self.use_pca:
            if self.pca is None:
                self.pca = PCA(n_components=min(50, fused_features.shape[1] - 5))
            fused_features = self.pca.fit_transform(fused_features)
            fusion_info['pca_explained_variance'] = self.pca.explained_variance_ratio_.sum()
            fusion_info['pca_components'] = self.pca.n_components_

        fusion_info['modal_sizes'] = self.modal_sizes
        fusion_info['fusion_method'] = self.fusion_method

        return fused_features, fusion_info

    def transform(self, passive_features: np.ndarray, active_features: np.ndarray) -> np.ndarray:
        """
        对新数据进行融合变换

        Args:
            passive_features: 被动特征
            active_features: 主动特征

        Returns:
            融合后的特征
        """
        if self.scaler is None:
            raise ValueError("必须先调用fit_transform进行训练")

        passive_scaled = self.scaler.transform(passive_features)
        active_scaled = self.scaler.transform(active_features)

        # 应用相同的融合逻辑
        if self.fusion_method == 'concat':
            fused = np.concatenate([passive_scaled, active_scaled], axis=1)
        elif self.fusion_method == 'weight':
            if self.feature_weights is None:
                fused = np.concatenate([passive_scaled, active_scaled], axis=1)
            else:
                w_passive = self.feature_weights[:passive_scaled.shape[1]]
                w_active = self.feature_weights[passive_scaled.shape[1]:]
                fused = np.concatenate([
                    passive_scaled * w_passive,
                    active_scaled * w_active
                ], axis=1)
        elif self.fusion_method == 'pca':
            # 拼接后降维
            temp = np.concatenate([passive_scaled, active_scaled], axis=1)
            fused = self.pca.transform(temp)
        elif self.fusion_method == 'add':
            # 如果维度不匹配，使用零填充
            min_cols = min(passive_scaled.shape[1], active_scaled.shape[1])
            if passive_scaled.shape[1] > min_cols:
                passive_scaled = passive_scaled[:, :min_cols]
            if active_scaled.shape[1] > min_cols:
                active_scaled = active_scaled[:, :min_cols]
            fused = passive_scaled + active_scaled
        else:
            fused = np.concatenate([passive_scaled, active_scaled], axis=1)

        return fused

    def _fuse(self, passive: np.ndarray, active: np.ndarray,
             labels: Optional[np.ndarray]) -> Tuple[np.ndarray, Dict]:
        """内部融合方法"""
        info = {}

        if self.fusion_method == 'concat':
            # 直接拼接
            fused = np.concatenate([passive, active], axis=1)
            info['method'] = '简单拼接'

        elif self.fusion_method == 'weight':
            # 基于特征重要性的加权融合
            if labels is not None:
                # 计算各特征与标签的相关性
                passive_scores = f_classif(passive, labels)[0]
                active_scores = f_classif(active, labels)[0]

                # 归一化权重
                passive_weight = np.mean(passive_scores) if len(passive_scores) > 0 else 1.0
                active_weight = np.mean(active_scores) if len(active_scores) > 0 else 1.0

                # 构建逐特征权重
                w_passive = passive_scores / (passive_scores.sum() + 1e-8)
                w_active = active_scores / (active_scores.sum() + 1e-8)

                self.feature_weights = np.concatenate([w_passive, w_active])

                fused = np.concatenate([
                    passive * w_passive,
                    active * w_active
                ], axis=1)

                info['method'] = '基于相关性加权'
                info['passive_weight'] = passive_weight
                info['active_weight'] = active_weight

            else:
                # 默认等权重
                fused = np.concatenate([passive, active], axis=1)
                info['method'] = '等权重加权 (无标签)'

        elif self.fusion_method == 'pca':
            # 拼接后PCA降维
            combined = np.concatenate([passive, active], axis=1)
            if self.pca is None:
                self.pca = PCA(n_components=min(50, combined.shape[1] - 5))
                fused = self.pca.fit_transform(combined)
            else:
                fused = self.pca.transform(combined)
            info['method'] = 'PCA降维融合'

        elif self.fusion_method == 'attention':
            # 注意力机制加权（简化的自注意力）
            combined = np.concatenate([passive, active], axis=1)
            attention_weights = np.mean(np.abs(combined), axis=0)
            attention_weights = attention_weights / np.sum(attention_weights)
            fused = combined * attention_weights
            self.feature_weights = attention_weights
            info['method'] = '注意力加权融合'

        elif self.fusion_method == 'add':
            # 加法融合（要求维度相等）
            min_cols = min(passive.shape[1], active.shape[1])
            if passive.shape[1] > min_cols:
                passive = passive[:, :min_cols]
            if active.shape[1] > min_cols:
                active = active[:, :min_cols]
            fused = passive + active
            info['method'] = '加法融合'

        else:
            # 默认拼接
            fused = np.concatenate([passive, active], axis=1)
            info['method'] = '简单拼接'

        info['fusion_shape'] = fused.shape

        return fused, info


class HierarchicalFusion:
    """分层融合策略"""

    def __init__(self):
        self.modal_fusion = None
        self.feature_selector = None

    def fuse_with_feature_selection(self,
                                   passive_features: np.ndarray,
                                   active_features: np.ndarray,
                                   labels: np.ndarray,
                                   k: int = 50) -> Tuple[np.ndarray, Dict]:
        """
        融合后进行特征选择

        Args:
            k: 保留的特征数
        """
        fusion = MultiModalFusion(fusion_method='concat')
        fused, info = fusion.fit_transform(passive_features, active_features, labels)

        # 特征选择
        selector = SelectKBest(f_classif, k=min(k, fused.shape[1]))
        fused_selected = selector.fit_transform(fused, labels)

        info['selected_features'] = selector.scores_
        info['selected_k'] = min(k, fused.shape[1])

        return fused_selected, info

    def fuse_average(self,
                    *modal_features: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """
        多模态平均融合（适用于多个模态）

        Args:
            modal_features: 可变数量的模态特征数组

        Returns:
            平均融合后的特征
        """
        if len(modal_features) == 0:
            raise ValueError("至少需要一个模态")

        # 规范化所有模态到相同维度
        max_dim = max(f.shape[1] for f in modal_features)

        normalized_modal = []
        for f in modal_features:
            if f.shape[1] < max_dim:
                # 零填充
                padding = np.zeros((f.shape[0], max_dim - f.shape[1]))
                normalized_modal.append(np.concatenate([f, padding], axis=1))
            else:
                normalized_modal.append(f)

        # 按样本维度平均
        fused = np.mean(normalized_modal, axis=0)

        info = {
            'method': '平均融合',
            'modal_count': len(modal_features),
            'output_dim': fused.shape[1]
        }

        return fused, info

    def fuse_weighted_average(self,
                             modal_features: List[np.ndarray],
                             weights: List[float]) -> Tuple[np.ndarray, Dict]:
        """
        加权平均融合

        Args:
            modal_features: 模态特征列表
            weights: 各模态权重
        """
        if len(modal_features) != len(weights):
            raise ValueError("特征和权重数量必须一致")

        # 规范化权重
        weights = np.array(weights) / sum(weights)

        # 规范化维度
        max_dim = max(f.shape[1] for f in modal_features)

        fused = np.zeros((modal_features[0].shape[0], max_dim))
        for f, w in zip(modal_features, weights):
            if f.shape[1] < max_dim:
                padded = np.concatenate([f, np.zeros((f.shape[0], max_dim - f.shape[1]))], axis=1)
            else:
                padded = f
            fused += padded * w

        info = {
            'method': '加权平均融合',
            'weights': weights.tolist(),
            'output_dim': fused.shape[1]
        }

        return fused, info


class ModalityAligner:
    """模态对齐和同步"""

    def __init__(self, method: str = 'mean'):
        self.method = method
        self.align_stats = {}

    def align_by_time_window(self,
                            passive_df: pd.DataFrame,
                            active_df: pd.DataFrame,
                            window_size: int = 100) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        基于时间窗口对齐（假设数据有序）

        Args:
            passive_df: 被动特征DataFrame（带时间戳）
            active_df: 主动特征DataFrame（带时间戳）
        """
        if 'timestamp' not in passive_df.columns or 'timestamp' not in active_df.columns:
            print("警告: 未找到timestamp列，无法按时间对齐")
            return passive_df, active_df

        # 这里实现简单的时间窗口对齐逻辑
        # 实际应用中可能需要更复杂的对齐策略
        print("模态对齐功能需要根据具体数据格式实现")
        return passive_df, active_df

    def align_by_sampling(self,
                         passive_features: np.ndarray,
                         active_features: np.ndarray,
                         target_length: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        通过采样或填充对齐长度

        Args:
            passive_features: 被动特征
            active_features: 主动特征
            target_length: 目标长度
        """
        if self.method == 'mean':
            # 如果长度不一致，使用聚合（如均值）
            if len(passive_features) != target_length:
                # 下采样或上采样
                if len(passive_features) > target_length:
                    # 下采样
                    indices = np.linspace(0, len(passive_features) - 1, target_length, dtype=int)
                    passive_features = passive_features[indices]
                else:
                    # 上采样（重复）
                    indices = np.random.choice(len(passive_features), target_length, replace=True)
                    passive_features = passive_features[indices]

            if len(active_features) != target_length:
                if len(active_features) > target_length:
                    indices = np.linspace(0, len(active_features) - 1, target_length, dtype=int)
                    active_features = active_features[indices]
                else:
                    indices = np.random.choice(len(active_features), target_length, replace=True)
                    active_features = active_features[indices]

        return passive_features, active_features


class FeatureAugmenter:
    """特征增强器"""

    def __init__(self):
        self.augment_methods = []

    def add_polynomial_features(self, X: np.ndarray, degree: int = 2) -> np.ndarray:
        """添加多项式特征（简化的）"""
        from sklearn.preprocessing import PolynomialFeatures
        poly = PolynomialFeatures(degree=degree, include_bias=False)
        return poly.fit_transform(X)

    def add_interaction_features(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        """添加跨模态交互特征"""
        # 计算点积等交互
        interaction = np.einsum('ij,kj->ik', X1, X2) / np.sqrt(X1.shape[1] * X2.shape[1])
        return interaction

    def add_statistical_features(self, X: np.ndarray) -> np.ndarray:
        """添加统计特征"""
        stats = []
        stats.append(np.mean(X, axis=1, keepdims=True))
        stats.append(np.std(X, axis=1, keepdims=True))
        stats.append(np.median(X, axis=1, keepdims=True))
        stats.append(np.max(X, axis=1, keepdims=True))
        stats.append(np.min(X, axis=1, keepdims=True))
        return np.concatenate([X] + stats, axis=1)


def create_fusion_pipeline(fusion_method: str = 'concat',
                          feature_selection: bool = False,
                          k_features: int = 50,
                          pca: bool = False) -> dict:
    """
    创建融合处理流程配置

    Args:
        fusion_method: 融合方法
        feature_selection: 是否进行特征选择
        k_features: 选择的特征数
        pca: 是否使用PCA

    Returns:
        配置字典
    """
    return {
        'fusion_method': fusion_method,
        'feature_selection': feature_selection,
        'k_features': k_features,
        'pca': pca
    }


if __name__ == "__main__":
    # 测试代码
    print("多模态融合模块测试")
    print("=" * 50)

    # 模拟数据
    np.random.seed(42)
    n_samples = 100

    # 模拟被动特征 (20维)
    passive = np.random.randn(n_samples, 20)

    # 模拟主动特征 (10维)
    active = np.random.randn(n_samples, 10)

    # 模拟标签
    labels = np.random.randint(0, 3, n_samples)

    # 测试不同融合方法
    methods = ['concat', 'weight', 'pca', 'add']

    for method in methods:
        try:
            fusion = MultiModalFusion(fusion_method=method, use_pca=(method == 'pca'))
            fused, info = fusion.fit_transform(passive, active, labels)
            print(f"\n方法: {method}")
            print(f"  输入: 被动{passive.shape}, 主动{active.shape}")
            print(f"  输出: {fused.shape}")
            print(f"  信息: {info}")
        except Exception as e:
            print(f"\n方法 {method} 失败: {e}")

    # 测试分层融合
    print("\n" + "=" * 50)
    print("分层融合测试")
    hierarchical = HierarchicalFusion()

    fused_selected, info = hierarchical.fuse_with_feature_selection(passive, active, labels, k=25)
    print(f"特征选择后: {fused_selected.shape}")
    print(f"信息: {info}")

    # 测试平均融合
    fused_avg, info_avg = hierarchical.fuse_average(passive, active)
    print(f"平均融合后: {fused_avg.shape}")
    print(f"信息: {info_avg}")
