"""
数据预处理模块

功能：
1. CSV文件读取和清理
2. 数据标准化和特征工程
3. 数据集划分
4. 数据平衡处理

"""

import pandas as pd
import numpy as np
from typing import List, Tuple, Optional, Dict
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')


class DataPreprocessor:
    """数据预处理器"""

    def __init__(self, feature_columns: Optional[List[int]] = None):
        """
        初始化预处理器

        Args:
            feature_columns: 要使用的特征列索引列表(不包括标签和元数据)
        """
        self.feature_columns = feature_columns
        self.scaler = StandardScaler()
        self.is_fitted = False

    def load_data(self, csv_path: str) -> pd.DataFrame:
        """
        加载CSV数据

        Args:
            csv_path: CSV文件路径

        Returns:
            DataFrame
        """
        print(f"正在加载数据: {csv_path}")

        if not Path(csv_path).exists():
            raise FileNotFoundError(f"文件不存在: {csv_path}")

        # 加载CSV
        df = pd.read_csv(csv_path, header=0)

        print(f"数据形状: {df.shape}")
        print(f"列名: {list(df.columns)}")

        return df

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        数据清理

        Args:
            df: 原始数据

        Returns:
            清理后的数据
        """
        original_shape = df.shape

        # 移除包含NaN的行
        df = df.dropna()

        # 移除重复行
        df = df.drop_duplicates()

        # 移除全零特征列
        df = df.loc[:, (df != 0).any(axis=0)]

        print(f"数据清理: {original_shape} -> {df.shape}")
        return df

    def select_features(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        特征选择

        Args:
            df: DataFrame

        Returns:
            X: 特征矩阵
            y: 标签向量
            feature_names: 特征名称列表
        """
        # 获取标签和元数据列
        if 'class_label' in df.columns:
            y = df['class_label'].values
            df_features = df.drop(columns=['class_label'])
        else:
            # 如果第一列是标签
            y = df.iloc[:, 0].values
            df_features = df.iloc[:, 1:]

        # 移除字符串列（如设备名、IP地址）
        numeric_cols = df_features.select_dtypes(include=[np.number]).columns.tolist()

        # 自动选择或使用预设的特征列
        if self.feature_columns:
            # 使用预设的特征列索引（相对于numeric_cols）
            selected_cols = [numeric_cols[i] for i in self.feature_columns if i < len(numeric_cols)]
        else:
            # 使用所有数值特征
            selected_cols = numeric_cols

        X = df_features[selected_cols].values

        print(f"选定特征数: {len(selected_cols)}")
        print(f"特征列表: {selected_cols[:10]}{'...' if len(selected_cols) > 10 else ''}")
        print(f"标签类别: {np.unique(y)} (数量: {len(np.unique(y))})")

        return X, y, selected_cols

    def scale_features(self, X: np.ndarray, fit: bool = True) -> np.ndarray:
        """
        特征标准化

        Args:
            X: 特征矩阵
            fit: 是否重新拟合scaler

        Returns:
            标准化后的特征矩阵
        """
        if fit or not self.is_fitted:
            X_scaled = self.scaler.fit_transform(X)
            self.is_fitted = True
        else:
            X_scaled = self.scaler.transform(X)

        return X_scaled

    def split_data(self, X: np.ndarray, y: np.ndarray,
                   test_size: float = 0.2, val_size: float = 0.1,
                   random_state: int = 42, stratify: bool = True) -> Tuple:
        """
        数据集划分 (训练集/验证集/测试集)

        Args:
            X: 特征矩阵
            y: 标签向量
            test_size: 测试集比例
            val_size: 验证集比例
            random_state: 随机种子
            stratify: 是否分层采样

        Returns:
            X_train, X_val, X_test, y_train, y_val, y_test
        """
        stratify_y = y if stratify else None

        # 第一次划分：训练验证集 和 测试集
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify_y
        )

        # 第二次划分：训练集 和 验证集
        if val_size > 0:
            val_ratio_from_train = val_size / (1 - test_size)
            stratify_train = y_train_val if stratify else None

            X_train, X_val, y_train, y_val = train_test_split(
                X_train_val, y_train_val,
                test_size=val_ratio_from_train,
                random_state=random_state,
                stratify=stratify_train
            )
        else:
            X_train, X_val, y_train = X_train_val, None, y_train_val
            y_val = None

        print(f"\n数据集划分:")
        print(f"  训练集: {X_train.shape} - {np.bincount(y_train) if len(y_train.shape)==1 else 'N/A'}")
        if X_val is not None:
            print(f"  验证集: {X_val.shape} - {np.bincount(y_val) if len(y_val.shape)==1 else 'N/A'}")
        print(f"  测试集: {X_test.shape} - {np.bincount(y_test) if len(y_test.shape)==1 else 'N/A'}")

        return X_train, X_val, X_test, y_train, y_val, y_test

    def handle_imbalance(self, X: np.ndarray, y: np.ndarray, method: str = 'undersample') -> Tuple[np.ndarray, np.ndarray]:
        """
        处理类别不平衡问题

        Args:
            X: 特征矩阵
            y: 标签向量
            method: 处理方法 ('undersample', 'oversample', 'smote', 'none')

        Returns:
            X_balanced, y_balanced
        """
        from collections import Counter
        import random

        counter = Counter(y)
        print(f"原始类别分布: {counter}")

        if method == 'none' or len(counter) <= 1:
            return X, y

        if method == 'undersample':
            # 欠采样：随机减少多数类样本
            min_count = min(counter.values())
            target_size = min_count * len(counter)

            # 找到最小类别
            min_class = min(counter, key=counter.get)

            X_result = []
            y_result = []

            for class_label, count in counter.items():
                indices = np.where(y == class_label)[0]
                if count > min_count:
                    indices = np.random.choice(indices, min_count, replace=False)
                X_result.append(X[indices])
                y_result.extend([class_label] * len(indices))

            X_balanced = np.vstack(X_result)
            y_balanced = np.array(y_result)

        elif method == 'oversample':
            # 过采样：随机增加少数类样本
            max_count = max(counter.values())

            X_result = []
            y_result = []

            for class_label, count in counter.items():
                indices = np.where(y == class_label)[0]
                if count < max_count:
                    # 随机选择
                    indices = np.random.choice(indices, max_count, replace=True)
                    X_result.append(X[indices])
                    y_result.extend([class_label] * max_count)
                else:
                    X_result.append(X[indices])
                    y_result.extend([class_label] * count)

            X_balanced = np.vstack(X_result)
            y_balanced = np.array(y_result)

        elif method == 'smote':
            # SMOTE过采样（简化版实现）
            try:
                from imblearn.over_sampling import SMOTE
                smote = SMOTE(random_state=42)
                X_balanced, y_balanced = smote.fit_resample(X, y)
            except ImportError:
                print("警告: imbalanced-learn未安装，降级使用oversample")
                return self.handle_imbalance(X, y, 'oversample')
        else:
            X_balanced, y_balanced = X, y

        print(f"平衡后类别分布: {Counter(y_balanced)}")
        return X_balanced, y_balanced

    def apply_feature_engineering(self, X: np.ndarray, df: pd.DataFrame) -> np.ndarray:
        """
        特征工程：添加新特征

        Args:
            X: 原始特征矩阵
            df: 原始DataFrame

        Returns:
            扩展后的特征矩阵
        """
        # 1. 统计特征（如果数据包含多行聚合）
        # 2. 交互特征（可选）
        # 3. 多项式特征（可选）

        # 当前返回原始特征，可以根据需要扩展
        return X


class CrossValidation:
    """交叉验证处理器"""

    def __init__(self, n_splits: int = 5, shuffle: bool = True, random_state: int = 42):
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    def split(self, X: np.ndarray, y: np.ndarray):
        """
        生成交叉验证分割

        Args:
            X: 特征矩阵
            y: 标签向量

        Returns:
            生成器，每次yield (train_indices, val_indices)
        """
        skf = StratifiedKFold(
            n_splits=self.n_splits,
            shuffle=self.shuffle,
            random_state=self.random_state
        )
        return skf.split(X, y)


class BatchDataManager:
    """批量数据管理器 - 用于处理多个CSV文件"""

    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)

    def get_all_csv_files(self) -> List[Path]:
        """获取所有CSV文件"""
        return list(self.data_dir.glob("*.csv"))

    def merge_csv_files(self, file_list: List[str], output_path: str) -> pd.DataFrame:
        """
        合并多个CSV文件

        Args:
            file_list: CSV文件路径列表
            output_path: 输出合并文件路径

        Returns:
            合并后的DataFrame
        """
        dfs = []

        for file in file_list:
            df = pd.read_csv(file)
            dfs.append(df)

        merged_df = pd.concat(dfs, ignore_index=True)
        merged_df.to_csv(output_path, index=False)

        print(f"合并 {len(file_list)} 个文件 -> {output_path}")
        print(f"合并后形状: {merged_df.shape}")

        return merged_df

    def stratified_sample(self, df: pd.DataFrame, sample_frac: float = 0.1,
                          class_column: str = 'class_label') -> pd.DataFrame:
        """
        分层采样：确保每个类别都被采样

        Args:
            df: 数据框
            sample_frac: 采样比例
            class_column: 类别列名

        Returns:
            采样后的数据框
        """
        grouped = df.groupby(class_column)
        samples = []

        for name, group in grouped:
            n_samples = max(1, int(len(group) * sample_frac))
            samples.append(group.sample(n=n_samples, random_state=42))

        return pd.concat(samples)


def load_and_preprocess(csv_path: str,
                        test_size: float = 0.2,
                        val_size: float = 0.1,
                        handle_imbalance: str = 'none',
                        scale: bool = True) -> Dict:
    """
    一站式预处理函数

    Args:
        csv_path: CSV文件路径
        test_size: 测试集比例
        val_size: 验证集比例
        handle_imbalance: 平衡策略
        scale: 是否标准化

    Returns:
        包含所有处理结果的字典
    """
    preprocessor = DataPreprocessor()

    # 1. 加载数据
    df = preprocessor.load_data(csv_path)

    # 2. 清理数据
    df = preprocessor.clean_data(df)

    # 3. 特征选择
    X, y, feature_names = preprocessor.select_features(df)

    # 4. 处理不平衡（如需要）
    if handle_imbalance != 'none':
        X, y = preprocessor.handle_imbalance(X, y, method=handle_imbalance)

    # 5. 划分数据集
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(
        X, y, test_size=test_size, val_size=val_size
    )

    # 6. 特征标准化
    if scale:
        X_train = preprocessor.scale_features(X_train, fit=True)
        if X_val is not None:
            X_val = preprocessor.scale_features(X_val, fit=False)
        X_test = preprocessor.scale_features(X_test, fit=False)

    return {
        'X_train': X_train, 'y_train': y_train,
        'X_val': X_val, 'y_val': y_val,
        'X_test': X_test, 'y_test': y_test,
        'feature_names': feature_names,
        'preprocessor': preprocessor,
        'original_df': df,
        'scaler': preprocessor.scaler
    }


if __name__ == "__main__":
    # 测试代码
    print("数据预处理模块测试")
    print("=" * 50)

    # 示例：处理单个文件
    test_csv = "./data/traffic.csv"
    if Path(test_csv).exists():
        result = load_and_preprocess(
            test_csv,
            test_size=0.2,
            val_size=0.1,
            handle_imbalance='undersample',
            scale=True
        )
        print(f"处理完成，特征: {len(result['feature_names'])}")
    else:
        print(f"测试文件不存在: {test_csv}")
        print("请在主程序中调用预处理功能")
