"""
异常检测算法模块

功能：
1. 传统ML异常检测算法
2. 深度学习异常检测
3. 集成方法
4. 异常评分和解释

"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.covariance import EllipticEnvelope
from sklearn.linear_model import LogisticRegression

# 深度学习库 (可选)
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    from tensorflow.keras import layers, Model
    import tensorflow.keras as keras

    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

import json
from pathlib import Path


class TraditionalAnomalyDetection:
    """传统异常检测算法"""

    def __init__(self, algorithm: str = 'isolation_forest', **kwargs):
        """
        初始化检测器

        Args:
            algorithm: 算法类型
                - 'isolation_forest': 孤立森林
                - 'oneclass_svm': 单类SVM
                - 'lof': 局部异常因子
                - 'ellipse': 椭圆包络
                - 'autoencoder': 自编码器（需要深度学习）
        """
        self.algorithm = algorithm
        self.model = None
        self.params = kwargs
        self.is_fitted = False

        self.algorithm_map = {
            'isolation_forest': IsolationForest,
            'oneclass_svm': OneClassSVM,
            'lof': LocalOutlierFactor,
            'ellipse': EllipticEnvelope,
        }

        self._init_model()

    def _init_model(self):
        """初始化模型"""
        default_params = {
            'isolation_forest': {
                'n_estimators': 100,
                'contamination': 0.1,
                'random_state': 42,
                'max_samples': 'auto'
            },
            'oneclass_svm': {
                'kernel': 'rbf',
                'nu': 0.1,
                'gamma': 'scale'
            },
            'lof': {
                'n_neighbors': 20,
                'contamination': 0.1,
                'algorithm': 'auto'
            },
            'ellipse': {
                'contamination': 0.1,
                'assume_centered': False
            }
        }

        if self.algorithm in self.algorithm_map:
            params = default_params.get(self.algorithm, {})
            params.update(self.params)
            self.model = self.algorithm_map[self.algorithm](**params)

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        """训练模型"""
        if self.algorithm in ['isolation_forest', 'lof', 'ellipse', 'oneclass_svm']:
            self.model.fit(X)

        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """预测异常"""
        if not self.is_fitted:
            raise ValueError("模型未训练")

        if self.algorithm in ['isolation_forest', 'lof', 'ellipse', 'oneclass_svm']:
            return self.model.predict(X)

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """获取异常分数"""
        if self.algorithm == 'oneclass_svm':
            return self.model.decision_function(X)
        elif self.algorithm in ['isolation_forest', 'ellipse']:
            return -self.model.score_samples(X)
        else:
            return -self.model.score_samples(X)


class AutoencoderAnomalyDetector:
    """基于自编码器的异常检测"""

    def __init__(self, input_dim: int, latent_dim: int = 32,
                 hidden_dims: List[int] = [128, 64, 32],
                 use_tensorflow: bool = True):
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.hidden_dims = hidden_dims
        self.use_tensorflow = use_tensorflow
        self.model = None
        self.is_fitted = False

    def build_tensorflow_model(self):
        """构建TensorFlow模型"""
        if not TF_AVAILABLE:
            raise ImportError("TensorFlow未安装")

        # 编码器
        encoder_inputs = keras.Input(shape=(self.input_dim,))
        x = encoder_inputs

        for dim in self.hidden_dims:
            x = layers.Dense(dim, activation='relu')(x)
            x = layers.BatchNormalization()(x)
            x = layers.Dropout(0.1)(x)

        latent = layers.Dense(self.latent_dim, activation='relu', name='latent')(x)

        # 解码器
        for dim in reversed(self.hidden_dims):
            x = layers.Dense(dim, activation='relu')(x)
            x = layers.BatchNormalization()(x)

        decoder_outputs = layers.Dense(self.input_dim, activation='linear')(x)

        self.model = keras.Model(encoder_inputs, decoder_outputs)

        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )

    def build_torch_model(self):
        """构建PyTorch模型"""
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch未安装")

        modules = []
        input_size = self.input_dim

        # 编码器
        for hidden_size in self.hidden_dims:
            modules.append(nn.Linear(input_size, hidden_size))
            modules.append(nn.ReLU())
            modules.append(nn.BatchNorm1d(hidden_size))
            modules.append(nn.Dropout(0.1))
            input_size = hidden_size

        modules.append(nn.Linear(input_size, self.latent_dim))
        modules.append(nn.ReLU())

        # 解码器
        for hidden_size in reversed(self.hidden_dims):
            modules.append(nn.Linear(hidden_size, input_size))
            modules.append(nn.ReLU())
            modules.append(nn.BatchNorm1d(input_size))
            modules.append(nn.Dropout(0.1))
            input_size = hidden_size

        modules.append(nn.Linear(input_size, self.input_dim))

        self.model = nn.Sequential(*modules)

    def fit(self, X: np.ndarray, epochs: int = 50, batch_size: int = 32,
            validation_split: float = 0.1, verbose: int = 1):
        """训练自编码器"""
        if self.use_tensorflow:
            if not TF_AVAILABLE:
                raise ImportError("TensorFlow未安装")
            self.build_tensorflow_model()

            self.model.fit(
                X, X,
                epochs=epochs,
                batch_size=batch_size,
                validation_split=validation_split,
                verbose=verbose
            )
        else:
            if not TORCH_AVAILABLE:
                raise ImportError("PyTorch未安装")
            self.build_torch_model()

            self.model.train()
            dataset = TensorDataset(torch.FloatTensor(X), torch.FloatTensor(X))
            dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

            criterion = nn.MSELoss()
            optimizer = optim.Adam(self.model.parameters(), lr=0.001)

            for epoch in range(epochs):
                total_loss = 0
                for batch_X, batch_y in dataloader:
                    optimizer.zero_grad()
                    outputs = self.model(batch_X)
                    loss = criterion(outputs, batch_y)
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item()

                if verbose == 1 and (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(dataloader):.4f}")

        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray, threshold: Optional[float] = None) -> np.ndarray:
        """预测异常"""
        if not self.is_fitted:
            raise ValueError("模型未训练")

        if self.use_tensorflow:
            reconstructed = self.model.predict(X, verbose=0)
        else:
            self.model.eval()
            with torch.no_grad():
                reconstructed = self.model(torch.FloatTensor(X)).numpy()

        mse = np.mean(np.square(X - reconstructed), axis=1)

        if threshold is None:
            threshold = np.percentile(mse, 95)

        return (mse > threshold).astype(int)

    def get_anomaly_scores(self, X: np.ndarray) -> np.ndarray:
        """获取异常分数"""
        if not self.is_fitted:
            raise ValueError("模型未训练")

        if self.use_tensorflow:
            reconstructed = self.model.predict(X, verbose=0)
        else:
            self.model.eval()
            with torch.no_grad():
                reconstructed = self.model(torch.FloatTensor(X)).numpy()

        return np.mean(np.square(X - reconstructed), axis=1)


class EnsembleAnomalyDetector:
    """集成异常检测器"""

    def __init__(self, methods: List[str] = None, voting: str = 'soft'):
        if methods is None:
            methods = ['isolation_forest', 'lof', 'oneclass_svm']

        self.methods = methods
        self.voting = voting
        self.models = {}
        self.weights = None

    def fit(self, X: np.ndarray):
        """训练所有检测器"""
        for method in self.methods:
            print(f"训练 {method}...")
            detector = TraditionalAnomalyDetection(method)
            detector.fit(X)
            self.models[method] = detector

        if X.shape[0] >= 100:
            self._calculate_weights(X)

        return self

    def _calculate_weights(self, X: np.ndarray):
        """计算模型权重"""
        n = X.shape[0]
        n_val = min(100, n // 3)

        val_indices = np.random.choice(n, n_val, replace=False)
        X_val = X[val_indices]

        scores = {}
        for name, model in self.models.items():
            scores[name] = np.mean(np.abs(model.decision_function(X_val)))

        total = sum(1/scores[name] for name in scores)
        self.weights = {name: (1/scores[name])/total for name in scores}

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """集成预测"""
        predictions = []
        scores_list = []

        for name, model in self.models.items():
            if hasattr(model, 'decision_function'):
                score = model.decision_function(X)
                scores_list.append(score)
            else:
                score = model.predict(X)
                score = (score == -1).astype(float)
                scores_list.append(score)

        scores_array = np.array(scores_list).T

        if self.voting == 'hard':
            preds = (scores_array < 0).astype(int).sum(axis=1)
            return (preds > len(self.models) / 2).astype(int)
        elif self.voting == 'soft':
            if self.weights is not None:
                weights = [self.weights[name] for name in self.models]
                weights = np.array(weights) / sum(weights)
            else:
                weights = np.ones(len(self.models)) / len(self.models)

            avg_scores = np.sum(scores_array * weights, axis=1)
            return (avg_scores > threshold).astype(int)
        else:
            avg_scores = np.mean(scores_array, axis=1)
            return (avg_scores > threshold).astype(int)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """预测异常概率"""
        predictions = []
        for name, model in self.models.items():
            score = model.decision_function(X)
            prob = 1 / (1 + np.exp(-score))
            predictions.append(prob)

        probs = np.array(predictions).T
        return np.mean(probs, axis=1)


class AnomalyEnsembleWithClassification:
    """结合正常分类的混合方法"""

    def __init__(self, anomaly_methods: List[str] = None, classifier_type: str = 'rf'):
        if anomaly_methods is None:
            anomaly_methods = ['isolation_forest', 'lof']

        self.anomaly_detector = EnsembleAnomalyDetector(anomaly_methods)
        if classifier_type == 'rf':
            self.classifier = RandomForestClassifier(n_estimators=100, random_state=42)
        elif classifier_type == 'lr':
            self.classifier = LogisticRegression(random_state=42)
        else:
            self.classifier = RandomForestClassifier(n_estimators=100, random_state=42)

        self.is_fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray):
        """混合训练"""
        normal_X = X[y == 0]
        if len(normal_X) > 10:
            self.anomaly_detector.fit(normal_X)

        self.classifier.fit(X, y)
        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray, anomaly_threshold: float = 0.5) -> np.ndarray:
        """混合预测"""
        if not self.is_fitted:
            raise ValueError("模型未训练")

        class_pred = self.classifier.predict(X)
        class_proba = self.classifier.predict_proba(X)

        mask_normal = (class_pred == 0)
        if mask_normal.sum() > 0:
            anomaly_scores = self.anomaly_detector.predict_proba(X[mask_normal])
            anomaly_mask = anomaly_scores > anomaly_threshold
            if anomaly_mask.sum() > 0:
                class_pred[mask_normal][anomaly_mask] = 1

        return class_pred

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """评估性能"""
        from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

        y_pred = self.predict(X)
        y_proba = self.predict_proba(X)

        report = classification_report(y, y_pred, output_dict=True, zero_division=0)
        cm = confusion_matrix(y, y_pred)

        metrics = {
            'classification_report': report,
            'confusion_matrix': cm.tolist(),
            'accuracy': report.get('accuracy', 0),
            'macro_f1': report.get('macro avg', {}).get('f1-score', 0)
        }

        if len(np.unique(y)) == 2:
            try:
                metrics['auc'] = roc_auc_score(y, y_proba)
            except:
                metrics['auc'] = None

        return metrics

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """预测异常概率"""
        if not self.is_fitted:
            raise ValueError("模型未训练")

        proba = self.classifier.predict_proba(X)
        return np.sum(proba[:, 1:], axis=1)


# 快捷函数
def get_algorithm_config(algorithm_type: str = 'hybrid') -> Dict:
    """获取算法配置"""
    configs = {
        'traditional': {
            'name': '传统异常检测',
            'methods': ['isolation_forest', 'lof', 'oneclass_svm'],
            'use_dl': False
        },
        'deep_learning': {
            'name': '深度学习异常检测',
            'methods': ['autoencoder'],
            'use_dl': True
        },
        'hybrid': {
            'name': '混合检测方法',
            'methods': ['isolation_forest', 'lof', 'autoencoder'],
            'use_dl': True,
            'voting': 'soft'
        },
        'ensemble': {
            'name': '集成检测',
            'methods': ['isolation_forest', 'lof', 'oneclass_svm', 'ellipse'],
            'voting': 'soft'
        }
    }
    return configs.get(algorithm_type, configs['traditional'])


if __name__ == "__main__":
    print("异常检测模块测试")
    print("=" * 50)

    np.random.seed(42)
    n_normal = 500
    n_anomaly = 50

    normal = np.random.randn(n_normal, 10)
    anomaly = np.random.uniform(-10, 10, size=(n_anomaly, 10))

    X_train = np.vstack([normal, anomaly])
    y_train = np.array([0] * n_normal + [1] * n_anomaly)

    print("\n测试传统检测算法:")
    detector = TraditionalAnomalyDetection('isolation_forest')
    detector.fit(normal)
    pred = detector.predict(X_train)
    print(f"孤立森林: 异常检出 {((pred == -1).sum() / len(pred) * 100):.1f}%")

    print("\n测试混合检测:")
    hybrid = AnomalyEnsembleWithClassification()
    hybrid.fit(X_train, y_train)
    pred = hybrid.predict(X_train)
    print(f"混合方法: 准确率 {np.mean(pred == y_train)*100:.1f}%")
