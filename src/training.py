"""
模型训练和评估模块

功能：
1. 模型训练管道
2. 交叉验证
3. 超参数调优
4. 性能评估指标
5. 模型保存和加载

"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path
import pickle
import json
import time

from sklearn.model_selection import cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, precision_recall_curve, average_precision_score
)

# 可选库
try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    MPL_AVAILABLE = True
except ImportError:
    MPL_AVAILABLE = False

from anomaly_detection import (
    TraditionalAnomalyDetection,
    AutoencoderAnomalyDetector,
    EnsembleAnomalyDetector,
    AnomalyEnsembleWithClassification
)
from multimodal_fusion import MultiModalFusion, HierarchicalFusion


class ModelTrainer:
    """模型训练器"""

    def __init__(self, random_state: int = 42, n_jobs: int = -1):
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.models = {}
        self.results = {}
        self.best_model = None

    def train_with_cv(self, model, X: np.ndarray, y: np.ndarray,
                     cv: int = 5, scoring: str = 'f1_macro') -> Dict:
        """
        使用交叉验证训练模型

        Args:
            model: 模型对象
            X: 特征矩阵
            y: 标签向量
            cv: 交叉验证折数
            scoring: 评分指标

        Returns:
            交叉验证结果
        """
        print(f"开始交叉验证训练 (cv={cv}, scoring={scoring})...")

        start_time = time.time()

        # 执行交叉验证
        cv_scores = cross_val_score(
            model, X, y,
            cv=cv,
            scoring=scoring,
            n_jobs=self.n_jobs
        )

        # 全量训练
        model.fit(X, y)
        train_score = model.score(X, y)

        elapsed = time.time() - start_time

        results = {
            'cv_scores': cv_scores.tolist(),
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'train_score': train_score,
            'training_time': elapsed
        }

        print(f"CV: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f}) | Time: {elapsed:.2f}s")

        return results

    def train_with_grid_search(self, model, param_grid: Dict,
                              X_train: np.ndarray, y_train: np.ndarray,
                              X_val: Optional[np.ndarray] = None,
                              y_val: Optional[np.ndarray] = None,
                              cv: int = 3, scoring: str = 'f1_macro') -> Dict:
        """
        网格搜索调优

        Args:
            model: 模型
            param_grid: 参数网格
            X_train, y_train: 训练数据
            X_val, y_val: 验证数据
        """
        print(f"开始网格搜索，参数组合数: {len(param_grid)}")

        grid_search = GridSearchCV(
            model, param_grid,
            cv=cv,
            scoring=scoring,
            n_jobs=self.n_jobs,
            verbose=1
        )

        start_time = time.time()
        grid_search.fit(X_train, y_train)
        elapsed = time.time() - start_time

        results = {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'cv_results': grid_search.cv_results_,
            'training_time': elapsed
        }

        # 验证集评估
        if X_val is not None and y_val is not None:
            best_model = grid_search.best_estimator_
            val_pred = best_model.predict(X_val)
            val_score = f1_score(y_val, val_pred, average='macro')
            results['val_score'] = val_score
            print(f"最优参数: {grid_search.best_params_}")
            print(f"验证集F1: {val_score:.4f}")

        return results

    def train_ensemble(self, X: np.ndarray, y: np.ndarray,
                      methods: List[str] = None,
                      voting: str = 'soft') -> Dict:
        """训练集成模型"""
        if methods is None:
            methods = ['isolation_forest', 'lof', 'oneclass_svm']

        ensemble = EnsembleAnomalyDetector(methods=methods, voting=voting)

        start_time = time.time()
        ensemble.fit(X)
        elapsed = time.time() - start_time

        # 评估（假设最后一部分为测试集）
        n_test = min(100, len(X) // 5)
        if n_test > 0:
            X_test = X[-n_test:]
            y_test = y[-n_test:]
            pred = ensemble.predict(X_test)
            if len(np.unique(y_test)) > 1:
                f1 = f1_score(y_test, pred, average='macro')
                acc = accuracy_score(y_test, pred)
            else:
                f1 = acc = 0

            results = {
                'model': ensemble,
                'training_time': elapsed,
                'test_f1': f1,
                'test_acc': acc
            }
        else:
            results = {'model': ensemble, 'training_time': elapsed}

        return results

    def cross_validate_ensemble(self, X: np.ndarray, y: np.ndarray,
                               methods: List[str] = None,
                               cv: int = 5) -> Dict:
        """交叉验证集成模型"""
        if methods is None:
            methods = ['isolation_forest', 'lof']

        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=self.random_state)
        scores = []

        print(f"开始集成模型交叉验证 (cv={cv})...")

        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            # 训练
            ensemble = EnsembleAnomalyDetector(methods=methods)
            ensemble.fit(X_train)

            # 预测
            pred = ensemble.predict(X_val)

            # 评分
            if len(np.unique(y_val)) > 1:
                score = f1_score(y_val, pred, average='macro')
                scores.append(score)

            print(f"  Fold {fold+1}: F1={score:.4f}")

        mean_score = np.mean(scores) if scores else 0
        std_score = np.std(scores) if scores else 0

        print(f"CV集成模型:{mean_score:.4f} (+/- {std_score * 2:.4f})")

        return {
            'cv_scores': scores,
            'mean': mean_score,
            'std': std_score
        }


class ModelSelector:
    """模型选择器"""

    def __init__(self, models: Dict[str, Any]):
        self.models = models
        self.best_model_name = None

    def compare_models(self, X_test: np.ndarray, y_test: np.ndarray,
                      metrics: List[str] = None) -> pd.DataFrame:
        """
        比较多个模型在测试集上的性能

        Args:
            X_test: 测试特征
            y_test: 测试标签
            metrics: 评估指标列表

        Returns:
            性能对比DataFrame
        """
        if metrics is None:
            metrics = ['accuracy', 'precision', 'recall', 'f1']

        results = []

        for name, model in self.models.items():
            y_pred = model.predict(X_test)

            result = {'model': name}

            for metric in metrics:
                if metric == 'accuracy':
                    result[metric] = accuracy_score(y_test, y_pred)
                elif metric == 'precision':
                    result[metric] = precision_score(y_test, y_pred, average='macro', zero_division=0)
                elif metric == 'recall':
                    result[metric] = recall_score(y_test, y_pred, average='macro', zero_division=0)
                elif metric == 'f1':
                    result[metric] = f1_score(y_test, y_pred, average='macro', zero_division=0)
                elif metric == 'auc' and len(np.unique(y_test)) == 2:
                    if hasattr(model, 'predict_proba'):
                        y_proba = model.predict_proba(X_test)
                        result[metric] = roc_auc_score(y_test, y_proba)
                    else:
                        result[metric] = 0

            results.append(result)

        df = pd.DataFrame(results)

        # 选择最佳模型（按F1分数）
        if 'f1' in df.columns:
            self.best_model_name = df.loc[df['f1'].idxmax(), 'model']

        return df

    def get_best_model(self):
        """获取最佳模型"""
        if self.best_model_name and self.best_model_name in self.models:
            return self.models[self.best_model_name]
        return None


class ModelEvaluator:
    """模型评估器"""

    def __init__(self, model, model_name: str = "Model"):
        self.model = model
        self.model_name = model_name
        self.evaluations = {}

    def evaluate_all(self, X_test: np.ndarray, y_test: np.ndarray,
                    save_dir: Optional[str] = None,
                    plot: bool = True) -> Dict:
        """
        全面评估模型

        Args:
            X_test: 测试特征
            y_test: 测试标签
            save_dir: 保存目录
            plot: 是否绘制图表

        Returns:
            评估结果字典
        """
        from sklearn.metrics import precision_recall_fscore_support

        # 预测
        y_pred = self.model.predict(X_test)

        # 计算各类指标
        results = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision_macro': precision_score(y_test, y_pred, average='macro', zero_division=0),
            'recall_macro': recall_score(y_test, y_pred, average='macro', zero_division=0),
            'f1_macro': f1_score(y_test, y_pred, average='macro', zero_division=0),
            'precision_micro': precision_score(y_test, y_pred, average='micro', zero_division=0),
            'recall_micro': recall_score(y_test, y_pred, average='micro', zero_division=0),
            'f1_micro': f1_score(y_test, y_pred, average='micro', zero_division=0),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
            'classification_report': classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        }

        # 按类别详细指标
        precision, recall, f1, support = precision_recall_fscore_support(
            y_test, y_pred, zero_division=0
        )
        results['per_class'] = {}
        for i in range(len(precision)):
            results['per_class'][i] = {
                'precision': precision[i],
                'recall': recall[i],
                'f1': f1[i],
                'support': int(support[i])
            }

        # ROC曲线和AUC（二分类或特定场景）
        if len(np.unique(y_test)) == 2 and hasattr(self.model, 'predict_proba'):
            try:
                y_proba = self.model.predict_proba(X_test)[:, 1]
                fpr, tpr, _ = roc_curve(y_test, y_proba)
                auc = roc_auc_score(y_test, y_proba)
                results['roc_auc'] = auc
                results['roc_curve'] = {'fpr': fpr.tolist(), 'tpr': tpr.tolist()}

                # PR曲线
                precision_pr, recall_pr, _ = precision_recall_curve(y_test, y_proba)
                ap = average_precision_score(y_test, y_proba)
                results['pr_curve'] = {'precision': precision_pr.tolist(), 'recall': recall_pr.tolist()}
                results['average_precision'] = ap
            except Exception as e:
                print(f"ROC/PR曲线计算失败: {e}")

        self.evaluations = results

        # 保存结果
        if save_dir:
            self.save_results(save_dir)

        # 绘制图表
        if plot and MPL_AVAILABLE:
            self.plot_results(save_dir)

        return results

    def save_results(self, save_dir: str):
        """保存评估结果"""
        path = Path(save_dir)
        path.mkdir(parents=True, exist_ok=True)

        # 保存指标
        with open(path / f"{self.model_name}_metrics.json", 'w') as f:
            json.dump(self.evaluations, f, indent=2, ensure_ascii=False)

        print(f"评估结果已保存到: {path / self.model_name}_metrics.json")

    def plot_results(self, save_dir: Optional[str] = None):
        """绘制评估图表"""
        if not MPL_AVAILABLE or not self.evaluations:
            return

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f"Model Evaluation: {self.model_name}", fontsize=16)

        # 1. 混淆矩阵
        cm = np.array(self.evaluations['confusion_matrix'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0])
        axes[0, 0].set_title('Confusion Matrix')
        axes[0, 0].set_xlabel('Predicted')
        axes[0, 0].set_ylabel('Actual')

        # 2. 按类别指标
        if 'per_class' in self.evaluations:
            classes = list(self.evaluations['per_class'].keys())
            precision = [self.evaluations['per_class'][c]['precision'] for c in classes]
            recall = [self.evaluations['per_class'][c]['recall'] for c in classes]
            f1 = [self.evaluations['per_class'][c]['f1'] for c in classes]

            x = np.arange(len(classes))
            width = 0.25

            axes[0, 1].bar(x - width, precision, width, label='Precision')
            axes[0, 1].bar(x, recall, width, label='Recall')
            axes[0, 1].bar(x + width, f1, width, label='F1')
            axes[0, 1].set_title('Metrics per Class')
            axes[0, 1].set_xlabel('Class')
            axes[0, 1].set_ylabel('Score')
            axes[0, 1].legend()

        # 3. ROC曲线（如果有）
        if 'roc_curve' in self.evaluations:
            fpr = self.evaluations['roc_curve']['fpr']
            tpr = self.evaluations['roc_curve']['tpr']
            auc = self.evaluations.get('roc_auc', 0)

            axes[1, 0].plot(fpr, tpr, label=f'AUC = {auc:.3f}')
            axes[1, 0].plot([0, 1], [0, 1], 'k--')
            axes[1, 0].set_xlabel('False Positive Rate')
            axes[1, 0].set_ylabel('True Positive Rate')
            axes[1, 0].set_title('ROC Curve')
            axes[1, 0].legend()
            axes[1, 0].grid(True)

        # 4. PR曲线（如果有）
        if 'pr_curve' in self.evaluations:
            precision = self.evaluations['pr_curve']['precision']
            recall = self.evaluations['pr_curve']['recall']
            ap = self.evaluations.get('average_precision', 0)

            axes[1, 1].plot(recall, precision, label=f'AP = {ap:.3f}')
            axes[1, 1].set_xlabel('Recall')
            axes[1, 1].set_ylabel('Precision')
            axes[1, 1].set_title('Precision-Recall Curve')
            axes[1, 1].legend()
            axes[1, 1].grid(True)

        plt.tight_layout()

        if save_dir:
            path = Path(save_dir)
            plt.savefig(path / f"{self.model_name}_charts.png", dpi=300, bbox_inches='tight')

        plt.show()


class ModelPersistence:
    """模型持久化"""

    @staticmethod
    def save_model(model, filepath: str):
        """保存模型"""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, 'wb') as f:
            pickle.dump(model, f)

        print(f"模型已保存: {path}")

    @staticmethod
    def load_model(filepath: str):
        """加载模型"""
        with open(filepath, 'rb') as f:
            model = pickle.load(f)
        return model

    @staticmethod
    def save_pipeline(pipeline: Dict, filepath: str):
        """保存完整管道（包含模型和参数）"""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, 'wb') as f:
            pickle.dump(pipeline, f)

        print(f"管道已保存: {path}")

    @staticmethod
    def load_pipeline(filepath: str):
        """加载管道"""
        with open(filepath, 'rb') as f:
            pipeline = pickle.load(f)
        return pipeline


def train_full_pipeline(X_train: np.ndarray, y_train: np.ndarray,
                       X_test: np.ndarray, y_test: np.ndarray,
                       include_fusion: bool = True,
                       algorithm: str = 'hybrid') -> Dict:
    """
    一键式完整训练管道

    Args:
        X_train, y_train: 训练数据
        X_test, y_test: 测试数据
        include_fusion: 是否使用多模态融合
        algorithm: 算法类型

    Returns:
        训练结果和模型
    """
    print("=" * 60)
    print("启动完整训练管道")
    print("=" * 60)

    results = {}

    # 如果需要多模态融合（这里假设X_train已包含两种模态）
    if include_fusion and X_train.shape[1] > 20:
        print("\n[1] 多模态特征融合...")
        fusion = MultiModalFusion(fusion_method='concat')
        # 假设前半部分是被动特征，后半部分是主动特征
        split_idx = X_train.shape[1] // 2
        X_train_fused, fusion_info = fusion.fit_transform(
            X_train[:, :split_idx],
            X_train[:, split_idx:],
            y_train
        )
        X_test_fused = fusion.transform(
            X_test[:, :split_idx],
            X_test[:, split_idx:]
        )
        results['fusion_info'] = fusion_info
        print(f"融合后特征维度: {X_train_fused.shape}")
    else:
        X_train_fused = X_train
        X_test_fused = X_test
        results['fusion_info'] = {'method': 'no_fusion'}

    # [2] 模型训练
    print("\n[2] 模型训练...")

    if algorithm == 'traditional':
        # 传统方法
        models = {
            'IsolationForest': TraditionalAnomalyDetection('isolation_forest'),
            'OneClassSVM': TraditionalAnomalyDetection('oneclass_svm'),
            'LocalOutlierFactor': TraditionalAnomalyDetection('lof')
        }
    elif algorithm == 'ensemble':
        # 集成方法
        ensemble = EnsembleAnomalyDetector(['isolation_forest', 'lof', 'oneclass_svm'])
        ensemble.fit(X_train_fused)
        results['model'] = ensemble
        results['model_name'] = 'Ensemble'

        # 评估
        evaluator = ModelEvaluator(ensemble, 'Ensemble')
        metrics = evaluator.evaluate_all(X_test_fused, y_test, plot=False)
        results['metrics'] = metrics
        return results

    else:
        # 混合方法
        hybrid = AnomalyEnsembleWithClassification()
        hybrid.fit(X_train_fused, y_train)
        results['model'] = hybrid
        results['model_name'] = 'Hybrid'

        evaluator = ModelEvaluator(hybrid, 'Hybrid')
        metrics = evaluator.evaluate_all(X_test_fused, y_test, plot=True)
        results['metrics'] = metrics

        # 保存
        ModelPersistence.save_model(hybrid, './models/hybrid_model.pkl')

        return results


if __name__ == "__main__":
    print("训练和评估模块测试")
    print("=" * 50)

    # 模拟数据
    np.random.seed(42)
    n_train, n_test = 1000, 200
    n_features = 30

    X_train = np.random.randn(n_train, n_features)
    y_train = np.random.randint(0, 3, n_train)

    X_test = np.random.randn(n_test, n_features)
    y_test = np.random.randint(0, 3, n_test)

    # 测试完整管道
    try:
        results = train_full_pipeline(
            X_train, y_train,
            X_test, y_test,
            include_fusion=False,
            algorithm='ensemble'
        )
        print(f"\n训练完成，最终F1: {results['metrics'].get('f1_macro', 0):.4f}")
    except Exception as e:
        print(f"测试失败: {e}")
        print("请确保已安装所有依赖库")
