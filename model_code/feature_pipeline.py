# -*- coding: utf-8 -*-
"""
=============================================================================
  模块2: SecureFeaturePipeline — 零数据泄露特征工程流水线
=============================================================================
  核心设计原则:
    1. fit() 方法仅接受训练集数据
    2. transform() 方法仅使用已拟合的参数，不对新数据做任何 fit 操作
    3. 保证训练集→测试集之间严格隔离，彻底消除数据泄露

  流水线步骤:
    train_test_split (在外部 main.py 完成)
    └─ fit(X_train, y_train):         # 仅训练集
         ├─ StandardScaler.fit()
         └─ SelectKBest(f_classif).fit()
    └─ transform(X_test):             # 测试集 / 新样本
         ├─ StandardScaler.transform()   (使用已 fit 的参数)
         └─ SelectKBest.transform()       (使用已 fit 的参数)

  保存/加载:
    - save(dir):   保存 scaler.pkl + selector.pkl
    - load(dir):   加载已保存的 pipeline
=============================================================================
"""

import joblib
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif


class SecureFeaturePipeline:
    """零数据泄露特征工程流水线

    训练集 fit → 测试集 transform 的严格分离保证交叉验证和最终评估的公正性。

    Attributes:
        scaler: StandardScaler 实例（fit 后可用）
        selector: SelectKBest 实例（fit 后可用）
        is_fitted: 是否已完成 fit
        n_features_in: 输入特征维度
        n_features_out: 输出特征维度（k 值）
    """

    def __init__(self, k=100):
        """
        Args:
            k: ANOVA 筛选保留的特征数。None 表示不做特征选择
        """
        self.k = k
        self.scaler = StandardScaler()
        self.selector = None
        if k is not None:
            self.selector = SelectKBest(score_func=f_classif, k=k)
        self.is_fitted = False
        self.n_features_in = None
        self.n_features_out = k
        self._selected_indices = None  # 被选中特征的原始索引

    # ================================================================
    # fit: 仅在训练集上拟合
    # ================================================================
    def fit(self, X_train, y_train):
        """在训练集上拟合标准化器和特征选择器。

        调用此方法后，pipeline 进入已拟合状态，
        可用 transform() 转换任意数据。

        Args:
            X_train: 训练集特征 (n_train × n_features)
            y_train: 训练集标签 (n_train,)

        Returns:
            self (支持链式调用)
        """
        self.n_features_in = X_train.shape[1]

        # Step 1: 标准化器拟合
        self.scaler.fit(X_train)

        # Step 2: ANOVA 特征选择器拟合
        if self.selector is not None:
            k_actual = min(self.k, X_train.shape[1])
            self.selector.set_params(k=k_actual)
            self.n_features_out = k_actual
            self.selector.fit(X_train, y_train)
            self._selected_indices = np.where(
                self.selector.get_support())[0]

        self.is_fitted = True
        return self

    # ================================================================
    # transform: 使用已拟合参数转换（绝不 fit）
    # ================================================================
    def transform(self, X):
        """使用已拟合参数转换数据。

        仅执行 StandardScaler.transform() 和 SelectKBest.transform()，
        绝对不执行 fit 操作。如果 pipeline 未拟合会抛出异常。

        Args:
            X: 待转换数据 (n_samples × n_features)

        Returns:
            X_transformed: 标准化+特征选择后的数据

        Raises:
            RuntimeError: 如果 pipeline 未拟合
        """
        if not self.is_fitted:
            raise RuntimeError(
                'Pipeline 尚未拟合！请先调用 fit(X_train, y_train)。')

        # Step 1: 标准化（使用已拟合的参数）
        X_scaled = self.scaler.transform(X)

        # Step 2: 特征选择（使用已拟合的选择器）
        if self.selector is not None:
            X_selected = self.selector.transform(X_scaled)
        else:
            X_selected = X_scaled

        return X_selected

    # ================================================================
    # fit_transform 快捷方法（仅用于训练集）
    # ================================================================
    def fit_transform(self, X_train, y_train):
        """训练集上的 fit + transform 快捷方法

        Args:
            X_train: 训练集特征
            y_train: 训练集标签

        Returns:
            X_transformed
        """
        return self.fit(X_train, y_train).transform(X_train)

    # ================================================================
    # 特征查询
    # ================================================================
    def get_selected_indices(self):
        """返回被 ANOVA 选中的特征在原始460维中的索引列表。

        Returns:
            numpy array 或 None（如果未拟合或无特征选择）

        用途：可将索引映射到 AAL90 脑区名称
        """
        return self._selected_indices

    def get_feature_scores(self):
        """返回 ANOVA F 值（仅当 selector 已拟合时有效）。

        Returns:
            numpy array (n_features,) 或 None
        """
        if self.selector is not None and self.is_fitted:
            return self.selector.scores_
        return None

    # ================================================================
    # 持久化
    # ================================================================
    def save(self, save_dir):
        """将拟合后的 pipeline 保存到磁盘

        Args:
            save_dir: 保存目录路径 (str 或 Path)

        产出文件:
            save_dir/scaler.pkl
            save_dir/feature_selector.pkl
        """
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        joblib.dump(self.scaler, save_dir / 'scaler.pkl')
        if self.selector is not None:
            joblib.dump(self.selector, save_dir / 'feature_selector.pkl')
        print(f'  Pipeline 已保存到: {save_dir}')

    def load(self, save_dir):
        """从磁盘加载已保存的 pipeline

        Args:
            save_dir: 保存目录路径

        Returns:
            self (支持链式调用)
        """
        save_dir = Path(save_dir)

        scaler_path = save_dir / 'scaler.pkl'
        if not scaler_path.exists():
            raise FileNotFoundError(f'未找到标准化器: {scaler_path}')
        self.scaler = joblib.load(scaler_path)

        selector_path = save_dir / 'feature_selector.pkl'
        if selector_path.exists():
            self.selector = joblib.load(selector_path)
            self._selected_indices = np.where(
                self.selector.get_support())[0]
            self.n_features_out = self.selector.k

        self.is_fitted = True
        self.n_features_in = self.scaler.n_features_in_
        print(f'  Pipeline 已从 {save_dir} 加载')
        return self
