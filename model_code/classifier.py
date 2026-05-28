# -*- coding: utf-8 -*-
"""
=============================================================================
  模块3: ADNIClassifier — 多分类器训练与评估（模型工厂模式）
=============================================================================
  支持分类器:
    - GradientBoosting  (推荐最优模型)
    - RandomForest
    - SVM (RBF核)
    - GaussianNB

  评估指标:
    - 准确率 (Accuracy)
    - 宏平均 F1 (Macro F1)
    - 敏感度 / 召回率 (Sensitivity / Recall, 各类别)
    - 特异度 (Specificity, 各类别)
    - AUC (One-vs-Rest)

  训练策略:
    10折分层交叉验证 (StratifiedKFold)，使用 cross_val_predict
    获取所有样本的交叉验证预测值，计算上述全部指标。
=============================================================================
"""

import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from time import time

from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (accuracy_score, confusion_matrix,
                              precision_recall_fscore_support,
                              roc_auc_score)
from sklearn.svm import SVC
from sklearn.ensemble import (RandomForestClassifier,
                              GradientBoostingClassifier)
from sklearn.naive_bayes import GaussianNB


class ADNIClassifier:
    """多分类器训练与评估器（工厂模式）

    管理多个分类器的训练、交叉验证、评估指标计算和持久化。
    使用工厂字典映射分类器名称到其实例。

    Attributes:
        classifiers: 分类器字典 {name: (clf_instance, params_dict)}
        results: 训练结果列表 (train_all 后可用)
        best_name: 最优分类器名称
        best_model: 最优分类器实例（全数据训练后）
    """

    # 类别配置
    CLASS_LABELS = ['AD', 'MCI', 'NC']
    CLASS_NUMS = [1, 2, 3]

    def __init__(self, rf_n_estimators=200, rf_max_depth=8,
                 svm_c=1.0, gb_n_estimators=100, gb_max_depth=3):
        """初始化分类器工厂

        Args:
            rf_n_estimators: 随机森林树数量
            rf_max_depth: 随机森林最大深度
            svm_c: SVM 正则化参数 C
            gb_n_estimators: 梯度提升迭代次数
            gb_max_depth: 梯度提升最大深度
        """
        self.classifiers = {
            'GradientBoosting': (
                GradientBoostingClassifier(
                    n_estimators=gb_n_estimators,
                    max_depth=gb_max_depth,
                    random_state=42),
                {'n_estimators': gb_n_estimators,
                 'max_depth': gb_max_depth}
            ),
            'RandomForest': (
                RandomForestClassifier(
                    n_estimators=rf_n_estimators,
                    criterion='entropy',
                    max_depth=rf_max_depth,
                    random_state=42, n_jobs=-1),
                {'n_estimators': rf_n_estimators,
                 'max_depth': rf_max_depth}
            ),
            'SVM': (
                SVC(kernel='rbf', C=svm_c, gamma='scale',
                    probability=True, random_state=42),
                {'C': svm_c, 'kernel': 'rbf'}
            ),
            'GaussianNB': (
                GaussianNB(),
                {}
            ),
        }
        self.results = []
        self.best_name = None
        self.best_model = None
        self.best_params = None

    # ================================================================
    # 交叉验证训练全部模型
    # ================================================================
    def train_all(self, X, y, cv_folds=10):
        """对全部4个分类器做10折交叉验证训练与评估

        Args:
            X: 特征矩阵 (n_samples × n_features)
            y: 标签向量 (n_samples,)
            cv_folds: 交叉验证折数

        Returns:
            list[dict]: 每个分类器的评估结果
        """
        skf = StratifiedKFold(n_splits=cv_folds, shuffle=True,
                              random_state=42)
        self.results = []

        print(f'\n{"="*65}')
        print(f'  {cv_folds}-Fold Cross-Validation Results')
        print(f'{"="*65}')
        print(f'  {"Classifier":<20s} {"Acc":>6s}  {"MacroF1":>7s}  '
              f'{"AD_Recall":>9s}  {"MCI_Recall":>10s}  '
              f'{"NC_Recall":>9s}  {"Time":>5s}')
        print(f'  {"-"*20} {"-"*6}  {"-"*7}  {"-"*9}  {"-"*10}  '
              f'{"-"*9}  {"-"*5}')

        for clf_name, (clf, params) in self.classifiers.items():
            t0 = time()

            # 交叉验证预测
            y_pred = cross_val_predict(clf, X, y, cv=skf, n_jobs=-1)

            # 若有 predict_proba，也获取概率
            try:
                y_proba = cross_val_predict(
                    clf, X, y, cv=skf, method='predict_proba', n_jobs=-1)
            except Exception:
                y_proba = None

            elapsed = time() - t0

            # 计算全部指标
            metrics = self._compute_metrics(y, y_pred, y_proba)
            metrics['name'] = clf_name
            metrics['params'] = params
            metrics['time'] = elapsed
            metrics['y_pred'] = y_pred
            metrics['y_proba'] = y_proba
            self.results.append(metrics)

            # 打印单行结果
            print(f'  {clf_name:<20s} {metrics["accuracy"]*100:>5.1f}%  '
                  f'{metrics["macro_f1"]:>6.3f}  '
                  f'{metrics["recall"][0]:>8.3f}  '
                  f'{metrics["recall"][1]:>9.3f}  '
                  f'{metrics["recall"][2]:>8.3f}  '
                  f'{elapsed:>4.1f}s')

        # 找最优模型
        sorted_r = sorted(self.results,
                          key=lambda x: x['accuracy'], reverse=True)
        self.best_name = sorted_r[0]['name']
        self.best_params = sorted_r[0]['params']

        print(f'\n  >>> 最优模型: {self.best_name} '
              f'({sorted_r[0]["accuracy"]*100:.2f}%) <<<')

        return self.results

    # ================================================================
    # 指标计算（内部方法）
    # ================================================================
    def _compute_metrics(self, y_true, y_pred, y_proba=None):
        """计算完整的多分类评估指标

        Args:
            y_true: 真实标签
            y_pred: 预测标签
            y_proba: 预测概率 (n_samples × n_classes) 或 None

        Returns:
            dict: 包含所有指标的字典
        """
        acc = accuracy_score(y_true, y_pred)

        # 各类别 Precision / Recall / F1
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=self.CLASS_NUMS, zero_division=0)

        # 宏平均 F1
        macro_f1 = f1.mean()

        # 混淆矩阵
        cm = confusion_matrix(y_true, y_pred, labels=self.CLASS_NUMS)

        # 敏感度 = Recall (已在 rec 中)
        sensitivity = rec.copy()

        # 特异度 = TN / (TN + FP) per class
        specificity = np.zeros(len(self.CLASS_NUMS))
        for i in range(len(self.CLASS_NUMS)):
            tn = cm.sum() - cm[i, :].sum() - cm[:, i].sum() + cm[i, i]
            fp = cm[:, i].sum() - cm[i, i]
            specificity[i] = tn / (tn + fp) if (tn + fp) > 0 else 0.0

        # AUC (One-vs-Rest)
        auc = np.zeros(len(self.CLASS_NUMS))
        if y_proba is not None:
            for i, cls in enumerate(self.CLASS_NUMS):
                y_bin = (y_true == cls).astype(int)
                try:
                    auc[i] = roc_auc_score(y_bin, y_proba[:, i])
                except ValueError:
                    auc[i] = 0.0

        return {
            'accuracy': acc,
            'macro_f1': macro_f1,
            'precision': prec,
            'recall': rec,
            'f1': f1,
            'sensitivity': sensitivity,
            'specificity': specificity,
            'auc': auc,
            'confusion_matrix': cm,
        }

    # ================================================================
    # 拟合最佳模型（全训练数据）
    # ================================================================
    def fit_best(self, X, y):
        """用全部训练数据拟合最优分类器（供诊断平台加载使用）

        Args:
            X: 完整特征矩阵
            y: 完整标签向量

        Returns:
            self.best_model (拟合后的分类器实例)
        """
        clf, _ = self.classifiers[self.best_name]
        clf.fit(X, y)
        self.best_model = clf
        print(f'  最优模型 ({self.best_name}) 已在全量数据上拟合完成')
        return self.best_model

    # ================================================================
    # 单样本预测
    # ================================================================
    def predict_single(self, X_sample, model_name=None):
        """对单个样本进行预测

        Args:
            X_sample: 单个样本特征向量 (n_features,) 或 (1, n_features)
            model_name: 使用的模型名称，None 则用最优模型

        Returns:
            dict: {'class': int, 'class_name': str, 'proba': array or None}
        """
        if X_sample.ndim == 1:
            X_sample = X_sample.reshape(1, -1)

        name = model_name or self.best_name
        clf, _ = self.classifiers[name]

        if not hasattr(clf, 'classes_'):
            raise RuntimeError(f'{name} 尚未训练，请先调用 train_all()')

        pred_class = clf.predict(X_sample)[0]
        proba = None
        if hasattr(clf, 'predict_proba'):
            proba = clf.predict_proba(X_sample)[0]

        return {
            'class': int(pred_class),
            'class_name': self.CLASS_LABELS[pred_class - 1],
            'proba': proba,
        }

    # ================================================================
    # 结果导出
    # ================================================================
    def export_results_csv(self, save_path):
        """将交叉验证结果导出为CSV

        Args:
            save_path: CSV 保存路径
        """
        rows = []
        for r in sorted(self.results, key=lambda x: x['accuracy'],
                        reverse=True):
            rows.append({
                'Classifier': r['name'],
                'Accuracy(%)': round(r['accuracy'] * 100, 2),
                'Macro_F1': round(r['macro_f1'], 4),
                'AD_Precision': round(r['precision'][0], 4),
                'AD_Recall(Sensitivity)': round(r['recall'][0], 4),
                'AD_F1': round(r['f1'][0], 4),
                'AD_Specificity': round(r['specificity'][0], 4),
                'AD_AUC': round(r['auc'][0], 4),
                'MCI_Precision': round(r['precision'][1], 4),
                'MCI_Recall(Sensitivity)': round(r['recall'][1], 4),
                'MCI_F1': round(r['f1'][1], 4),
                'MCI_Specificity': round(r['specificity'][1], 4),
                'MCI_AUC': round(r['auc'][1], 4),
                'NC_Precision': round(r['precision'][2], 4),
                'NC_Recall(Sensitivity)': round(r['recall'][2], 4),
                'NC_F1': round(r['f1'][2], 4),
                'NC_Specificity': round(r['specificity'][2], 4),
                'NC_AUC': round(r['auc'][2], 4),
                'Time(s)': round(r['time'], 1),
            })
        df = pd.DataFrame(rows)
        df.to_csv(save_path, index=False, encoding='utf-8-sig')
        print(f'  结果已导出: {save_path}')
        return df

    # ================================================================
    # 持久化
    # ================================================================
    def save_best(self, save_dir):
        """保存最优模型到磁盘

        Args:
            save_dir: 保存目录
        """
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        if self.best_model is None:
            raise RuntimeError('请先调用 fit_best() 训练最优模型')

        model_path = save_dir / f'{self.best_name}_best_model.pkl'
        joblib.dump(self.best_model, model_path)
        print(f'  最优模型已保存: {model_path}')
        return model_path

    def load_model(self, model_path):
        """加载已保存的模型

        Args:
            model_path: 模型文件路径
        """
        self.best_model = joblib.load(model_path)
        print(f'  模型已加载: {model_path}')
        return self.best_model
