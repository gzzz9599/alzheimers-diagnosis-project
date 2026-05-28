# -*- coding: utf-8 -*-
"""
=============================================================================
  模块4: ResultVisualizer — 论文级可视化结果输出
=============================================================================
  输出内容:
    1. 最优模型混淆矩阵热力图（AD/MCI/NC三分类）
    2. 多模型准确率对比柱状图
    3. 随机森林 Top20 特征重要性（映射AAL90脑区名）
    4. 多分类 ROC 曲线（ovr模式，每类一条+标注AUC）
    5. 分类器详细对比 CSV 表格

  所有图表: 300 DPI PNG，中文字体正常显示
=============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (roc_curve, auc, confusion_matrix)
from sklearn.preprocessing import label_binarize


# ---- 解决中文乱码 ----
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class ResultVisualizer:
    """论文级可视化器

    接收训练好的分类器结果，生成可直接插入论文的图表。

    Attributes:
        class_labels: 类别名称列表
        output_dir: 图片输出目录
        dpi: 输出分辨率
    """

    CLASS_LABELS = ['AD', 'MCI', 'NC']

    def __init__(self, output_dir='results', dpi=300):
        """
        Args:
            output_dir: 图片输出目录
            dpi: 输出分辨率
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.dpi = dpi

    # ================================================================
    # 1. 混淆矩阵
    # ================================================================
    def plot_confusion_matrix(self, y_true, y_pred, title='最佳模型',
                               filename='confusion_matrix.png'):
        """绘制混淆矩阵热力图

        Args:
            y_true: 真实标签
            y_pred: 预测标签
            title: 图标题前缀
            filename: 保存文件名
        """
        cm = confusion_matrix(y_true, y_pred, labels=[1, 2, 3])

        fig, ax = plt.subplots(figsize=(7, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='YlOrRd',
                    xticklabels=self.CLASS_LABELS,
                    yticklabels=self.CLASS_LABELS,
                    annot_kws={'size': 18}, ax=ax,
                    linewidths=1, linecolor='white')
        ax.set_title(f'{title} — 混淆矩阵', fontsize=15, fontweight='bold',
                     pad=15)
        ax.set_xlabel('预测标签', fontsize=13)
        ax.set_ylabel('真实标签', fontsize=13)
        ax.tick_params(labelsize=12)

        plt.tight_layout()
        path = self.output_dir / filename
        plt.savefig(path, dpi=self.dpi, bbox_inches='tight')
        plt.close()
        print(f'  [图] 混淆矩阵已保存: {path}')

    # ================================================================
    # 2. 准确率对比柱状图
    # ================================================================
    def plot_accuracy_bar(self, results, filename='accuracy_bar.png'):
        """绘制多模型准确率对比柱状图

        Args:
            results: ADNIClassifier.results 列表
            filename: 保存文件名
        """
        sorted_r = sorted(results, key=lambda x: x['accuracy'], reverse=True)
        names = [r['name'] for r in sorted_r]
        accs = [r['accuracy'] * 100 for r in sorted_r]
        colors = ['#E53935' if i == 0 else '#42A5F5'
                  for i in range(len(names))]

        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.bar(range(len(names)), accs, color=colors,
                      edgecolor='white', linewidth=1.5)
        for bar, acc in zip(bars, accs):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.8, f'{acc:.2f}%',
                    ha='center', va='bottom', fontsize=12, fontweight='bold')
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=20, ha='right', fontsize=11)
        ax.set_ylabel('准确率 (%)', fontsize=13)
        ax.set_title('多模型 AD/MCI/NC 三分类准确率对比 (10-Fold CV)',
                     fontsize=14, fontweight='bold')
        ax.set_ylim(0, max(accs) * 1.18)
        ax.grid(axis='y', alpha=0.3)

        plt.tight_layout()
        path = self.output_dir / filename
        plt.savefig(path, dpi=self.dpi, bbox_inches='tight')
        plt.close()
        print(f'  [图] 准确率柱状图已保存: {path}')

    # ================================================================
    # 3. 随机森林特征重要性 (映射 AAL90)
    # ================================================================
    def plot_rf_importance(self, rf_model, feature_indices=None,
                           aal_df=None, top_n=20,
                           filename='rf_importance.png'):
        """绘制随机森林 Top N 特征重要性

        Args:
            rf_model: 训练好的 RandomForestClassifier
            feature_indices: 被选中的特征索引列表（None=全部460维）
            aal_df: AAL90 脑区 DataFrame (来自 AAL90_region_info.xls)
            top_n: 显示前N个特征
            filename: 保存文件名
        """
        importances = rf_model.feature_importances_
        indices = np.argsort(importances)[::-1]

        # 构建特征名称
        def _feature_name(idx):
            """将特征索引映射为可读名称"""
            # 如果传入了feature_indices，反向映射
            if feature_indices is not None:
                idx = feature_indices[idx] if idx < len(feature_indices) else idx

            if idx < 10:
                glob_names = ['Cp', 'Lp', 'Gamma', 'Lambda', 'Sigma',
                              'Eg', 'Eloc', 'Assortativity',
                              'Hierarchy', 'Synchronization']
                return glob_names[idx]
            else:
                # 节点级属性: 每90个一组
                local_idx = idx - 10
                attr_type = local_idx // 90
                region_idx = local_idx % 90
                attr_names = ['BC', 'DC', 'NCC', 'NE', 'NLE']
                attr = attr_names[min(attr_type, 4)]

                if aal_df is not None and region_idx < len(aal_df):
                    region = aal_df.iloc[region_idx]['Abbr']
                    return f'{attr}_{region}'
                return f'{attr}_R{region_idx}'

        top_indices = indices[:top_n]
        top_names = [_feature_name(i) for i in top_indices]

        fig, ax = plt.subplots(figsize=(12, 8))
        ax.barh(range(top_n), importances[top_indices][::-1],
                align='center', color='steelblue')
        ax.set_yticks(range(top_n))
        ax.set_yticklabels(top_names[::-1], fontsize=9)
        ax.set_xlabel('重要性', fontsize=13)
        ax.set_title(f'随机森林 Top {top_n} 特征重要性'
                     f' (AAL90脑区映射)',
                     fontsize=14, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)

        plt.tight_layout()
        path = self.output_dir / filename
        plt.savefig(path, dpi=self.dpi, bbox_inches='tight')
        plt.close()
        print(f'  [图] RF特征重要性已保存: {path}')

    # ================================================================
    # 4. 多分类 ROC 曲线
    # ================================================================
    def plot_roc_curves(self, y_true, y_proba,
                        filename='roc_curves.png'):
        """绘制多分类 ROC 曲线（One-vs-Rest 模式）

        Args:
            y_true: 真实标签 (1, 2, 3)
            y_proba: 预测概率 (n_samples × 3)
            filename: 保存文件名
        """
        y_bin = label_binarize(y_true, classes=[1, 2, 3])
        n_classes = y_bin.shape[1]

        fig, ax = plt.subplots(figsize=(8, 7))
        colors = ['#E53935', '#FF9800', '#4CAF50']

        for i in range(n_classes):
            fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=colors[i], linewidth=2.5,
                    label=f'{self.CLASS_LABELS[i]} '
                          f'(AUC = {roc_auc:.3f})')

        ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5,
                label='随机猜测')
        ax.set_xlim(0.0, 1.0); ax.set_ylim(0.0, 1.05)
        ax.set_xlabel('假阳性率 (FPR)', fontsize=13)
        ax.set_ylabel('真阳性率 (TPR)', fontsize=13)
        ax.set_title('多分类 ROC 曲线 (One-vs-Rest)', fontsize=14,
                     fontweight='bold')
        ax.legend(fontsize=12, loc='lower right')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        path = self.output_dir / filename
        plt.savefig(path, dpi=self.dpi, bbox_inches='tight')
        plt.close()
        print(f'  [图] ROC曲线已保存: {path}')

    # ================================================================
    # 5. 所有图表一键生成
    # ================================================================
    def generate_all(self, classifier_results, y_true, best_name,
                     rf_model=None, aal_df=None,
                     feature_indices=None):
        """一键生成全部论文图表

        Args:
            classifier_results: ADNIClassifier.train_all() 结果
            y_true: 真实标签
            best_name: 最优模型名称
            rf_model: 训练好的随机森林模型（可选）
            aal_df: AAL90脑区DataFrame（可选）
            feature_indices: ANOVA选中特征索引（可选）
        """
        print('\n' + '=' * 65)
        print('  生成论文图表...')
        print('=' * 65)

        # 找最优结果
        best_res = next(
            r for r in classifier_results if r['name'] == best_name)

        # 1. 混淆矩阵
        self.plot_confusion_matrix(
            y_true, best_res['y_pred'],
            title=f'{best_name} (准确率={best_res["accuracy"]*100:.1f}%)',
            filename='1_confusion_matrix.png')

        # 2. 准确率柱状图
        self.plot_accuracy_bar(
            classifier_results,
            filename='2_accuracy_bar.png')

        # 3. 特征重要性 (如果有RF模型)
        if rf_model is not None:
            self.plot_rf_importance(
                rf_model, feature_indices=feature_indices,
                aal_df=aal_df, top_n=20,
                filename='3_rf_importance.png')

        # 4. ROC曲线 (如果有概率输出)
        if best_res.get('y_proba') is not None:
            self.plot_roc_curves(
                y_true, best_res['y_proba'],
                filename='4_roc_curves.png')

        print('=' * 65)
