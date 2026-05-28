# -*- coding: utf-8 -*-
"""
=============================================================================
  main.py — 脑网络AD/MCI/NC分类 主入口
  串联 DataLoader → FeaturePipeline → Classifier → Visualizer 四模块
=============================================================================
  运行方式:
    cd D:\2026课设（zb）\资料\test
    python model_code/main.py

  输出:
    saved_models/     — scaler.pkl, selector.pkl, 最优模型.pkl
    results/          — 混淆矩阵、准确率柱状图、RF重要性、ROC曲线、CSV
=============================================================================
"""

import sys
from pathlib import Path

# 确保能找到 model_code 包
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model_code.data_loader import ADNIDataLoader
from model_code.feature_pipeline import SecureFeaturePipeline
from model_code.classifier import ADNIClassifier
from model_code.visualizer import ResultVisualizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pandas as pd
import numpy as np


def main():
    # ================================================================
    # 路径配置
    # ================================================================
    BASE_DIR = Path(__file__).resolve().parent.parent  # test/
    DATA_FILE = BASE_DIR / 'all.xlsx'
    AAL_FILE = BASE_DIR.parent / 'AAL90_region_info.xls'
    SAVE_DIR = BASE_DIR / 'saved_models'
    RESULT_DIR = BASE_DIR / 'results'

    # ================================================================
    # Step 1: 数据加载
    # ================================================================
    print('\n' + '█' * 65)
    print('█  AD/MCI/NC 脑网络分类系统 — 模块化流水线')
    print('█' * 65)

    print('\n[Step 1/6] 加载数据...')
    loader = ADNIDataLoader(DATA_FILE)
    loader.static_impute('median')
    loader.describe()

    X_raw, y, demo = loader.get_data()

    # ================================================================
    # Step 2: 训练/测试集划分（先划分，防止数据泄露）
    # ================================================================
    print('\n[Step 2/6] 划分训练/测试集 (80%/20%, 分层抽样)...')
    X_train, X_test, y_train, y_test = train_test_split(
        X_raw, y, test_size=0.2, stratify=y, random_state=42)

    print(f'  训练集: {X_train.shape[0]} 样本')
    for lbl, name in zip([1, 2, 3], ['AD', 'MCI', 'NC']):
        print(f'    {name}: {int(np.sum(y_train==lbl))}')
    print(f'  测试集: {X_test.shape[0]} 样本')
    for lbl, name in zip([1, 2, 3], ['AD', 'MCI', 'NC']):
        print(f'    {name}: {int(np.sum(y_test==lbl))}')

    # ================================================================
    # Step 3: 特征工程（零泄露：仅训练集 fit）
    # ================================================================
    print('\n[Step 3/6] 特征工程 (训练集fit, 测试集transform)...')
    pipeline = SecureFeaturePipeline(k=100)  # ANOVA选前100维
    X_train_t = pipeline.fit_transform(X_train, y_train)
    X_test_t = pipeline.transform(X_test)     # ★ 只transform, 不fit

    selected = pipeline.get_selected_indices()
    print(f'  特征选择: {X_train.shape[1]} → {X_train_t.shape[1]}')
    print(f'  前10个选中特征索引: {selected[:10].tolist()}')

    # 保存 pipeline
    pipeline.save(SAVE_DIR)

    # ================================================================
    # Step 4: 多分类器训练
    # ================================================================
    print('\n[Step 4/6] 多分类器训练与10折交叉验证...')
    trainer = ADNIClassifier(
        rf_n_estimators=200, rf_max_depth=8,
        gb_n_estimators=100, gb_max_depth=3, svm_c=1.0)
    results = trainer.train_all(X_train_t, y_train, cv_folds=10)

    # 导出 CSV
    trainer.export_results_csv(RESULT_DIR / 'classification_results.csv')

    # 在全量训练数据上拟合最优模型
    print('\n  拟合最优模型 (全量训练数据)...')
    trainer.fit_best(X_train_t, y_train)
    trainer.save_best(SAVE_DIR)

    # ================================================================
    # Step 5: 测试集评估
    # ================================================================
    print('\n[Step 5/6] 测试集评估...')
    from sklearn.metrics import accuracy_score, classification_report

    y_test_pred = trainer.best_model.predict(X_test_t)
    test_acc = accuracy_score(y_test, y_test_pred)
    print(f'\n  >>> 测试集准确率 ({trainer.best_name}): '
          f'{test_acc*100:.2f}% <<<')
    print('\n  分类报告:')
    print(classification_report(
        y_test, y_test_pred,
        target_names=['AD', 'MCI', 'NC'],
        zero_division=0))

    # ================================================================
    # Step 6: 生成论文图表
    # ================================================================
    print('\n[Step 6/6] 生成论文图表...')

    # 用交叉验证的预测结果生成图表（比测试集结果更稳定）
    viz = ResultVisualizer(output_dir=RESULT_DIR, dpi=300)

    # 加载 AAL90 脑区信息
    try:
        aal_df = pd.read_excel(AAL_FILE, engine='xlrd')
        # 清理：取前90行有效数据
        aal_clean = pd.DataFrame({
            'Abbr': [str(aal_df.iloc[i, 3]) for i in range(1, 91)],
            'Name': [str(aal_df.iloc[i, 1]) for i in range(1, 91)],
        })
    except Exception:
        aal_clean = None

    # 为特征重要性图训练一个RF（用全量训练数据）
    rf_for_viz = RandomForestClassifier(
        n_estimators=500, criterion='entropy',
        max_depth=10, random_state=42, n_jobs=-1)
    rf_for_viz.fit(X_train_t, y_train)

    viz.generate_all(
        classifier_results=results,
        y_true=y_train,              # CV预测是针对训练集的
        best_name=trainer.best_name,
        rf_model=rf_for_viz,
        aal_df=aal_clean,
        feature_indices=selected,
    )

    # 额外：用最优模型在完整CV预测上的混淆矩阵
    # （results中已有交叉验证预测值y_pred）

    # ================================================================
    # 完成
    # ================================================================
    print('\n' + '█' * 65)
    print('█  全部完成！')
    print('█' * 65)
    print(f'  最优模型: {trainer.best_name}')
    print(f'  交叉验证准确率: '
          f'{next(r for r in results if r["name"]==trainer.best_name)["accuracy"]*100:.2f}%')
    print(f'  测试集准确率: {test_acc*100:.2f}%')
    print(f'  模型保存: {SAVE_DIR}')
    print(f'  图表保存: {RESULT_DIR}')
    print('█' * 65)


if __name__ == '__main__':
    main()
