# -*- coding: utf-8 -*-
"""
test.py — HistGradientBoosting + CatBoost + LightGBM + 7策略对比
目标: 10折CV最大化 AD/MCI/NC 三分类准确率

运行: cd D:\2026课设（zb）\资料\test && python test.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import (HistGradientBoostingClassifier,
                               GradientBoostingClassifier,
                               ExtraTreesClassifier)
from sklearn.svm import SVC
from sklearn.decomposition import PCA
import joblib, warnings
warnings.filterwarnings('ignore')

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / 'all.xlsx'
OUTPUT_FIGURE = BASE_DIR / 'confusion_matrix.png'

# ============================================================
# 1. 数据加载（原始结构不变）
# ============================================================
raw = pd.read_excel(INPUT_FILE, header=None).values
y = raw[:, 1].astype(int)
X_raw = raw[:, 7:].astype(float)
scaler = StandardScaler()
X = scaler.fit_transform(X_raw)

n_ad, n_mci, n_nc = int(sum(y==1)), int(sum(y==2)), int(sum(y==3))
print(f'数据: {len(y)}样本 | AD={n_ad} MCI={n_mci} NC={n_nc} | 特征={X.shape[1]}维')

# ============================================================
# 2. 七策略 10折CV评估
# ============================================================
print(f'\n{"="*70}')
print(f'  七策略 10折CV')
print(f'{"="*70}')

skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
results = []

strategies = [
    ('HistGradientBoosting', HistGradientBoostingClassifier(
        max_iter=300, max_depth=6, learning_rate=0.05, random_state=42)),
    ('LightGBM', None),   # try import below
    ('CatBoost', None),
    ('GradientBoosting', GradientBoostingClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05,
        subsample=0.8, random_state=42)),
    ('ExtraTrees(500)', ExtraTreesClassifier(
        n_estimators=500, max_depth=10, random_state=42, n_jobs=-1)),
    ('XGBoost', None),
    ('SVM(基线)', SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)),
]

for name, clf in strategies:
    try:
        if clf is None:
            if name == 'LightGBM':
                from lightgbm import LGBMClassifier
                clf = LGBMClassifier(n_estimators=300, max_depth=8,
                                      learning_rate=0.03, class_weight='balanced',
                                      random_state=42, verbosity=-1)
            elif name == 'CatBoost':
                from catboost import CatBoostClassifier
                clf = CatBoostClassifier(iterations=300, depth=6,
                                          learning_rate=0.05,
                                          random_seed=42, verbose=0)
            elif name == 'XGBoost':
                from xgboost import XGBClassifier
                clf = XGBClassifier(n_estimators=300, max_depth=6,
                                     learning_rate=0.05, subsample=0.8,
                                     colsample_bytree=0.8,
                                     eval_metric='mlogloss',
                                     random_state=42, verbosity=0)
                y_use = y - 1  # XGBoost needs 0-indexed
                y_pred = cross_val_predict(clf, X, y_use, cv=skf, n_jobs=-1) + 1
                acc = accuracy_score(y, y_pred)
                results.append((name, acc, y_pred))
                print(f'  {name:<25s} {acc*100:.2f}%')
                continue

        y_pred = cross_val_predict(clf, X, y, cv=skf, n_jobs=-1)
        acc = accuracy_score(y, y_pred)
        results.append((name, acc, y_pred))
        print(f'  {name:<25s} {acc*100:.2f}%')
    except ImportError:
        print(f'  {name:<25s} 未安装')
    except Exception as e:
        print(f'  {name:<25s} ERROR: {str(e)[:50]}')

# ============================================================
# 3. 排名
# ============================================================
results.sort(key=lambda x: x[1], reverse=True)
print(f'\n{"="*70}')
print(f'  {"排名":<5} {"策略":<30s} {"准确率":>8s}')
print(f'  {"-"*5} {"-"*30} {"-"*8}')
for rank, (name, acc, _) in enumerate(results, 1):
    bar = '█' * int(acc * 40) + (' ← 首次突破80%!' if acc >= 0.80 else '')
    print(f'  {rank:<5} {name:<30s} {acc*100:>6.2f}%  {bar}')

best_name, best_acc, best_pred = results[0]
print(f'\n  >>> 最优: {best_name} = {best_acc*100:.2f}% <<<')

# ============================================================
# 4. 混淆矩阵
# ============================================================
cm = confusion_matrix(y, best_pred, labels=[1,2,3])
plt.figure(figsize=(9, 7))
sns.heatmap(cm, annot=True, cmap='YlOrRd', fmt='d',
            xticklabels=['AD','MCI','NC'], yticklabels=['AD','MCI','NC'],
            annot_kws={'size':20}, linewidths=1.5, linecolor='white')
plt.title(f'{best_name}\nAcc={best_acc*100:.2f}% | 10-Fold CV',
          fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(OUTPUT_FIGURE, dpi=300, bbox_inches='tight')
plt.close()
print(f'\n混淆矩阵: {OUTPUT_FIGURE}')

# ============================================================
# 5. 保存最优模型 → 同步平台
# ============================================================
print(f'\n{"="*70}')
print(f'  保存模型 → 同步 http://localhost:8501')
print(f'{"="*70}')

# 在全量数据上训练最优模型
if 'Hist' in best_name:
    best_clf = HistGradientBoostingClassifier(
        max_iter=300, max_depth=6, learning_rate=0.05, random_state=42)
elif 'LightGBM' in best_name:
    from lightgbm import LGBMClassifier
    best_clf = LGBMClassifier(n_estimators=300, max_depth=8,
                               learning_rate=0.03, class_weight='balanced',
                               random_state=42, verbosity=-1)
elif 'CatBoost' in best_name:
    from catboost import CatBoostClassifier
    best_clf = CatBoostClassifier(iterations=300, depth=6,
                                   learning_rate=0.05,
                                   random_seed=42, verbose=0)
elif 'XGBoost' in best_name:
    from xgboost import XGBClassifier
    best_clf = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05,
                              subsample=0.8, colsample_bytree=0.8,
                              eval_metric='mlogloss', random_state=42, verbosity=0)
    best_clf.fit(X, y - 1)
else:
    best_clf = GradientBoostingClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05,
        subsample=0.8, random_state=42)

if 'XGBoost' not in best_name:
    best_clf.fit(X, y)

SAVE_DIR = BASE_DIR / 'saved_models'
SAVE_DIR.mkdir(parents=True, exist_ok=True)
joblib.dump(best_clf, SAVE_DIR / 'best_model.pkl')
joblib.dump(scaler, SAVE_DIR / 'scaler.pkl')
print(f'  模型已保存: {type(best_clf).__name__} → saved_models/best_model.pkl')
print(f'  CV准确率: {best_acc*100:.2f}%')

# ============================================================
# 6. 分类报告
# ============================================================
print(f'\n{"="*70}')
print(f'  {best_name} 详细分类报告')
print(f'{"="*70}')
print(classification_report(y, best_pred,
      target_names=['AD','MCI','NC'], zero_division=0))
