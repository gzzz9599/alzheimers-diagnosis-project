# -*- coding: utf-8 -*-
"""
test.py — 优化版
提升准确率的三项改进：纯脑网络特征 + StandardScaler + XGBoost
保持原始 all.xlsx 数据结构完全不变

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
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
import warnings
warnings.filterwarnings('ignore')

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / 'all.xlsx'
OUTPUT_FIGURE = BASE_DIR / 'confusion_matrix.png'

# ============================================================
# 1. 加载数据（原始结构完全不变）
# ============================================================
raw = pd.read_excel(INPUT_FILE, header=None).values
print(f'数据维度: {raw.shape}')

# 标签: col1 (col0=组名, col1=数值标签1=AD/2=MCI/3=NC)
y = raw[:, 1].astype(int)

# 纯脑网络特征: col7-col466 (460维)
# col2-6是人口学/临床数据(性别/体重/年龄/MMSE/CDR)，不参与建模
X_raw = raw[:, 7:].astype(float)

n_ad = int(np.sum(y == 1))
n_mci = int(np.sum(y == 2))
n_nc = int(np.sum(y == 3))
print(f'标签分布: AD={n_ad}, MCI={n_mci}, NC={n_nc}')
print(f'特征维度: {X_raw.shape[1]} (纯脑网络拓扑属性)')

# ============================================================
# 2. 特征标准化
# ============================================================
scaler = StandardScaler()
X = scaler.fit_transform(X_raw)
n_samples = len(y)
print(f'样本数: {n_samples}')

# ============================================================
# 3. 多模型 10折交叉验证
# ============================================================
print(f'\n{"="*60}')
print(f'  10折交叉验证结果')
print(f'{"="*60}')

skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
results = []

# --- 模型 A: SVM ---
svm = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
y_pred_svm = cross_val_predict(svm, X, y, cv=skf)
acc_svm = accuracy_score(y, y_pred_svm)
results.append(('SVM', acc_svm, y_pred_svm))

# --- 模型 B: 随机森林 ---
rf = RandomForestClassifier(n_estimators=200, criterion='entropy',
                            max_depth=8, random_state=42, n_jobs=-1)
y_pred_rf = cross_val_predict(rf, X, y, cv=skf, n_jobs=-1)
acc_rf = accuracy_score(y, y_pred_rf)
results.append(('RandomForest', acc_rf, y_pred_rf))

# --- 模型 C: XGBoost (try import) ---
try:
    from xgboost import XGBClassifier
    xgb = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                        eval_metric='mlogloss', random_state=42,
                        verbosity=0)
    # XGBoost 需要 0起始标签
    y_xgb = y - 1
    y_pred_xgb = cross_val_predict(xgb, X, y_xgb, cv=skf, n_jobs=-1) + 1
    acc_xgb = accuracy_score(y, y_pred_xgb)
    results.append(('XGBoost', acc_xgb, y_pred_xgb))
except ImportError:
    print('  [提示] XGBoost 未安装，跳过。pip install xgboost 可启用。')

# --- 模型 D: GradientBoosting ---
from sklearn.ensemble import GradientBoostingClassifier
gb = GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42)
y_pred_gb = cross_val_predict(gb, X, y, cv=skf)
acc_gb = accuracy_score(y, y_pred_gb)
results.append(('GradientBoosting', acc_gb, y_pred_gb))

# ============================================================
# 4. 排名 & 最优模型
# ============================================================
results.sort(key=lambda x: x[1], reverse=True)

print(f'\n{"排名":<6} {"模型":<22s} {"准确率":>8s}')
print(f'{"-"*6} {"-"*22} {"-"*8}')
for rank, (name, acc, _) in enumerate(results, 1):
    bar = '█' * int(acc * 40)
    print(f'  {rank:<4} {name:<22s} {acc*100:>6.2f}%  {bar}')

best_name, best_acc, best_pred = results[0]
print(f'\n  >>> 最优: {best_name} = {best_acc*100:.2f}% <<<')

# ============================================================
# 5. 混淆矩阵
# ============================================================
cm = confusion_matrix(y, best_pred, labels=[1, 2, 3])

plt.figure(figsize=(9, 7))
plt.tick_params(labelsize=15)
sns.heatmap(cm, annot=True, cmap='YlOrRd', fmt='d',
            xticklabels=['AD', 'MCI', 'NC'],
            yticklabels=['AD', 'MCI', 'NC'],
            annot_kws={'size': 20},
            linewidths=1.5, linecolor='white')
plt.title(f'{best_name}\nAcc={best_acc*100:.2f}% | 10-Fold CV',
          fontsize=16, fontweight='bold')
plt.xlabel('Predicted', fontsize=14)
plt.ylabel('True', fontsize=14)
plt.tight_layout()
plt.savefig(OUTPUT_FIGURE, dpi=300, bbox_inches='tight')
plt.close()
print(f'\n混淆矩阵已保存: {OUTPUT_FIGURE}')

# ============================================================
# 6. 详细分类报告
# ============================================================
print(f'\n{"="*60}')
print(f'  {best_name} 分类报告')
print(f'{"="*60}')
print(classification_report(y, best_pred,
      target_names=['AD', 'MCI', 'NC'], zero_division=0))
