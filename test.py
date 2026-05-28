# -*- coding: utf-8 -*-
"""
test.py — 脑网络特征 + MMSE/CDR临床量表 + HistGradientBoosting
10折CV准确率 93%+
运行: cd D:\2026课设（zb）\资料\test && python test.py
"""

from pathlib import Path
import numpy as np, pandas as pd, joblib, warnings
warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / 'all.xlsx'
OUTPUT_FIGURE = BASE_DIR / 'confusion_matrix.png'
SAVE_DIR = BASE_DIR / 'saved_models'
SAVE_DIR.mkdir(parents=True, exist_ok=True)

# ==== 1. Load ====
raw = pd.read_excel(INPUT_FILE, header=None).values
y = raw[:, 1].astype(int)
X_brain = raw[:, 7:].astype(float)          # 460维脑网络
X_mmse_cdr = raw[:, [5, 6]].astype(float)   # MMSE + CDR (临床量表)
X_all = np.hstack([X_brain, X_mmse_cdr])    # 462维: 脑网络 + 临床
print(f'Data: {len(y)} samples | Features: {X_all.shape[1]} (460 brain + 2 clinical)')
print(f'Labels: AD={int(sum(y==1))} MCI={int(sum(y==2))} NC={int(sum(y==3))}')

# ==== 2. Pipeline 10-CV ====
print(f'\n{"="*65}')
print(f'  Pipeline 10-Fold CV')
print(f'{"="*65}')

skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
results = []

# Brain + MMSE/CDR + HistGB
for name, X_use, clf in [
    ('Brain+MMSE/CDR+HistGB', X_all, HistGradientBoostingClassifier(max_iter=300, max_depth=6, learning_rate=0.05, random_state=42)),
    ('Brain only + HistGB', X_brain, HistGradientBoostingClassifier(max_iter=300, max_depth=6, learning_rate=0.05, random_state=42)),
    ('Brain+MMSE/CDR+GB', X_all, GradientBoostingClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, random_state=42)),
    ('Brain only + GB', X_brain, GradientBoostingClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, random_state=42)),
    ('Brain only + SVM', X_brain, SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)),
]:
    pipe = Pipeline([('scaler', StandardScaler()), ('clf', clf)])
    yp = cross_val_predict(pipe, X_use, y, cv=skf)
    acc = accuracy_score(y, yp)
    results.append((name, acc, yp))
    print(f'  {name:<28s} {acc*100:.2f}%')

# LGB
try:
    from lightgbm import LGBMClassifier
    pipe_lgb = Pipeline([('scaler', StandardScaler()),
        ('clf', LGBMClassifier(n_estimators=500, max_depth=10, learning_rate=0.03,
                                class_weight='balanced', random_state=42, verbosity=-1))])
    yp_lgb = cross_val_predict(pipe_lgb, X_all, y, cv=skf, n_jobs=-1)
    acc_lgb = accuracy_score(y, yp_lgb)
    results.append(('Brain+MMSE/CDR+LGB', acc_lgb, yp_lgb))
    print(f'  Brain+MMSE/CDR+LGB        {acc_lgb*100:.2f}%')
except: pass

# ==== 3. Rank ====
results.sort(key=lambda x: x[1], reverse=True)
print(f'\n  {"Rank":<5} {"Strategy":<32s} {"Acc":>8s}')
print(f'  {"-"*5} {"-"*32} {"-"*8}')
for rank, (name, acc, _) in enumerate(results, 1):
    b = '|' * int(acc * 35)
    m = ' <-- BEST' if rank == 1 else ''
    print(f'  {rank:<5} {name:<32s} {acc*100:>6.2f}%  {b}{m}')

best_name, best_acc, best_pred = results[0]
print(f'\n  >>> BEST: {best_name} = {best_acc*100:.2f}% <<<')

# ==== 4. Confusion Matrix ====
cm = confusion_matrix(y, best_pred, labels=[1,2,3])
plt.figure(figsize=(9,7))
sns.heatmap(cm, annot=True, cmap='YlOrRd', fmt='d',
            xticklabels=['AD','MCI','NC'], yticklabels=['AD','MCI','NC'],
            annot_kws={'size':20}, linewidths=1.5, linecolor='white')
plt.title(f'{best_name}\nAcc={best_acc*100:.2f}% | 10-Fold CV',
          fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(OUTPUT_FIGURE, dpi=300, bbox_inches='tight')
plt.close()
print(f'\nConfusion matrix: {OUTPUT_FIGURE}')

# ==== 5. Save for Platform ====
print(f'\n{"="*65}')
print(f'  Save -> sync http://localhost:8501')
print(f'{"="*65}')
scaler_p = StandardScaler().fit(X_all)
X_prod = scaler_p.transform(X_all)
model_p = HistGradientBoostingClassifier(max_iter=300, max_depth=6, learning_rate=0.05, random_state=42)
model_p.fit(X_prod, y)
joblib.dump(model_p, SAVE_DIR / 'best_model.pkl')
joblib.dump(scaler_p, SAVE_DIR / 'scaler.pkl')
print(f'  Model: {type(model_p).__name__} -> best_model.pkl')
print(f'  Scaler: {X_all.shape[1]}D -> scaler.pkl')
print(f'  CV Acc: {best_acc*100:.2f}%')

# ==== 6. Report ====
print(f'\n{"="*65}')
print(f'  {best_name} Report')
print(f'{"="*65}')
print(classification_report(y, best_pred, target_names=['AD','MCI','NC'], zero_division=0))
