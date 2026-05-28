# -*- coding: utf-8 -*-
"""
=============================================================================
  增强训练模块: GridSearch + VotingEnsemble + XGBoost
  版本: v2.0 → 升级为 v2.1
=============================================================================
"""

import joblib, numpy as np, pandas as pd
from pathlib import Path
from time import time
from sklearn.model_selection import (StratifiedKFold, GridSearchCV,
                                      cross_val_predict, train_test_split)
from sklearn.metrics import (accuracy_score, f1_score, recall_score,
                              precision_recall_fscore_support)
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import (RandomForestClassifier, VotingClassifier,
                               GradientBoostingClassifier)
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / 'all.xlsx'
SAVE_DIR = BASE_DIR / 'saved_models'
SAVE_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# 1. 数据加载
# ============================================================
print('='*60)
print('  v2.1 增强训练: GridSearch + Ensemble + XGBoost')
print('='*60)

raw = pd.read_excel(DATA_FILE, header=None)
X_raw = raw.iloc[:, 7:467].values.astype(float)
y = raw.iloc[:, 1].values.astype(int)
print(f'数据: {X_raw.shape[0]}样本 x {X_raw.shape[1]}特征')

X_train, X_test, y_train, y_test = train_test_split(
    X_raw, y, test_size=0.2, stratify=y, random_state=42)

scaler = StandardScaler()
selector = SelectKBest(f_classif, k=100)
X_tr = selector.fit_transform(scaler.fit_transform(X_train), y_train)
X_te = selector.transform(scaler.transform(X_test))

print(f'训练集: {X_tr.shape}, 测试集: {X_te.shape}')

# ============================================================
# 2. GridSearchCV 超参数优化
# ============================================================
print('\n[GridSearch] 超参数优化...')

param_grids = {
    'RandomForest': {
        'n_estimators': [100, 200, 300],
        'max_depth': [5, 8, 10, None],
        'min_samples_split': [2, 5],
    },
    'GradientBoosting': {
        'n_estimators': [50, 100, 200],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.05, 0.1, 0.2],
    },
    'SVM': {
        'C': [0.5, 1.0, 5.0, 10.0],
        'gamma': ['scale', 'auto', 0.01, 0.1],
    },
}

best_params = {}
for name, param_grid in param_grids.items():
    print(f'\n  搜索 {name} ...')
    if name == 'RandomForest':
        base = RandomForestClassifier(criterion='entropy', random_state=42, n_jobs=-1)
    elif name == 'GradientBoosting':
        base = GradientBoostingClassifier(random_state=42)
    else:
        base = SVC(kernel='rbf', probability=True, random_state=42)

    grid = GridSearchCV(base, param_grid, cv=5, scoring='accuracy',
                        n_jobs=-1, verbose=0)
    grid.fit(X_tr, y_train)
    best_params[name] = grid.best_params_
    print(f'    最优参数: {grid.best_params_}')
    print(f'    CV准确率: {grid.best_score_*100:.2f}%')

# ============================================================
# 3. 投票集成
# ============================================================
print('\n[Ensemble] 构建投票分类器...')

rf_best = RandomForestClassifier(criterion='entropy', random_state=42,
                                  n_jobs=-1, **best_params['RandomForest'])
gb_best = GradientBoostingClassifier(random_state=42,
                                      **best_params['GradientBoosting'])
svm_best = SVC(kernel='rbf', probability=True, random_state=42,
                **best_params['SVM'])
xgb_clf = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                         eval_metric='mlogloss',
                         random_state=42)

# XGBoost需要0起始标签 (1,2,3 → 0,1,2)
y_train_xgb = y_train - 1
y_test_xgb = y_test - 1

ensemble = VotingClassifier([
    ('rf', rf_best),
    ('gb', gb_best),
    ('svm', svm_best),
    ('xgb', xgb_clf),
], voting='soft')

# ============================================================
# 4. 全模型评估
# ============================================================
print('\n[Evaluation] 10折CV评估...')

all_models = {
    'RandomForest(Best)': rf_best,
    'GradientBoosting(Best)': gb_best,
    'SVM(Best)': svm_best,
    'XGBoost': xgb_clf,
    'GaussianNB': GaussianNB(),
}
# 需要0起始标签的模型
models_use_y0 = {'XGBoost'}
# Ensemble 单独处理（因为含有XGBoost）
ensemble = VotingClassifier([
    ('rf', rf_best),
    ('gb', gb_best),
    ('svm', svm_best),
    ('xgb', xgb_clf),
], voting='soft')
all_models['Ensemble(Voting)'] = ensemble
models_use_y0.add('Ensemble(Voting)')

skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
results = []

for name, clf in all_models.items():
    t0 = time()
    # XGBoost/Ensemble需要0起始标签
    y_tr_use = y_train_xgb if name in models_use_y0 else y_train
    y_pred = cross_val_predict(clf, X_tr, y_tr_use, cv=skf, n_jobs=-1)
    # 转回1起始以便统一计算指标
    if name in models_use_y0:
        y_pred = y_pred + 1
    acc = accuracy_score(y_train, y_pred)
    mf1 = f1_score(y_train, y_pred, average='macro', zero_division=0)
    rec = recall_score(y_train, y_pred, labels=[1,2,3], average=None, zero_division=0)
    elapsed = time() - t0
    results.append((name, acc, mf1, rec, elapsed))
    print(f'  {name:<25s} Acc={acc*100:.1f}%  MacroF1={mf1:.3f}  '
          f'AD={rec[0]:.3f} MCI={rec[1]:.3f} NC={rec[2]:.3f}  {elapsed:.1f}s')

# 排名
results.sort(key=lambda x: x[1], reverse=True)
best_name, best_acc, best_f1, best_rec, _ = results[0]

# 测试集评估
print(f'\n[Test] 最优模型测试集评估...')
best_clf = all_models[best_name]
y_tr_fit = y_train_xgb if best_name in models_use_y0 else y_train
y_te_use = y_test_xgb if best_name in models_use_y0 else y_test
best_clf.fit(X_tr, y_tr_fit)
y_te_pred = best_clf.predict(X_te)
if best_name in models_use_y0:
    y_te_pred = y_te_pred + 1
test_acc = accuracy_score(y_test, y_te_pred)
print(f'  {best_name} 测试集准确率: {test_acc*100:.2f}%')

# ============================================================
# 5. 保存资产（含版本元数据）
# ============================================================
print(f'\n[Save] 保存模型资产 v2.1...')

# 版本号
version = 'v2.1'
version_dir = SAVE_DIR / version
version_dir.mkdir(parents=True, exist_ok=True)

# 保存 best model
joblib.dump(best_clf, version_dir / 'best_model.pkl')

# 同时更新根目录（兼容现有 app.py）
joblib.dump(best_clf, SAVE_DIR / 'best_model.pkl')
joblib.dump(scaler, SAVE_DIR / 'scaler.pkl')
joblib.dump(selector, SAVE_DIR / 'feature_selector.pkl')

# 保存所有模型参数
registry = {
    'version': version,
    'best_model': best_name,
    'best_cv_acc': float(best_acc),
    'test_acc': float(test_acc),
    'n_samples': len(y),
    'n_features': X_tr.shape[1],
    'best_params': best_params,
    'all_results': [(n, float(a), float(f)) for n,a,f,_,_ in results],
}
joblib.dump(registry, version_dir / 'registry.pkl')

# 保存为CSV方便查阅
pd.DataFrame([{
    'Model': n, 'Accuracy': f'{a*100:.2f}%', 'MacroF1': f'{f:.3f}',
    'AD_Recall': f'{r[0]:.3f}', 'MCI_Recall': f'{r[1]:.3f}',
    'NC_Recall': f'{r[2]:.3f}',
} for n,a,f,r,_ in results]).to_csv(
    version_dir / 'model_comparison.csv', index=False, encoding='utf-8-sig')

print(f'\n  模型已保存到: {version_dir}')
print(f'  最优模型: {best_name} (CV={best_acc*100:.2f}%, Test={test_acc*100:.2f}%)')

# ============================================================
# 6. 输出最优模型用于更新平台指标
# ============================================================
print(f'\n{"="*60}')
print(f'  训练完成 — 可更新平台Bench表的数据:')
print(f'{"="*60}')
for n, a, f, r, _ in results:
    print(f'  {n:<25s} Acc={a*100:.1f}%  MacroF1={f:.3f}  '
          f'Rec=[{r[0]:.3f},{r[1]:.3f},{r[2]:.3f}]')
print(f'\n  最佳: {best_name}')
print(f'  CV准确率: {best_acc*100:.2f}%')
print(f'  测试集: {test_acc*100:.2f}%')
