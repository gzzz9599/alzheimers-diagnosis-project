# -*- coding: utf-8 -*-
"""
=============================================================================
  模块1: ADNIDataLoader — 数据加载与静态预处理
=============================================================================
  功能:
    1. 加载 ADNI Excel 数据
    2. 解析列结构（分离标签/人口学/脑网络特征）
    3. 静态缺失值填充（中位数，不依赖全局统计）
    4. 输出数据结构摘要

  实际数据结构 (all.xlsx):
    col 0    — 组名字符串 "AD"
    col 1    — 数值标签 (1=AD, 2=MCI, 3=NC)
    col 2~6  — 人口学/临床: Sex, Weight, Age, MMSE, CDR
    col 7~16 — 全局脑网络属性 (10维): Cp,Lp,Gamma,Lambda,Sigma,Eg,Eloc,
               Assortativity,Hierarchy,Synchronization
    col 17~106  — BetweennessCentrality (90脑区)
    col 107~196 — DegreeCentrality (90脑区)
    col 197~286 — NodalClustCoeff (90脑区)
    col 287~376 — NodalEfficiency (90脑区)
    col 377~466 — NodalLocalEfficiency (90脑区)  [col467不含=取col7~466=460维]

  460维特征 = 10全局 + 5属性 × 90脑区
=============================================================================
"""

import numpy as np
import pandas as pd
from pathlib import Path


class ADNIDataLoader:
    """ADNI脑网络数据加载器

    负责加载Excel数据、解析列结构、静态缺失值处理、
    将原始数据组织为 (特征矩阵, 标签向量, 人口学DataFrame) 三元组。

    Attributes:
        raw: 原始 numpy 数组
        X_raw: 纯脑网络特征 (n_samples × 460)
        y: 类别标签 (n_samples,) 1=AD, 2=MCI, 3=NC
        demo: 人口学/临床信息 DataFrame
        n_samples: 样本数
        n_features: 特征维度
    """

    # ---- 列索引常量（方便后续维护）----
    COL_GROUP = 0        # 组名
    COL_LABEL = 1        # 数值标签
    # col 2~6: 人口学/临床（不作为特征）
    COL_FEATURE_START = 7   # 脑网络特征起始列
    COL_FEATURE_END = 467   # 脑网络特征结束列 (不含)，实际取col7~466共460维
    N_GLOBAL = 10           # 全局属性数
    N_NODAL_PER_TYPE = 90   # 每类节点属性数 (AAL90脑区)
    N_NODAL_TYPES = 5       # 节点属性种类数

    def __init__(self, excel_path):
        """
        Args:
            excel_path: all.xlsx 文件路径 (str 或 Path)
        """
        self.excel_path = Path(excel_path)
        self.raw = None
        self.X_raw = None
        self.y = None
        self.demo = None
        self.n_samples = 0
        self.n_features = 0
        self._load()

    # ================================================================
    # 内部加载
    # ================================================================
    def _load(self):
        """从Excel加载原始数据并解析列结构"""
        raw = pd.read_excel(self.excel_path, header=None).values
        self.raw = raw
        self.n_samples = raw.shape[0]

        # 标签: column 1 → 1=AD, 2=MCI, 3=NC
        self.y = raw[:, self.COL_LABEL].astype(int)

        # ★ 纯脑网络特征: col7 ~ col466 (460维)
        #   排除 col2~6 的人口学/临床数据，避免数据泄露
        self.X_raw = raw[:, self.COL_FEATURE_START:self.COL_FEATURE_END].astype(float)
        self.n_features = self.X_raw.shape[1]

        # 人口学/临床信息（仅用于描述统计，不参与建模）
        self.demo = pd.DataFrame({
            'Sex': raw[:, 2].astype(int),
            'Weight': raw[:, 3].astype(float),
            'Age': raw[:, 4].astype(float),
            'MMSE': raw[:, 5].astype(float),
            'CDR': raw[:, 6].astype(float),
            'Label': self.y,
            'Group': pd.Categorical.from_codes(
                self.y - 1, categories=['AD', 'MCI', 'NC']),
        })

    # ================================================================
    # 静态缺失值填充
    # ================================================================
    def static_impute(self, strategy='median'):
        """用中位数（或常数）填充缺失值。

        使用 numpy.nanmedian 做静态填充，不依赖任何外部统计信息，
        避免在训练/测试集划分前引入数据泄露。

        Args:
            strategy: 'median' (默认) 或 float 常数

        Returns:
            self (支持链式调用)
        """
        if strategy == 'median':
            col_medians = np.nanmedian(self.X_raw, axis=0)
            # 替换每列的 NaN 为该列中位数
            nan_mask = np.isnan(self.X_raw)
            for col in range(self.X_raw.shape[1]):
                if nan_mask[:, col].any():
                    self.X_raw[nan_mask[:, col], col] = col_medians[col]
        else:
            self.X_raw = np.nan_to_num(self.X_raw, nan=float(strategy))

        return self

    # ================================================================
    # 数据返回
    # ================================================================
    def get_data(self):
        """返回 (X_raw, y, demo) 三元组"""
        return self.X_raw, self.y, self.demo

    # ================================================================
    # 描述摘要
    # ================================================================
    def describe(self):
        """打印数据结构摘要（用于命令行输出或调试）"""
        n_ad = int(np.sum(self.y == 1))
        n_mci = int(np.sum(self.y == 2))
        n_nc = int(np.sum(self.y == 3))
        n_missing = int(np.sum(np.isnan(self.X_raw)))

        print('=' * 65)
        print('  ADNI Data Loader — 数据结构摘要')
        print('=' * 65)
        print(f'  文件: {self.excel_path.name}')
        print(f'  原始维度: {self.raw.shape}')
        print(f'  样本数:   {self.n_samples}')
        print(f'  类别分布: AD={n_ad}, MCI={n_mci}, NC={n_nc}')
        print(f'  特征维度: {self.n_features}')
        print(f'    ├─ 全局网络属性:      {self.N_GLOBAL} 维')
        print(f'    └─ 节点级属性:        {self.n_features - self.N_GLOBAL} 维')
        print(f'         (AAL90脑区 × {self.N_NODAL_TYPES}类属性: '
              f'BC/DC/NCC/NE/NLE)')
        print(f'  缺失值数: {n_missing}')
        print(f'  人口学列: Sex, Weight, Age, MMSE, CDR (不参与建模)')
        print('=' * 65)

    # ================================================================
    # 特征构成说明（静态方法，供外部调用和注释参考）
    # ================================================================
    @staticmethod
    def feature_composition():
        """返回460维特征的详细构成说明"""
        return [
            ('全局网络属性', 0, 10,
             'Cp, Lp, Gamma, Lambda, Sigma, Eg, Eloc, Assortativity, '
             'Hierarchy, Synchronization'),
            ('介数中心度 (BC)', 10, 100,
             'BetweennessCentrality × 90 AAL regions'),
            ('度中心度 (DC)', 100, 190,
             'DegreeCentrality × 90 AAL regions'),
            ('节点聚类系数 (NCC)', 190, 280,
             'NodalClustCoeff × 90 AAL regions'),
            ('节点效率 (NE)', 280, 370,
             'NodalEfficiency × 90 AAL regions'),
            ('节点局部效率 (NLE)', 370, 460,
             'NodalLocalEfficiency × 90 AAL regions'),
        ]
