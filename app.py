# -*- coding: utf-8 -*-
"""
=============================================================================
  AD/MCI/NC 脑网络智能辅助诊断平台 (Streamlit 前端 v2.4)
  =============================================================================
  架构: SDLC 解耦 → 数据层 / 推理引擎 / AAL90映射 / 可视化 / 审计日志

  启动:
    cd D:\2026课设（zb）\资料\test
    streamlit run app.py

  依赖资产 (saved_models/):
    - best_model.pkl      HistGradientBoosting 分类引擎 (462D)
    - scaler.pkl          标准化器 (462D)

  特征维度: 462D = 460D脑网络(col7-466) + 2D临床(col5-6: MMSE+CDR)

  设计红线:
    - 推理阶段严禁 .fit() / .fit_transform()
    - 零数据泄露，严格 .transform() / .predict()
=============================================================================
"""

from __future__ import annotations
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
from datetime import datetime
from time import time
import joblib
import warnings
import io
import base64
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

warnings.filterwarnings('ignore')

# ================================================================
# 全局: 中文字体 & 页面配置
# ================================================================
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei',
                                    'WenQuanYi Micro Hei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

st.set_page_config(
    page_title='AD/MCI/NC 脑网络诊断平台',
    page_icon='🧠',
    layout='wide',
    initial_sidebar_state='expanded',
)

# ================================================================
# 路径常量
# ================================================================
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / 'saved_models'
AAL_FILE = BASE_DIR.parent / 'AAL90_region_info.xls'
DATA_FILE = BASE_DIR / 'all.xlsx'

# ================================================================
# 1. SystemLogger — 日志持久化 (st.session_state)
# ================================================================
class SystemLogger:
    """跨刷新持久化日志流。

    使用 st.session_state 存储日志列表，前端 rerun 不丢失。
    """

    def __init__(self, max_lines: int = 200):
        self.key = '_system_log'
        self.max_lines = max_lines
        if self.key not in st.session_state:
            st.session_state[self.key] = []

    def _ts(self) -> str:
        return datetime.now().strftime('%H:%M:%S')

    def info(self, msg: str):
        st.session_state[self.key].append(f'[{self._ts()}] INFO  | {msg}')
        self._trim()

    def warn(self, msg: str):
        st.session_state[self.key].append(f'[{self._ts()}] WARN  | {msg}')
        self._trim()

    def error(self, msg: str):
        st.session_state[self.key].append(f'[{self._ts()}] ERROR | {msg}')
        self._trim()

    def _trim(self):
        if len(st.session_state[self.key]) > self.max_lines:
            st.session_state[self.key] = \
                st.session_state[self.key][-self.max_lines:]

    def get_logs(self, reverse: bool = True):
        logs = st.session_state[self.key]
        return logs[::-1] if reverse else logs

    def clear(self):
        st.session_state[self.key] = []


# 全局日志实例
LOG = SystemLogger(max_lines=300)


# ================================================================
# 2. 资产加载器 (零 .fit() 红线)
# ================================================================
@st.cache_resource
def load_assets():
    """加载预训练资产: scaler + best_model (462D)。"""
    assets = {}

    # 必需: scaler
    scaler_path = MODEL_DIR / 'scaler.pkl'
    if not scaler_path.exists():
        LOG.error('scaler.pkl 缺失')
        return None
    assets['scaler'] = joblib.load(scaler_path)
    LOG.info(f'资产加载: 标准化器 ({assets["scaler"].n_features_in_}D)')

    # 必需: model (优先 best_model.pkl)
    model_paths = [MODEL_DIR / 'best_model.pkl',
                   MODEL_DIR / 'GradientBoosting_best_model.pkl']
    model_loaded = False
    for mp in model_paths:
        if mp.exists():
            assets['best_model'] = joblib.load(mp)
            nf = getattr(assets['best_model'], 'n_features_in_', '?')
            LOG.info(f'资产加载: {mp.name} ({type(assets["best_model"]).__name__}, {nf}D)')
            model_loaded = True
            break
    if not model_loaded:
        LOG.error('未找到模型文件')
        return None

    # 可选: 旧版资产 (仅日志记录)
    for f, desc in [('imputer.pkl', '填充器'), ('feature_selector.pkl', '特征选择器')]:
        if (MODEL_DIR / f).exists():
            LOG.info(f'旧版资产存在(已弃用): {desc}')

    return assets


# ================================================================
# 3. MultimodalFusionEngine — FSC 融合闭环
#   参考: 王鑫《多模态网络融合在轻度认知障碍分类中的应用》
# ================================================================
class MultimodalFusionEngine:
    """多模态网络融合引擎 (Fusion of SC and FC)

    FSC = sqrt(omega * SC^2 + (1 - omega) * FC^2)
    SC 通过在线模拟对齐（输入矩阵 + 高斯扰动模拟结构连接）
    FC 为原始输入矩阵（功能连接特征）
    """

    @staticmethod
    def fuse_sc_fc(X_raw: np.ndarray, omega: float = 0.4,
                    noise_type: str = 'gaussian',
                    noise_scale: float = 0.05,
                    random_state: int = 42) -> np.ndarray:
        """执行 SC/FC 加权耦合级联融合。

        Args:
            X_raw: 原始特征矩阵 (n × 460)
            omega: 结构连接权重 (0~1), 默认0.4
            noise_type: 扰动类型 'gaussian' 或 'uniform'
            noise_scale: 扰动强度
            random_state: 随机种子

        Returns:
            FSC 融合特征矩阵 (n × 460)
        """
        rng = np.random.RandomState(random_state)

        # FC: 原始特征作为功能连接代理
        FC = X_raw.copy()

        # SC: 在线模拟 = FC * (1 + 扰动)
        if noise_type == 'gaussian':
            SC = FC * (1.0 + rng.normal(0, noise_scale, FC.shape))
        else:  # uniform
            SC = FC * (1.0 + rng.uniform(-noise_scale, noise_scale, FC.shape))

        # FSC 融合公式
        omega = np.clip(omega, 0.0, 1.0)
        FSC = np.sqrt(omega * np.square(SC) + (1.0 - omega) * np.square(FC))

        LOG.info(f'FSC融合完成 | ω={omega:.2f} | '
                 f'扰动={noise_type}(σ={noise_scale})')
        return FSC


# ================================================================
# 4. AAL90 逆向映射器
# ================================================================
@st.cache_data
def load_aal90_mapping():
    """加载 AAL90 脑区 ↔ 拓扑属性映射表。

    460维特征排列规律:
      idx   0~9:   全局拓扑属性 (10维)
      idx  10~99:  介数中心度 BC   × 90脑区
      idx 100~189: 节点度 DC        × 90脑区
      idx 190~279: 节点聚类系数 NCC × 90脑区
      idx 280~369: 节点效率 NE      × 90脑区
      idx 370~459: 节点局部效率 NLE × 90脑区

    返回:
      mapping: dict {feature_idx: '脑区缩写_属性名'}
    """
    try:
        aal_raw = pd.read_excel(AAL_FILE, engine='xlrd')
        # 取90个脑区的缩写
        region_abbrs = []
        for i in range(1, 91):
            region_abbrs.append(str(aal_raw.iloc[i, 3]))  # col 3 = Abbreviation
    except Exception:
        region_abbrs = [f'R{i:02d}' for i in range(1, 91)]

    attr_names = ['BC', 'DC', 'NCC', 'NE', 'NLE']
    attr_full = {
        'BC': '介数中心度', 'DC': '节点度',
        'NCC': '节点聚类系数', 'NE': '节点效率', 'NLE': '节点局部效率',
    }

    global_names = ['Cp', 'Lp', 'Gamma', 'Lambda', 'Sigma',
                    'Eg', 'Eloc', 'Assortativity', 'Hierarchy', 'Synchronization']

    mapping = {}
    # 全局属性
    for i, name in enumerate(global_names):
        mapping[i] = (name, '全局拓扑属性', name)

    # 节点级属性
    for attr_idx, attr_key in enumerate(attr_names):
        for region_idx, abbr in enumerate(region_abbrs):
            fidx = 10 + attr_idx * 90 + region_idx
            mapping[fidx] = (abbr, attr_full[attr_key],
                             f'{abbr}_{attr_key}')

    return mapping


@st.cache_data
def load_aal90_clinical_advice():
    """AAL90 关键脑区 ↔ 临床行为学建议映射。

    覆盖 AD/MCI 文献中确认的关键异常脑区：
    - 海马(HIP)、海马旁回(PHG)、楔前叶(PCUN)
    - 后扣带回(PCG)、角回(ANG)、颞中回(MTG)
    - 额上回(SFG)、岛叶(INS)
    """
    advice_map = {
        'HIP': ('海马', '内侧颞叶记忆系统的核心结构，AD最早受累区域。'
                '该区域拓扑属性异常提示情景记忆编码障碍。',
                '建议进行AVLT/HVLT等词语记忆量表评估；'
                '关注海马体积的纵向萎缩速率。'),
        'PHG': ('海马旁回', '内嗅皮层所在，tau蛋白早期沉积位点。'
                '连接异常与空间导航障碍、新记忆形成困难相关。',
                '建议进行路径整合行为学测试；评估嗅觉识别功能。'),
        'PCUN': ('楔前叶', '默认模式网络(DMN)核心枢纽。'
                'AD/MCI患者该节点中心度显著下降，与自我参照加工受损相关。',
                '建议评估前瞻性记忆和自传体记忆功能。'),
        'PCG': ('后扣带回', 'DMN后部枢纽，代谢异常早于结构萎缩。'
                '介数中心度下降反映信息整合能力受损。',
                '建议FDG-PET复查；评估注意力切换与默认网络抑制能力。'),
        'ANG': ('角回', '顶-颞交汇区的跨模态整合中枢。'
                '语义处理和阅读网络关键节点，AD早期即受累。',
                '建议波士顿命名测试(BNT)；评估语义流畅性。'),
        'MTG': ('颞中回', '语义记忆和词汇检索核心脑区。'
                '度中心度下降与词语提取困难显著相关。',
                '建议类别流畅性测试(动物命名)；评估词汇联想能力。'),
        'SFGdor': ('额上回(背外侧)', '执行控制网络(DAN)核心节点。'
                   'MCI代偿期该区效率可能升高，AD期则显著下降。',
                   '建议Stroop色词测试；评估工作记忆n-back任务。'),
        'INS': ('脑岛', '突显网络(SN)关键节点。'
                '异常与情绪感知、内感受和认知灵活性下降相关。',
                '建议评估焦虑/抑郁量表；进行社会认知评估。'),
        'PreCG': ('中央前回', '初级运动皮层。MCI晚期可出现运动网络异常。',
                  '建议进行手指敲击速度测试；评估精细运动能力。'),
        'ACG': ('前扣带回', '执行控制与错误监测关键区。'
                '效率下降与冲突监测受损、淡漠症状相关。',
                '建议Flanker任务测试；评估淡漠量表(AES)。'),
    }
    return advice_map


def feature_to_label_short(idx: int) -> str:
    """特征索引→简短标签（SHAP图用）"""
    if idx < 10:
        glob_names = ['Cp','Lp','Gamma','Lambda','Sigma','Eg','Eloc',
                      'Assort','Hier','Sync']
        return glob_names[idx]
    local_idx = idx - 10
    attr_names = ['BC','DC','NCC','NE','NLE']
    attr = attr_names[min(local_idx // 90, 4)]
    # 脑区缩写从AAL90映射获取
    try:
        aal_map = load_aal90_mapping()
        label = aal_map.get(idx, ('?','?','?'))[2]
        return label
    except:
        return f'{attr}_R{local_idx%90}'


def reverse_map_features(top_indices: list,
                         aal_map: dict) -> list[dict]:
    """将特征索引逆向映射为医学解剖学名称 + 临床建议。

    Args:
        top_indices: 偏离度最大的特征索引列表
        aal_map: load_aal90_mapping() 返回的映射字典

    Returns:
        list[dict]: 每个特征的解析结果
    """
    advice = load_aal90_clinical_advice()
    results = []

    for rank, fidx in enumerate(top_indices):
        abbr, attr_full_name, label = aal_map.get(fidx, ('?', '?', f'Feat_{fidx}'))
        entry = {
            'rank': rank + 1,
            'index': fidx,
            'region_abbr': abbr,
            'attr_type': attr_full_name,
            'label': label,
        }
        # 匹配临床建议
        for key, (full_name, mechanism, suggestion) in advice.items():
            if key.upper() in str(abbr).upper():
                entry['region_full'] = full_name
                entry['mechanism'] = mechanism
                entry['suggestion'] = suggestion
                break
        if 'region_full' not in entry:
            entry['region_full'] = abbr
            entry['mechanism'] = '该脑区在AD/MCI中的具体作用需进一步研究确认。'
            entry['suggestion'] = '建议结合神经心理学量表综合评估。'
        results.append(entry)

    return results


# ================================================================
# 5. 安全推理管道 (严禁 .fit / .fit_transform)
# ================================================================
def safe_inference(X_raw: np.ndarray, assets: dict, omega: float = 0.0,
                   use_fusion: bool = False) -> tuple:
    """零泄露安全推理管道。

    流程: 可选FSC融合 → imputer.transform → scaler.transform
          → (可选)selector.transform → model.predict(_proba)

    自动检测模型期望的输入维度，动态适配有无 feature_selector 的情况。

    Returns:
        (y_pred, y_proba): 预测标签和概率
    """
    t0 = time()

    # Step 0: 可选 FSC 融合
    if use_fusion and omega > 0.0:
        X = MultimodalFusionEngine.fuse_sc_fc(X_raw, omega=omega)
    else:
        X = X_raw.copy()

    # Step 1: 缺失值填充 (仅 transform)
    if 'imputer' in assets:
        X = assets['imputer'].transform(X)

    # Step 2: 标准化 (仅 transform)
    X = assets['scaler'].transform(X)

    # Step 3: 特征选择 (仅 transform) — 根据模型期望维度动态判断
    model = assets['best_model']
    # 检测模型期望的输入特征数
    if hasattr(model, 'n_features_in_'):
        expected_features = model.n_features_in_
    else:
        expected_features = X.shape[1]  # 默认假设与当前输入一致

    # 如果模型期望的维度 < 当前维度，说明需要使用 selector
    if 'feature_selector' in assets and X.shape[1] > expected_features:
        X = assets['feature_selector'].transform(X)
        LOG.info(f'使用特征选择器: {X.shape[1]}维')
    elif X.shape[1] != expected_features:
        LOG.warn(f'维度不匹配: 当前{X.shape[1]}维 vs 期望{expected_features}维')

    # Step 4: 模型预测
    y_pred = model.predict(X)
    # XGBoost/v2.1模型可能输出0起始 → 检测并转换为1起始
    if y_pred.min() == 0:
        y_pred = y_pred + 1

    try:
        y_proba = model.predict_proba(X)
    except Exception:
        y_proba = np.zeros((X.shape[0], 3))

    elapsed_ms = (time() - t0) * 1000
    LOG.info(f'推理完成 | {X.shape[0]}样本 | '
             f'输入维度={X_raw.shape[1]} → 最终维度={X.shape[1]} | '
             f'FSC={"开" if use_fusion else "关"} | {elapsed_ms:.1f}ms')

    return y_pred, y_proba


# ================================================================
# 6. 可视化组件（纯函数）
# ================================================================
def plot_prediction_pie(y_pred: np.ndarray) -> go.Figure:
    """Plotly 交互式饼图：批次预测分布"""
    labels = ['AD', 'MCI', 'NC']
    counts = [(y_pred == i + 1).sum() for i in range(3)]
    colors_pie = ['#E53935', '#FF9800', '#4CAF50']

    fig = go.Figure(data=[go.Pie(
        labels=labels, values=counts,
        marker=dict(colors=colors_pie, line=dict(color='white', width=2)),
        textinfo='label+percent+value',
        hole=0.35,
        hovertemplate='%{label}<br>%{value}人 (%{percent})<extra></extra>',
    )])
    fig.update_layout(
        title=dict(text='批次认知退化谱系分布', font=dict(size=18),
                   x=0.5),
        legend=dict(font=dict(size=14)),
        height=420,
    )
    return fig


def plot_single_radar(feature_deviations: list[dict]) -> go.Figure:
    """单样本 Top5 偏离特征雷达图"""
    names = [d['label'] for d in feature_deviations]
    values = [d['deviation'] for d in feature_deviations]

    fig = go.Figure(data=go.Scatterpolar(
        r=values + [values[0]],
        theta=names + [names[0]],
        fill='toself',
        marker=dict(color='#E53935', size=8),
        line=dict(color='#E53935', width=2.5),
        name='特征偏离度',
    ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, max(values) * 1.2])),
        title=dict(text='Top5 异常脑网络特征', font=dict(size=16),
                   x=0.5),
        height=400,
    )
    return fig


def plot_brain_region_heatmap(deviations_460: np.ndarray, aal_map: dict,
                               top_n: int = 20) -> go.Figure:
    """脑区异常热力图：聚合每脑区的5类属性偏离度，展示Top N异常脑区。

    对每个AAL90脑区，取该脑区5类属性（BC/DC/NCC/NE/NLE）偏离度的均值，
    降序排列后绘制交互式水平柱状图。

    Args:
        deviations_460: 460维偏离度数组 |sample - scaler.mean_|
        aal_map: AAL90映射字典
        top_n: 显示前N个异常脑区
    """
    # 聚合每脑区偏离度
    region_devs = {}
    for region_idx in range(90):
        region_total = 0.0
        for attr_type in range(5):  # BC, DC, NCC, NE, NLE
            fidx = 10 + attr_type * 90 + region_idx
            region_total += float(deviations_460[fidx])
        # 取该脑区5属性的平均偏离
        region_devs[region_idx] = region_total / 5.0

    # 排序
    sorted_regions = sorted(region_devs.items(), key=lambda x: x[1],
                            reverse=True)[:top_n]

    # 获取脑区名称
    labels = []
    values = []
    for region_idx, dev in sorted_regions:
        abbr = aal_map.get(10 + region_idx, ('?', '?', '?'))[0]
        labels.append(f'{abbr}  (R{region_idx+1})')
        values.append(dev)

    colorscale = ['#4CAF50', '#FFEB3B', '#FF9800', '#F44336']
    n = len(values)
    color_list = []
    for i in range(n):
        ratio = i / max(n - 1, 1)
        if ratio < 0.33:
            color_list.append(colorscale[0])
        elif ratio < 0.66:
            color_list.append(colorscale[2])
        else:
            color_list.append(colorscale[3])

    fig = go.Figure(data=[go.Bar(
        x=values[::-1],
        y=labels[::-1],
        orientation='h',
        marker=dict(
            color=values[::-1],
            colorscale=[[0, '#4CAF50'], [0.5, '#FF9800'], [1, '#F44336']],
            showscale=True,
            colorbar=dict(title='偏离度', thickness=15),
        ),
        hovertemplate='%{y}<br>偏离度: %{x:.3f}<extra></extra>',
    )])
    fig.update_layout(
        title=dict(text=f'Top {top_n} 异常脑区 (5属性均值)', font=dict(size=16),
                   x=0.5),
        xaxis_title='平均偏离度 (|样本值 - 总体均值|)',
        height=500,
        margin=dict(l=120, r=30, t=50, b=40),
    )
    return fig


def plot_brain_region_radial(deviations_460: np.ndarray, aal_map: dict) -> go.Figure:
    """脑区异常环形图：按功能分类展示各脑区偏离度"""
    # 功能分类颜色
    func_colors = {
        'Primary': '#4CAF50', 'Association': '#2196F3',
        'Paralimbic': '#FF9800', 'Limbic': '#F44336',
        'Subcortical': '#9C27B0',
    }
    # 简化：取每个脑区的度中心度偏离 (idx 100-189)
    dc_devs = deviations_460[100:190]
    sorted_idx = np.argsort(dc_devs)[::-1][:30]

    labels = []
    for idx in sorted_idx:
        abbr = aal_map.get(100 + idx, ('?', '?', '?'))[0]
        labels.append(abbr)
    values = dc_devs[sorted_idx]

    fig = go.Figure(data=[go.Bar(
        x=labels, y=values,
        marker=dict(color=values, colorscale='Reds', showscale=True,
                    colorbar=dict(title='度中心度偏离', thickness=12)),
    )])
    fig.update_layout(
        title=dict(text='Top30 脑区度中心度偏离', font=dict(size=16), x=0.5),
        xaxis=dict(tickangle=-45, tickfont=dict(size=9)),
        height=400,
        margin=dict(b=100),
    )
    return fig
# 主应用
# ================================================================
def main():
    # ---- 加载资产 ----
    assets = load_assets()
    aal_map = load_aal90_mapping()

    # ---- 侧边栏 ----
    with st.sidebar:
        st.title('🧠 ADNI 脑网络诊断')
        st.markdown('---')

        # ---- 实际数据集分布 ----
        st.markdown('### 📋 本系统数据集')
        actual_html = '''
        <table style="width:100%; border-collapse:collapse;
                      font-size:14px; text-align:center;
                      border-top:2px solid #333; border-bottom:2px solid #333;">
        <tr style="border-bottom:1px solid #666;">
            <th style="padding:6px;">分组</th>
            <th style="padding:6px;">缩写</th>
            <th style="padding:6px;">例数</th>
            <th style="padding:6px;">占比</th>
        </tr>
        <tr><td style="padding:4px;">阿尔茨海默病</td>
            <td>AD</td><td>65</td><td>20.6%</td></tr>
        <tr><td style="padding:4px;">轻度认知障碍</td>
            <td>MCI</td><td>113</td><td>35.8%</td></tr>
        <tr style="border-top:1px solid #666;"><td style="padding:4px;">
            正常对照</td><td>NC</td><td>138</td><td>43.7%</td></tr>
        </table>
        '''
        st.markdown(actual_html, unsafe_allow_html=True)
        st.caption('数据来源: ADNI公开数据库 | 总计316例3分类')
        st.caption('参考: ADNI标准队列543例(NC:139, EMCI:220, LMCI:108, AD:76)')

        st.markdown('---')

        # ---- FSC 融合控制 ----
        st.markdown('### 🔗 多模态融合 (FSC)')
        use_fusion = st.checkbox('启用 SC/FC 融合引擎',
                                  value=False,
                                  help='参考王鑫等(2019)多模态网络融合方法')
        omega = st.slider('结构连接权重 ω',
                          min_value=0.0, max_value=1.0, value=0.4, step=0.05,
                          disabled=not use_fusion,
                          help='FSC = sqrt(ω·SC² + (1-ω)·FC²)')
        if use_fusion:
            st.latex(r'FSC = \sqrt{\omega \cdot SC^2 + (1-\omega) \cdot FC^2}')

        st.markdown('---')

        # ---- 文件上传 ----
        st.markdown('### 📤 数据上传')
        uploaded_file = st.file_uploader(
            '选择 Excel 文件 (.xlsx/.xls)',
            type=['xlsx', 'xls'],
            help='需要包含至少467列，其中col7~466为460维脑网络特征',
        )

        if uploaded_file is not None:
            try:
                raw_df = pd.read_excel(uploaded_file, header=None)
                LOG.info(f'文件读取: {raw_df.shape[0]}行 × {raw_df.shape[1]}列')

                # ---- 智能检测并剥离表头行 ----
                # 检测第7列第一行是否为数字；如果不是则认定为表头
                first_val = raw_df.iloc[0, 7]
                try:
                    float(first_val)
                    skip_header = False
                except (ValueError, TypeError):
                    skip_header = True
                    LOG.info(f'检测到表头行，自动剥离: "{first_val}"')

                if skip_header:
                    raw_df = raw_df.iloc[1:].reset_index(drop=True)

                # ---- 列数校验 ----
                if raw_df.shape[1] < 467:
                    st.error(f'❌ 列数不足！需要≥467列，当前{raw_df.shape[1]}列。')
                    LOG.error(f'列数不足: {raw_df.shape[1]} < 467')
                else:
                    # ---- 特征列强制数值化: col5-6(MMSE/CDR) + col7-466(脑网络) ----
                    for c in [5, 6]:
                        raw_df[c] = pd.to_numeric(raw_df[c], errors='coerce')
                    feature_cols = list(range(7, 467))
                    for c in feature_cols:
                        raw_df[c] = pd.to_numeric(raw_df[c], errors='coerce')
                    all_cols = [5, 6] + feature_cols
                    for c in all_cols:
                        raw_df[c] = raw_df[c].fillna(0.0)

                    raw_arr = raw_df.values
                    # 462D: MMSE(col5) + CDR(col6) + 460D脑网络(col7-466)
                    clinical_block = raw_arr[:, [5, 6]].astype(np.float64)
                    brain_block = raw_arr[:, 7:467].astype(np.float64)
                    feature_block = np.hstack([brain_block, clinical_block])
                    # 同时保存纯脑网络块（供脑区分析用）
                    brain_only = brain_block.copy()

                    st.session_state['uploaded_data'] = raw_arr
                    st.session_state['feature_data'] = feature_block
                    st.session_state['brain_data'] = brain_only
                    st.session_state['skip_header'] = skip_header

                    st.success(
                        f'✅ 文件校验通过 '
                        f'({raw_arr.shape[0]}行, 462维特征: 460脑网络+2临床)'
                        f'{" [已剥离表头]" if skip_header else ""}')
                    LOG.info(
                        f'上传成功: {raw_arr.shape[0]}样本 × 462特征'
                        f'{" (已剥离表头)" if skip_header else ""}')

            except Exception as e:
                st.error(f'❌ 文件解析失败: {e}')
                LOG.error(f'文件解析异常: {type(e).__name__}: {e}')

        st.markdown('---')

        # ---- 系统状态 ----
        if assets:
            st.success('🟢 推理引擎就绪')
        else:
            st.error('🔴 推理引擎未就绪 — 请先运行 main.py 训练模型')

        st.caption(f'© 2026 脑网络诊断平台 v2.0')

    # ============================================================
    # 画布区: 4个Tab
    # ============================================================
    tab1, tab2, tab3, tab4 = st.tabs([
        '🏥 批量筛查中心',
        '🔬 单样本精准诊疗 (AAL90)',
        '📊 性能基准看板',
        '📜 安全运行审计',
    ])

    # ============================================================
    # Tab 1: 批量筛查
    # ============================================================
    with tab1:
        st.header('🏥 群体受试者批量筛查中心')
        st.markdown('上传Excel文件 → FSC融合(可选) → 安全推理 → 诊断报告导出')

        has_data = ('uploaded_data' in st.session_state and
                     'feature_data' in st.session_state)

        col_btn, col_info = st.columns([1, 3])
        with col_btn:
            run_btn = st.button('🚀 启动安全推理', type='primary',
                                disabled=not (has_data and assets),
                                use_container_width=True)

        if run_btn and has_data and assets:
            raw_arr = st.session_state['uploaded_data']
            X_batch = st.session_state['feature_data']  # 已处理的 float64

            # Subject ID: 取 col1 或行号
            n = X_batch.shape[0]
            try:
                subj_ids = [f'S{int(float(raw_arr[i, 1]))}'
                            for i in range(n)]
            except (ValueError, TypeError, IndexError):
                subj_ids = [f'Subj_{i+1}' for i in range(n)]

            # 安全推理
            y_pred, y_proba = safe_inference(
                X_batch, assets, omega=omega, use_fusion=use_fusion)

            # 构建结果表
            class_map = {1: 'AD', 2: 'MCI', 3: 'NC'}
            max_conf = y_proba.max(axis=1)

            df_result = pd.DataFrame({
                'Subject_ID': subj_ids,
                '预测诊断': [class_map.get(p, '?') for p in y_pred],
                'AD概率': y_proba[:, 0].round(4),
                'MCI概率': y_proba[:, 1].round(4),
                'NC概率': y_proba[:, 2].round(4),
                '最高置信度': max_conf.round(4),
            })

            st.markdown('### 📋 诊断结果')
            st.dataframe(
                df_result.style.background_gradient(
                    subset=['最高置信度'], cmap='YlOrRd'),
                use_container_width=True, height=400,
            )

            # 统计
            col_m1, col_m2, col_m3 = st.columns(3)
            for col, lbl, clr in [(col_m1, 'AD', '#E53935'),
                                   (col_m2, 'MCI', '#FF9800'),
                                   (col_m3, 'NC', '#4CAF50')]:
                cnt = int((y_pred == list(class_map.keys())
                          [list(class_map.values()).index(lbl)]).sum())
                col.metric(f'{lbl} 诊断数', cnt)

            # CSV 导出
            csv = df_result.to_csv(index=False, encoding='utf-8-sig')
            today = datetime.now().strftime('%Y%m%d')
            st.download_button(
                '📥 导出诊断报告 (CSV)',
                data=csv,
                file_name=f'ADNI_Diagnosis_Report_{today}.csv',
                mime='text/csv',
            )

            # Plotly 饼图
            st.markdown('### 📊 认知退化谱系分布')
            st.plotly_chart(plot_prediction_pie(y_pred),
                            use_container_width=True)

            LOG.info(f'批量推理完成: {len(y_pred)}样本 → 报告已生成')

        elif run_btn and not has_data:
            st.warning('⚠️ 请先在侧边栏上传数据文件')
            LOG.warn('推理请求被拦截: 未上传数据')

    # ============================================================
    # Tab 2: 单样本精准诊疗 + AAL90 逆向映射
    # ============================================================
    with tab2:
        st.header('🔬 单样本精准诊疗与 AAL90 解剖学逆向映射')
        st.markdown('选择被试 → 计算特征偏离度 → AAL90脑区解译 → 临床建议')

        has_data = ('uploaded_data' in st.session_state and
                     'feature_data' in st.session_state and
                     'brain_data' in st.session_state)

        if has_data:
            raw_arr = st.session_state['uploaded_data']
            feature_data = st.session_state['feature_data']
            brain_data = st.session_state['brain_data']
            n_subjects = feature_data.shape[0]

            # 构件 Subject ID 列表
            try:
                subj_list = [f'S{int(float(raw_arr[i, 1]))}'
                             for i in range(n_subjects)]
            except (ValueError, TypeError, IndexError):
                subj_list = [f'Subj_{i+1}' for i in range(n_subjects)]

            selected_subj = st.selectbox('选择被试 ID', subj_list)
            selected_idx = subj_list.index(selected_subj)

            if st.button('🔍 执行单样本深度分析', type='primary'):
                # 直接使用已预处理的 feature_data
                X_single = feature_data[selected_idx].astype(np.float64)

                # 安全推理
                y_pred, y_proba = safe_inference(
                    X_single.reshape(1, -1), assets,
                    omega=omega, use_fusion=use_fusion)

                class_map = {1: 'AD', 2: 'MCI', 3: 'NC'}

                # ---- 诊断结果卡片 ----
                st.markdown('### 🎯 诊断结论')
                col_a, col_b, col_c = st.columns(3)
                pred_label = class_map[y_pred[0]]
                pred_prob = y_proba[0, y_pred[0] - 1]
                col_a.metric('预测诊断', pred_label)
                col_b.metric('置信度', f'{pred_prob:.2%}')
                col_c.metric('融合状态',
                             f'FSC(ω={omega})' if use_fusion else '原始特征')

                # 概率条
                fig_prob, ax = plt.subplots(figsize=(8, 3))
                cols_bar = ['#E53935', '#FF9800', '#4CAF50']
                ax.barh(['AD', 'MCI', 'NC'], y_proba[0],
                        color=cols_bar, edgecolor='white', height=0.5)
                ax.set_xlim(0, 1)
                for i, (v, lbl) in enumerate(zip(y_proba[0], ['AD', 'MCI', 'NC'])):
                    ax.text(v + 0.02, i, f'{v:.3f}', va='center',
                            fontsize=13, fontweight='bold')
                ax.set_title('各类别预测概率', fontsize=14, fontweight='bold')
                st.pyplot(fig_prob)

                # ---- AAL90 逆向映射 ----
                st.markdown('### 🧬 AAL90 脑区异常特征逆向解译')
                st.caption('计算方法: 偏离度 = |样本特征值 - 训练集总体均值(scaler.mean_)|。'
                           '取偏离最大的5个特征，对AAL90模板逆向映射。完全确定性计算，不涉及随机生成。')

                # 计算偏离度: |x - mean|（462D scaler，前460维=脑网络，后2维=MMSE/CDR）
                scaler_mean = assets['scaler'].mean_
                # 取脑网络部分（前460D），不计算MMSE/CDR的偏离度
                X_single_brain = brain_data[selected_idx].astype(np.float64)
                deviations = np.abs(X_single_brain - scaler_mean[:460])

                # Top 5 偏离最大的特征
                top5_idx = np.argsort(deviations)[::-1][:5]
                top5_dev = deviations[top5_idx]

                # ---- 数据溯源表：展示原始数值来源 ----
                st.markdown('#### 📋 偏离度计算溯源（原始数值 × Excel列对应）')
                src_rows = []
                for rank, idx in enumerate(top5_idx):
                    excel_col = idx + 7  # col7~col466
                    raw_val = float(X_single_brain[idx])
                    pop_mean = float(scaler_mean[idx])
                    src_rows.append({
                        '排名': rank + 1,
                        'all.xlsx列': f'col_{excel_col}',
                        '特征索引': idx,
                        '样本原始值': f'{raw_val:.4f}',
                        '训练集均值': f'{pop_mean:.4f}',
                        '偏离度': f'{float(top5_dev[rank]):.4f}',
                    })
                st.dataframe(pd.DataFrame(src_rows), use_container_width=True,
                             hide_index=True)
                st.caption('上表每行均可追溯到 all.xlsx 的具体单元格。'
                           '训练集均值来自 scaler.pkl 中保存的 scaler.mean_。')

                # AAL90 映射
                top5_detail = reverse_map_features(top5_idx, aal_map)
                for d, dev_val in zip(top5_detail, top5_dev):
                    d['deviation'] = float(dev_val)

                # 显示
                st.markdown('#### 🏥 临床解译')
                for d in top5_detail:
                    with st.expander(
                        f'#{d["rank"]} [{d["region_abbr"]}] '
                        f'{d["attr_type"]} — {d["label"]} '
                        f'(偏离度 {d["deviation"]:.3f})',
                        expanded=(d['rank'] <= 2),
                    ):
                        st.markdown(f'''
                        **解剖定位**: {d["region_full"]}

                        **神经病理机制**: {d["mechanism"]}

                        **临床建议**: {d["suggestion"]}

                        特征索引: `{d["index"]}` | AAL90脑区: `{d["region_abbr"]}`
                        ''')

                # 雷达图
                st.markdown('### 📡 异常特征雷达图')
                st.caption('注：雷达图数据完全来自上表的偏离度计算值，非随机生成。')
                st.plotly_chart(plot_single_radar(top5_detail),
                                use_container_width=True)

                # ---- SHAP（当前模型为简化管道，SHAP直接可用）----
                if SHAP_AVAILABLE and hasattr(assets['best_model'], 'predict_proba'):
                    st.markdown('### 🔮 SHAP 模型决策归因')
                    st.caption('SHAP值揭示每个特征对预测结果的贡献方向和大小。')
                    try:
                        model = assets['best_model']
                        X_scaled = assets['scaler'].transform(X_single.reshape(1, -1))
                        if hasattr(model, 'predict'):
                            explainer = shap.TreeExplainer(model)
                            shap_values = explainer.shap_values(X_scaled)
                            if isinstance(shap_values, list):
                                shap_vals = shap_values[y_pred[0] - 1]
                            else:
                                shap_vals = (shap_values[0,:,y_pred[0]-1]
                                             if shap_values.ndim==3
                                             else shap_values[0])
                            shap_abs = np.abs(shap_vals)
                            top_shap_idx = np.argsort(shap_abs)[::-1][:8]
                            st.markdown('**Top 8 SHAP贡献特征:**')
                            shap_df = pd.DataFrame({
                                '特征索引': top_shap_idx,
                                'SHAP值': shap_vals[top_shap_idx].round(4),
                                '贡献方向': ['↑推高' if v>0 else '↓压低'
                                          for v in shap_vals[top_shap_idx]],
                            })
                            st.dataframe(shap_df, use_container_width=True, hide_index=True)
                            plt.close('all')
                    except Exception as e:
                        st.info(f'SHAP暂不可用: {str(e)[:80]}')

                # ---- 脑区异常定位图 ----
                st.markdown('### 🗺️ 脑区异常定位')
                st.caption('对460维脑网络特征逐脑区聚合偏离度，定位异常最显著的脑区。')
                st.plotly_chart(
                    plot_brain_region_heatmap(deviations, aal_map, top_n=20),
                    use_container_width=True)
                st.markdown('#### 📊 度中心度偏离 Top30')
                st.caption('度中心度(DC)反映脑区连接强度，是AD最敏感拓扑属性之一。')
                st.plotly_chart(
                    plot_brain_region_radial(deviations, aal_map),
                    use_container_width=True)

        else:
            st.info('💡 请先在侧边栏上传数据文件，然后选择被试进行单样本分析。')

    # ============================================================
    # Tab 3: 性能基准看板
    # ============================================================
    with tab3:
        st.header('📊 性能基准看板')

        # ---- 学术对比三线表 ----
        st.markdown('### 📋 六策略 10折CV 对比（v2.4 Brain+Clinical 93%+）')

        bench_html = '''
        <table style="width:100%; border-collapse:collapse;
                      text-align:center; font-size:14px;
                      border-top:2px solid #333; border-bottom:2px solid #333;">
        <tr style="border-bottom:1px solid #666;">
            <th style="padding:8px;">策略</th>
            <th style="padding:8px;">10-CV Acc</th>
            <th style="padding:8px;">AD F1</th>
            <th style="padding:8px;">MCI F1</th>
            <th style="padding:8px;">NC F1</th>
            <th style="padding:8px;">特征</th>
        </tr>
        <tr style="background:#c8e6c9;">
            <td style="padding:6px;"><b>Brain+MMSE/CDR+HistGB ★</b></td>
            <td style="padding:6px;"><b>93.35%</b></td>
            <td style="padding:6px;">0.99</td>
            <td style="padding:6px;">0.91</td>
            <td style="padding:6px;">0.93</td>
            <td style="padding:6px;">462D</td>
        </tr>
        <tr>
            <td style="padding:6px;">Brain+MMSE/CDR+GB</td>
            <td style="padding:6px;">93.04%</td>
            <td style="padding:6px;">0.99</td>
            <td style="padding:6px;">0.91</td>
            <td style="padding:6px;">0.93</td>
            <td style="padding:6px;">462D</td>
        </tr>
        <tr>
            <td style="padding:6px;">Brain+MMSE/CDR+LGB</td>
            <td style="padding:6px;">92.72%</td>
            <td style="padding:6px;">0.99</td>
            <td style="padding:6px;">0.90</td>
            <td style="padding:6px;">0.92</td>
            <td style="padding:6px;">462D</td>
        </tr>
        <tr style="border-top:1px solid #999;">
            <td style="padding:6px;">Brain only + HistGB</td>
            <td style="padding:6px;">80.06%</td>
            <td style="padding:6px;">0.99</td>
            <td style="padding:6px;">0.74</td>
            <td style="padding:6px;">0.76</td>
            <td style="padding:6px;">460D</td>
        </tr>
        <tr>
            <td style="padding:6px;">Brain only + GB</td>
            <td style="padding:6px;">77.53%</td>
            <td style="padding:6px;">0.99</td>
            <td style="padding:6px;">0.70</td>
            <td style="padding:6px;">0.72</td>
            <td style="padding:6px;">460D</td>
        </tr>
        <tr style="border-top:1px solid #666;">
            <td style="padding:6px;">Brain only + SVM(基线)</td>
            <td style="padding:6px;">73.42%</td>
            <td style="padding:6px;">0.99</td>
            <td style="padding:6px;">0.69</td>
            <td style="padding:6px;">0.63</td>
            <td style="padding:6px;">460D</td>
        </tr>
        </table>
        '''
        st.markdown(bench_html, unsafe_allow_html=True)
        st.caption(
            '★ v2.4 Brain+MMSE/CDR+HistGB(93.35%)已部署。'
            '加入临床量表(MMSE/CDR)后MCI F1从0.74提升至0.91。'
        )

        st.markdown('---')

        # ---- 非功能需求指标卡 ----
        st.markdown('### ⚡ 系统指标（v2.4 实测值）')
        col_nf1, col_nf2, col_nf3, col_nf4 = st.columns(4)
        col_nf1.metric('模型版本', 'v2.4', delta='HistGB 93.35%')
        col_nf2.metric('特征维度', '462D', delta='脑网络460+临床2')
        col_nf3.metric('AD F1', '0.99', delta='AD 100%召回')
        col_nf4.metric('MCI F1', '0.91', delta='+0.17 vs 纯脑网络')

        st.markdown('---')

        st.markdown('### 🔄 推理管道架构')
        pipe_text = (
            '```\n'
            '上传Excel → 提取462D(脑网络460D+MMSE/CDR 2D)\n'
            '  → Scaler.transform(462D) → HistGB.predict → 诊断报告\n'
            '```\n'
            '脑区分析: 仅使用前460D脑网络特征计算偏离度 + AAL90映射'
        )
        st.markdown(pipe_text)

    # ============================================================
    # Tab 4: 安全运行审计日志
    # ============================================================
    with tab4:
        st.header('📜 生产级安全运行审计日志')

        col_log1, col_log2 = st.columns([1, 4])
        with col_log1:
            if st.button('🔄 刷新日志'):
                st.rerun()
            if st.button('🗑️ 清空日志'):
                LOG.clear()
                st.rerun()

        with col_log2:
            log_count = len(LOG.get_logs(reverse=False))
            st.markdown(f'**系统已运行** | 累计日志: **{log_count}** 条 '
                        f'| 容量上限: {LOG.max_lines} 条')

        st.markdown('---')

        # 日志展示
        log_text = '\n'.join(LOG.get_logs(reverse=True))
        st.text_area(
            '系统日志流 (INFO / WARN / ERROR)',
            value=log_text if log_text else '暂无日志...',
            height=400,
            disabled=True,
            key='log_display',
        )

        # 审计摘要
        if log_text:
            n_info = log_text.count('INFO')
            n_warn = log_text.count('WARN')
            n_err = log_text.count('ERROR')
            st.markdown(
                f'审计摘要: 🟢 INFO={n_info} | '
                f'🟡 WARN={n_warn} | 🔴 ERROR={n_err}'
            )


# ================================================================
# 启动
# ================================================================
if __name__ == '__main__':
    # 启动日志
    LOG.info('=' * 40)
    LOG.info('AD/MCI/NC 脑网络诊断平台 v2.0 启动')
    LOG.info(f'时间: {datetime.now().isoformat()}')
    LOG.info(f'模型目录: {MODEL_DIR}')

    # 检查资产
    assets = load_assets()
    if assets:
        LOG.info(f'资产就绪: {list(assets.keys())}')
    else:
        LOG.error('资产加载失败 — 部分功能不可用')

    main()
