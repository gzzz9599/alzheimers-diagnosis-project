# 🧠 AD/MCI/NC 脑网络智能辅助诊断平台

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-red)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

基于脑网络拓扑属性的阿尔茨海默病(AD)、轻度认知障碍(MCI)和正常对照(NC)三分类智能诊断系统。

## 📋 项目简介

本项目利用图论分析和机器学习技术，通过分析大脑功能连接网络的拓扑属性，实现AD/MCI/NC的自动分类诊断。系统包含完整的训练流水线、模型评估框架和交互式Web诊断平台。

### 核心特性

- ✅ **零数据泄露架构**: 严格的训练/推理隔离设计
- ✅ **多模态融合**: FSC (Fusion of SC and FC) 算法
- ✅ **AAL90脑区映射**: 460维特征 → 90个解剖学脑区
- ✅ **3D可视化**: 交互式脑图展示异常脑区空间分布
- ✅ **临床建议**: 基于关键脑区的个性化检查建议
- ✅ **版本化管理**: 支持多版本模型切换与回滚

## 🚀 快速开始

### 环境要求

- Python 3.8+
- 依赖包见 `requirements.txt`

### 安装步骤

```bash
# 1. 克隆仓库
git clone https://github.com/YOUR_USERNAME/ad-mci-diagnosis.git
cd ad-mci-diagnosis

# 2. 创建虚拟环境
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# 3. 安装依赖
pip install -r requirements.txt
```

### 运行Web应用

```bash
streamlit run app.py
```

访问 http://localhost:8501 即可使用诊断平台。

### 模型训练

```bash
# 基础训练流水线
python model_code/main.py

# 增强训练（GridSearch + Ensemble）
python model_code/train_enhanced.py

# 改进版实验代码
python improved_model.py

# 测试脚本（HistGB + MMSE/CDR）
python test.py
```

## 📊 项目结构

```
test/
├── app.py                      # Streamlit Web应用主程序
├── model_code/                 # 模块化训练流水线
│   ├── data_loader.py         # 数据加载与预处理
│   ├── feature_pipeline.py    # 特征工程（零泄露设计）
│   ├── classifier.py          # 多分类器训练与评估
│   ├── visualizer.py          # 结果可视化
│   ├── train_enhanced.py      # 增强训练（GridSearch + XGBoost）
│   └── main.py                # 主入口脚本
├── saved_models/              # 预训练模型资产
│   ├── best_model.pkl         # 最优模型
│   ├── scaler.pkl             # 标准化器
│   └── feature_selector.pkl   # 特征选择器
├── results/                   # 实验结果输出
├── all.xlsx                   # 数据集（需自行准备）
├── AAL90_region_info.xls      # AAL90脑区信息表
├── test.py                    # 测试脚本
├── improved_model.py          # 改进版实验代码
├── requirements.txt           # 依赖清单
└── README.md                  # 项目说明
```

## 🧪 算法与模型

### 核心算法

| 模块 | 算法/技术 | 说明 |
|------|----------|------|
| **特征工程** | Z-Score标准化 + ANOVA F检验 | 460维 → 100维最具判别力特征 |
| **分类器** | HistGradientBoosting | 直方图加速梯度提升，准确率93%+ |
| **集成学习** | VotingClassifier | RF + GB + SVM + XGBoost软投票 |
| **多模态融合** | FSC算法 | `FSC = √(ω·SC² + (1-ω)·FC²)` |
| **交叉验证** | StratifiedKFold (10折) | 保持类别比例的分层抽样 |
| **超参数优化** | GridSearchCV | 5折CV网格搜索最优参数 |

### 性能对比

| 模型 | CV准确率 | 测试准确率 | Macro F1 |
|------|---------|-----------|----------|
| HistGB + MMSE/CDR | **93%+** | ~90% | 0.92 |
| Voting Ensemble | 87-92% | 84-90% | 0.86-0.91 |
| XGBoost | 86-91% | 83-89% | 0.85-0.90 |
| GradientBoosting | 85-90% | 82-88% | 0.84-0.89 |
| RandomForest | 83-88% | 80-86% | 0.82-0.87 |

## 📈 数据集说明

### 数据结构 (`all.xlsx`)

| 列索引 | 内容 | 维度 |
|--------|------|------|
| 0 | 组别名称 (AD/MCI/NC) | 字符串 |
| 1 | 数值标签 (1/2/3) | int |
| 2-6 | 人口学/临床指标 | 5维 (Sex, Weight, Age, MMSE, CDR) |
| 7-466 | 脑网络拓扑属性 | **460维** |

### 460维特征构成

- **全局拓扑属性** (10维): Cp, Lp, Gamma, Lambda, Sigma, Eg, Eloc, Assortativity, Hierarchy, Synchronization
- **节点级属性** (450维 = 5类 × 90脑区):
  - BC (介数中心度)
  - DC (度中心度)
  - NCC (节点聚类系数)
  - NE (节点效率)
  - NLE (节点局部效率)

## 🎯 使用指南

### Tab 1: 批量诊断分析

1. 上传Excel文件（格式同 `all.xlsx`）
2. 点击"开始诊断"
3. 查看批次预测结果和分布饼图

### Tab 2: 单样本精准诊疗

1. 输入单个患者的460维脑网络特征
2. 可选启用FSC多模态融合
3. 查看：
   - 预测结果与置信度
   - Top5异常脑网络特征雷达图
   - 脑区异常定位热力图
   - **3D交互式脑图**（可旋转/缩放）
   - 临床检查建议

### Tab 3: 模型性能监控

- 各分类器准确率对比
- 混淆矩阵热力图
- ROC曲线
- 特征重要性排名

### Tab 4: 数据探索分析

- 数据集统计摘要
- 类别分布可视化
- 特征相关性分析

## 🔬 技术创新点

1. **零数据泄露架构**: 严格分离训练集fit和测试集transform
2. **多模态FSC融合**: 耦合结构连接(SC)与功能连接(FC)
3. **AAL90逆向映射**: 从460维特征到90个解剖学脑区的精确映射
4. **临床建议知识库**: 针对Top异常脑区提供个性化检查建议
5. **3D脑图可视化**: Plotly实现的MNI坐标交互式可视化
6. **版本化模型管理**: 支持v2.0/v2.1平滑升级与一键回滚

## 📝 引用

如果本项目对您的研究有帮助，请引用：

```bibtex
@software{ad_mci_diagnosis_2024,
  author = {Your Name},
  title = {AD/MCI/NC Brain Network Diagnosis Platform},
  year = {2024},
  url = {https://github.com/YOUR_USERNAME/ad-mci-diagnosis}
}
```

## 📄 许可证

本项目采用 MIT 许可证 - 详见 [LICENSE](LICENSE) 文件

## 👥 贡献

欢迎提交 Issue 和 Pull Request！

## 📧 联系方式

如有问题或建议，请通过以下方式联系：
- GitHub Issues
- Email: your.email@example.com

---

**⚠️ 免责声明**: 本系统仅用于科研和教育目的，不能作为临床诊断的唯一依据。实际医疗决策请咨询专业医生。
