# 🚀 GitHub同步快速指南

## 前置准备 ✅

已完成以下准备工作：
- ✅ `.gitignore` - 排除敏感文件
- ✅ `README.md` - 项目说明
- ✅ `requirements.txt` - 依赖清单
- ✅ `LICENSE` - MIT许可证
- ✅ `model_code/__init__.py` - Python包标识

---

## 方法1: GitHub Desktop（推荐）⭐

### 步骤1: 安装GitHub Desktop
1. 访问 https://desktop.github.com/
2. 下载并安装
3. 使用GitHub账号登录

### 步骤2: 创建仓库
```
GitHub Desktop → File → Add Local Repository
选择路径: d:\2026课设（zb）\资料\test
点击 "create a repository"
```

### 步骤3: 首次提交
```
Summary: "Initial commit: AD/MCI/NC诊断平台v1.0"
Description: "完整的脑网络分类诊断系统"
点击 "Commit to main"
```

### 步骤4: 发布到GitHub
```
点击 "Publish repository"
Repository name: ad-mci-diagnosis
Description: "Brain network-based diagnosis platform"
点击 "Publish repository"
```

**完成！** 🎉 你的代码已上传到GitHub

---

## 方法2: VS Code内置Git

### 步骤1: 打开项目
```
VS Code → File → Open Folder
选择: d:\2026课设（zb）\资料\test
```

### 步骤2: 初始化Git
```
左侧Source Control图标 → Initialize Repository
```

### 步骤3: 提交代码
```
Message: "Initial commit"
Ctrl+Enter 提交
点击 "Yes" 确认
```

### 步骤4: 发布到GitHub
```
点击 "Publish Branch"
选择 "Publish to GitHub public repository"
输入仓库名: ad-mci-diagnosis
按Enter确认
```

**完成！** 🎉

---

## 方法3: Git命令行

### 前提: 安装Git
下载: https://git-scm.com/download/win

### 命令序列
```bash
cd "d:\2026课设（zb）\资料\test"

# 初始化
git init

# 添加文件
git add .

# 提交
git commit -m "Initial commit"

# 关联远程仓库（替换YOUR_USERNAME）
git remote add origin https://github.com/YOUR_USERNAME/ad-mci-diagnosis.git

# 推送
git branch -M main
git push -u origin main
```

---

## ⚠️ 注意事项

### 1. 数据文件
`all.xlsx` 和 `AAL90_region_info.xls` 已被`.gitignore`排除

**如需上传**:
```bash
git add all.xlsx AAL90_region_info.xls
git commit -m "Add dataset"
git push
```

### 2. 模型文件
如果 `saved_models/*.pkl` 过大(>100MB):

**选项A**: 使用Git LFS
```bash
git lfs install
git lfs track "*.pkl"
git add .gitattributes
git commit -m "Track models with LFS"
git push
```

**选项B**: 不提供模型文件，让用户自行训练

### 3. 隐私设置
- **Public**: 所有人可见（开源）
- **Private**: 仅你可见（课程作业推荐）

修改: GitHub仓库 → Settings → Danger Zone → Change visibility

---

## 🔄 后续更新

每次修改后同步:

### GitHub Desktop
```
查看Changes → 填写Summary → Commit → Push origin
```

### VS Code
```
Source Control → Message → Ctrl+Enter → Sync Changes
```

### 命令行
```bash
git add .
git commit -m "描述更改"
git push
```

---

## 📝 推荐的提交信息规范

```
feat: 添加新功能
fix: 修复bug
docs: 更新文档
style: 代码格式调整
refactor: 重构代码
test: 添加测试
chore: 构建过程或辅助工具变动
```

示例:
```bash
git commit -m "feat: 添加3D脑图可视化功能"
git commit -m "fix: 修复FSC融合参数传递错误"
git commit -m "docs: 更新README安装说明"
```

---

## ❓ 常见问题

### Q1: 提示"Permission denied"
**解决**: 检查GitHub账号是否已登录

### Q2: 推送失败"remote rejected"
**解决**: 
```bash
git pull origin main --rebase
git push
```

### Q3: 想删除已追踪的文件
```bash
git rm --cached filename
git commit -m "Remove file from tracking"
```

### Q4: 回退到之前的版本
```bash
git log  # 查看commit历史
git reset --hard <commit-hash>
git push -f  # 强制推送（谨慎使用）
```

---

## 🎯 下一步

1. ✅ 同步代码到GitHub
2. 📝 完善README中的数据集获取方式
3. 🔧 配置GitHub Actions自动测试（可选）
4. 📊 添加项目徽章和演示GIF
5. 👥 邀请协作者（如需要）

祝你好运！🚀
