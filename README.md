# 📚 小型中文知识库 (RAG系统) - macOS版

基于 **BM25 + FAISS + BGE-Reranker + LLM** 的本地轻量级RAG系统，专为 **Apple Silicon (MPS/Metal)** 优化。

## ✨ 功能特性

- 🔍 **混合检索**: BM25关键词检索 + FAISS向量语义检索
- 🎯 **精排优化**: BGE-Reranker重排序，提升结果相关性
- 🤖 **智能问答**: 支持百炼平台API和本地LLM双模式
- ⚡ **GPU加速**: MPS (Metal) 加速，Embedding/Rerank/LLM使用GPU
- 📊 **耗时展示**: 详细展示每个阶段的耗时，便于性能分析

## 🖥️ 环境要求

- **系统**: macOS 12.3+
- **芯片**: Apple Silicon (M1/M2/M3/M4)
- **Python**: 3.10+
- **注意**: FAISS在macOS上使用CPU，但其他模型使用MPS GPU

## 📦 安装步骤

### 1. 创建 Conda 环境

```bash
conda create -n tinyrag python=3.11 -y
conda activate tinyrag
```

### 2. 安装依赖

**推荐方式 (pip)**：简单可靠，MPS 自动支持

```bash
pip install -r requirements-macos.txt
```

**备用方式 (conda)**：如果网络通畅

```bash
# 安装 PyTorch
conda install pytorch torchvision torchaudio

# 安装 FAISS-CPU
conda install -c pytorch faiss-cpu

# 安装其他依赖
pip install transformers sentence-transformers rank-bm25 jieba \
    pymupdf markdown modelscope accelerate gradio numpy tqdm scikit-learn
```

### 3. 验证 MPS 可用性

```bash
python -c "import torch; print('MPS available:', torch.backends.mps.is_available())"
```

应输出 `MPS available: True`

## 📁 项目结构

```
tiny_rag/
├── data/
│   ├── documents/      # 放入待索引的文档 (.txt .md .pdf)
│   ├── bm25_index/     # BM25索引存储
│   └── faiss_index/    # FAISS向量索引存储
├── models/             # 模型缓存目录（首次运行自动下载）
├── src/                # 核心代码
│   ├── parser/         # 文档解析
│   ├── models/         # Embedding + Rerank + LLM 模型
│   ├── indexer/        # FAISS + BM25 索引构建
│   ├── retriever/      # 混合检索
│   └── reranker/       # 精排
├── ui/
│   └── app.py          # Gradio前端界面
├── main.py             # 主入口
└── requirements-macos.txt  # macOS依赖
```

## 🚀 使用方法

### 1. 准备文档
将 `.txt`、`.md` 或 `.pdf` 文件放入 `data/documents/` 目录。

### 2. 启动系统

> ⚠️ **注意**: 如果你的 `python` 命令指向了系统 Python（而非 conda 环境），请使用 `python3`：
> ```bash
> which python   # 如果显示 /usr/bin/python，说明 alias 未生效
> which python3  # 应该显示 /Users/xxx/anaconda3/envs/tinyrag/bin/python3
> ```

```bash
conda activate tinyrag
python main.py        # 如果失败，改用: python3 main.py
```
启动后访问: http://localhost:7860

### 3. 索引文档
在 Web 界面的「📂 文档索引」标签页，点击「开始索引文档」按钮。

### 4. 智能问答
在「🔍 智能问答」标签页输入问题，系统将：
1. 检索相关文档（BM25 + FAISS + Rerank）
2. 使用LLM生成自然语言回答

## ⚙️ 技术架构

| 组件 | 技术选型 | 运行设备 |
|------|---------|---------|
| Embedding | m3e-small (512维) | GPU (MPS) |
| Rerank | bge-reranker-base | GPU (MPS) |
| 向量库 | FAISS | CPU* |
| LLM | Qwen2.5-0.5B | GPU (MPS) |

\* FAISS在macOS上没有GPU支持，使用CPU版本，但性能仍然良好

### 内存占用

| 模式 | 内存占用 |
|------|---------|
| 基础 (Embedding+Rerank) | ~1GB 统一内存 |
| 完整 (带LLM) | ~2GB 统一内存 |

## 🔧 模型下载

首次运行时会自动从 **ModelScope**（无需HF Token）下载模型到 `models/` 目录：
- `AI-ModelScope/m3e-small`
- `Xorbits/bge-reranker-base`

下载完成后，后续运行将使用本地缓存。

## 🌿 Git 分支说明

- `main`: Windows + CUDA 版本
- `rag_macos`: macOS + MPS 版本 (当前分支)

## ⚠️ 注意事项

1. **MPS支持**: Embedding、Rerank、LLM模型都会自动使用MPS GPU
2. **FAISS限制**: FAISS在macOS上只能使用CPU版本，但检索性能仍然优秀
3. **内存共享**: Apple Silicon使用统一内存架构，显存和系统内存共享
4. **模型自动检测**: 所有模型自动检测可用设备（MPS > CUDA > CPU）
5. **中文分词**: BM25使用 `jieba` 分词，确保中文检索效果

## 🐛 常见问题

### MPS 未启用
```python
# 检查MPS是否可用
python -c "import torch; print(torch.backends.mps.is_available())"
```
如果返回 `False`：
- 确认 macOS 版本 >= 12.3
- 确认 PyTorch 版本 >= 2.0: `python -c "import torch; print(torch.__version__)"`
- 重启终端并重新激活 conda 环境

### SSL 错误（Conda）
如果使用 conda 安装遇到 SSL 错误，编辑 `~/.condarc`：

```yaml
channels:
  - https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main
  - https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/r
  - https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/msys2
  - https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/pytorch
show_channel_urls: true
```

或使用 pip 安装（推荐，更简单）：
```bash
pip install torch torchvision torchaudio
```
