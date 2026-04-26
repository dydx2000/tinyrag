# 📚 小型中文知识库 (RAG系统)

基于 **BM25 + FAISS-GPU + BGE-Reranker + LLM** 的本地轻量级RAG系统，专为**4GB显存GPU**优化。

## ✨ 功能特性

- 🔍 **混合检索**: BM25关键词检索 + FAISS向量语义检索
- 🎯 **精排优化**: BGE-Reranker重排序，提升结果相关性
- 🤖 **智能问答**: 支持百炼平台API和本地LLM双模式
- ⚡ **GPU加速**: 所有模型运行在CUDA上，检索速度<1秒
- 📊 **耗时展示**: 详细展示每个阶段的耗时，便于性能分析

## 🖥️ 环境要求

- **系统**: Windows 11
- **GPU**: NVIDIA GTX 1630 / 4GB 显存
- **CUDA**: 12.6
- **内存**: 32GB（系统内存）
- **Python**: 3.10+
- **Conda**: 已安装（faiss-gpu 在 Windows 上必须通过 conda 安装）

## 📦 安装步骤

### 方式一：使用现有虚拟环境（.venv）

由于 `faiss-gpu` 在 Windows 上无法通过 pip 安装，需要**conda + pip 混合安装**：

```bash
# 1. 确保在 .venv 环境中
# 如果不在，先激活：.venv\Scripts\activate

# 2. 安装除 faiss 外的所有依赖
pip install torch transformers sentence-transformers rank-bm25 jieba pymupdf markdown modelscope accelerate gradio numpy tqdm scikit-learn

# 3. 用 conda 安装 faiss-gpu（安装到 base 环境）
conda install -y -c pytorch faiss-gpu

# 4. 将 conda 的 faiss 包链接到 .venv（关键步骤！）
# 找到 conda 的 site-packages 路径，例如 C:\Users\Peter\anaconda3\Lib\site-packages
# 然后将 faiss 相关文件复制或链接到 .venv\Lib\site-packages\
```

### 方式二：推荐 - 使用 Conda 环境（最简单）

```bash
# 1. 创建 conda 环境
conda create -n tinyrag python=3.11 -y

# 2. 激活环境
conda activate tinyrag

# 3. 安装 faiss-gpu（CUDA 12 兼容）
conda install -y -c pytorch -c nvidia faiss-gpu

# 4. 安装其他依赖
pip install torch transformers sentence-transformers rank-bm25 jieba pymupdf markdown modelscope accelerate gradio numpy tqdm scikit-learn
```

### 方式三：CPU 备选（如果 GPU 版安装失败）

如果 faiss-gpu 实在装不上，可以用 CPU 版本（检索速度会变慢）：

```bash
pip install -r requirements.txt
pip install faiss-cpu
```

然后修改 `src/indexer/index_builder.py` 中的 `import faiss` 相关代码即可。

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
│   ├── models/         # Embedding + Rerank 模型
│   ├── indexer/        # FAISS + BM25 索引构建
│   ├── retriever/      # 混合检索
│   └── reranker/       # 精排
├── ui/
│   └── app.py          # Gradio前端界面
├── main.py             # 主入口
└── requirements.txt
```

## 🚀 使用方法

### 1. 准备文档
将 `.txt`、`.md` 或 `.pdf` 文件放入 `data/documents/` 目录。

### 2. 启动系统
```bash
python main.py
```
启动后访问: http://localhost:7860

### 3. 索引文档
在 Web 界面的「📂 文档索引」标签页，点击「开始索引文档」按钮。

**耗时展示示例：**
```
📊 文档解析耗时明细
--------------------------------------------------
  📄 example.pdf: 0.523秒
  📄 notes.md: 0.045秒

📊 解析总计: 0.568秒 (2 个文件)
--------------------------------------------------
  🔤 BM25索引构建: 0.012秒
  🧠 Embedding生成: 1.234秒
  📦 FAISS索引构建: 0.089秒
  📊 索引构建小计: 1.335秒
--------------------------------------------------
⏱️ 总耗时: 1.903秒
📑 共生成 15 个文本块
```

### 4. 智能问答（检索 + LLM生成）
在「🔍 智能问答」标签页输入问题，系统将：
1. 检索相关文档（BM25 + FAISS + Rerank）
2. 使用LLM生成自然语言回答

**LLM模式选择：**
- **百炼API**（默认，推荐）: 使用阿里云百炼平台 `qwen3.5-27b`，响应快、质量高
- **本地模型**（勾选复选框）: 使用本地 `Qwen2.5-0.5B`，离线可用但较慢

**耗时展示示例：**
```
⏱️ 检索耗时明细
----------------------------------------
  🔍 BM25召回:      15.2 ms
  🔍 FAISS语义检索:  8.5 ms
  📊 检索小计:      23.7 ms
  🎯 精排(Rerank): 312.4 ms
  🤖 API LLM:     1250.0 ms
  📝 Tokens:      输入320 / 输出156
----------------------------------------
  ⏱️ 完整流程:   1601.5 ms (检索+LLM)
```

## ⚙️ 技术架构

| 组件 | 技术选型 | 显存占用 |
|------|---------|---------|
| Embedding | m3e-small (512维) | ~400MB |
| Rerank | bge-reranker-base | ~600MB |
| 向量库 | FAISS-GPU (CUDA 12.6) | ~500MB |
| LLM (可选) | Qwen2.5-0.5B | ~1000MB |
| **总计(基础)** | | **~1.5GB** |
| **总计(带LLM)** | | **~2.5GB** |

### LLM配置

系统支持两种LLM模式：

| 模式 | 模型 | 响应时间 | 显存占用 | 网络需求 |
|------|------|---------|---------|---------|
| **百炼API** | qwen3.6-flash | 1-5秒 | 0 MB | 需要 |
| **本地模型** (默认) | Qwen2.5-0.5B | 5-10秒 | ~1000 MB | 不需要 |

**切换方法**: 在「🔍 智能问答」页面勾选/取消勾选 "使用本地LLM模型" 复选框

## ⏱️ 耗时展示

系统在前端详细展示每个主要步骤的耗时：

**索引阶段**:
- 每个文档的解析耗时
- BM25索引构建耗时
- Embedding生成耗时
- FAISS索引构建耗时
- 总耗时

**检索阶段**:
- BM25召回耗时
- FAISS语义检索耗时
- Rerank精排耗时
- 总耗时

## 🔧 模型下载

首次运行时会自动从 **ModelScope**（无需HF Token）下载模型到 `models/` 目录：
- `AI-ModelScope/m3e-small`
- `Xorbits/bge-reranker-base`

下载完成后，后续运行将使用本地缓存。

## ⚠️ 注意事项

1. **所有模型显式指定在CUDA上运行**，代码中已强制 `model.to("cuda")` 和 `inputs.to(device)`
2. 每次批量推理后会调用 `torch.cuda.empty_cache()` 释放显存
3. FAISS索引使用 `StandardGpuResources` 显式部署在GPU上
4. 中文BM25使用 `jieba` 分词，确保中文检索效果
5. **召回流程**: BM25召回Top-10 → 混合去重 → Rerank精排Top-5
