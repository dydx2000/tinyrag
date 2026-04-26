"""索引构建器 - FAISS + BM25（jieba中文分词）
支持CUDA (NVIDIA) 和 MPS (Apple Silicon)
"""
import os
import platform
import pickle
import time
import jieba
import numpy as np
from typing import List, Dict, Tuple
from rank_bm25 import BM25Okapi

import faiss
import torch


class IndexBuilder:
    """构建和管理FAISS向量索引与BM25倒排索引
    自动检测GPU: MPS (macOS) > CUDA (NVIDIA) > CPU
    """

    def __init__(self, embedding_model, dim: int = 512):
        """
        初始化索引构建器

        Args:
            embedding_model: Embedding模型实例
            dim: 向量维度（m3e-small为512维）
        """
        self.embedding_model = embedding_model
        self.dim = dim

        # FAISS索引
        self.faiss_index = None
        self.faiss_gpu_index = None

        # BM25索引
        self.bm25 = None
        self.corpus_texts = []  # 原始文本列表
        self.corpus_sources = []  # 来源文件列表

        # 统计信息
        self.stats = {}

    def _tokenize_chinese(self, text: str) -> List[str]:
        """使用jieba对中文文本进行分词"""
        return list(jieba.cut(text))

    def build_index(self, chunks: List[Dict]) -> Dict[str, float]:
        """
        构建所有索引

        Args:
            chunks: 文本块列表，每个块包含'id', 'text', 'source'

        Returns:
            各阶段耗时字典
        """
        timings = {}
        self.corpus_texts = [chunk['text'] for chunk in chunks]
        self.corpus_sources = [chunk['source'] for chunk in chunks]

        print(f"[IndexBuilder] 开始构建索引，共 {len(chunks)} 个文本块")

        # 1. 构建BM25索引（CPU，快速）
        t0 = time.time()
        tokenized_corpus = [self._tokenize_chinese(text) for text in self.corpus_texts]
        self.bm25 = BM25Okapi(tokenized_corpus)
        timings['bm25_build'] = time.time() - t0
        print(f"[IndexBuilder] BM25索引构建完成，耗时 {timings['bm25_build']:.3f}秒")

        # 2. 生成Embedding向量（GPU）
        t0 = time.time()
        embeddings, embed_time = self.embedding_model.encode(self.corpus_texts, batch_size=16)
        timings['embedding'] = embed_time
        print(f"[IndexBuilder] Embedding生成完成，耗时 {embed_time:.3f}秒")

        # 3. 构建FAISS-GPU索引
        t0 = time.time()
        self._build_faiss_gpu_index(embeddings)
        timings['faiss_build'] = time.time() - t0
        print(f"[IndexBuilder] FAISS-GPU索引构建完成，耗时 {timings['faiss_build']:.3f}秒")

        self.stats = {
            'total_chunks': len(chunks),
            'unique_sources': len(set(self.corpus_sources)),
            'avg_chunk_length': sum(len(t) for t in self.corpus_texts) / len(self.corpus_texts)
        }

        total_time = sum(timings.values())
        timings['total'] = total_time
        print(f"[IndexBuilder] 索引构建总计耗时 {total_time:.3f}秒")

        return timings

    def _build_faiss_gpu_index(self, embeddings: np.ndarray):
        """构建FAISS索引（自动选择GPU/CPU）"""
        # 确保数据是float32
        embeddings = embeddings.astype('float32')
        n_samples = len(embeddings)

        # 小数据量使用精确搜索（避免IVF训练警告和潜在崩溃）
        if n_samples < 1000:
            print(f"[IndexBuilder] 数据量较小({n_samples})，使用精确索引(IndexFlatIP)")
            cpu_index = faiss.IndexFlatIP(self.dim)
            cpu_index.add(embeddings)
        else:
            # 大数据量使用IVF加速
            nlist = min(100, max(4, int(n_samples ** 0.5)))  # sqrt(N) 经验值
            print(f"[IndexBuilder] 数据量{n_samples}，使用IVF索引(nlist={nlist})")
            quantizer = faiss.IndexFlatIP(self.dim)
            cpu_index = faiss.IndexIVFFlat(quantizer, self.dim, nlist, faiss.METRIC_INNER_PRODUCT)
            cpu_index.train(embeddings)
            cpu_index.add(embeddings)

        # 尝试将索引移到GPU（仅NVIDIA CUDA，macOS MPS不支持FAISS-GPU）
        if torch.cuda.is_available() and platform.system() != "Darwin":
            res = faiss.StandardGpuResources()
            # 使用Flat存储更省显存
            self.faiss_gpu_index = faiss.index_cpu_to_gpu(res, 0, cpu_index)
            print(f"[IndexBuilder] FAISS索引已移至CUDA GPU")
        elif torch.backends.mps.is_available():
            # macOS MPS不支持FAISS-GPU，使用CPU索引但保持MPS用于embedding
            self.faiss_gpu_index = cpu_index
            print(f"[IndexBuilder] macOS MPS环境，FAISS使用CPU（embedding使用MPS GPU）")
        else:
            self.faiss_gpu_index = cpu_index
            print(f"[IndexBuilder] 未检测到CUDA GPU，使用CPU版FAISS")

        self.faiss_index = cpu_index  # 保留CPU副本用于保存

    def save_index(self, save_dir: str = "data"):
        """保存索引到磁盘"""
        os.makedirs(save_dir, exist_ok=True)

        # 保存FAISS索引
        faiss_path = os.path.join(save_dir, "faiss_index", "index.faiss")
        os.makedirs(os.path.dirname(faiss_path), exist_ok=True)
        faiss.write_index(self.faiss_index, faiss_path)

        # 保存BM25索引和语料库
        bm25_path = os.path.join(save_dir, "bm25_index", "bm25.pkl")
        os.makedirs(os.path.dirname(bm25_path), exist_ok=True)
        with open(bm25_path, 'wb') as f:
            pickle.dump({
                'bm25': self.bm25,
                'corpus_texts': self.corpus_texts,
                'corpus_sources': self.corpus_sources,
                'stats': self.stats
            }, f)

        print(f"[IndexBuilder] 索引已保存到 {save_dir}")

    def load_index(self, save_dir: str = "data") -> bool:
        """从磁盘加载索引"""
        faiss_path = os.path.join(save_dir, "faiss_index", "index.faiss")
        bm25_path = os.path.join(save_dir, "bm25_index", "bm25.pkl")

        if not os.path.exists(faiss_path) or not os.path.exists(bm25_path):
            print(f"[IndexBuilder] 索引文件不存在")
            return False

        # 加载FAISS索引
        self.faiss_index = faiss.read_index(faiss_path)

        # 尝试移到GPU（仅NVIDIA CUDA，macOS MPS不支持FAISS-GPU）
        if torch.cuda.is_available() and platform.system() != "Darwin":
            res = faiss.StandardGpuResources()
            self.faiss_gpu_index = faiss.index_cpu_to_gpu(res, 0, self.faiss_index)
            print(f"[IndexBuilder] FAISS索引已加载并移至CUDA GPU")
        elif torch.backends.mps.is_available():
            # macOS MPS不支持FAISS-GPU
            self.faiss_gpu_index = self.faiss_index
            print(f"[IndexBuilder] macOS MPS环境，FAISS索引使用CPU")
        else:
            self.faiss_gpu_index = self.faiss_index

        # 加载BM25索引
        with open(bm25_path, 'rb') as f:
            data = pickle.load(f)
            self.bm25 = data['bm25']
            self.corpus_texts = data['corpus_texts']
            self.corpus_sources = data['corpus_sources']
            self.stats = data.get('stats', {})

        print(f"[IndexBuilder] 索引加载完成，共 {len(self.corpus_texts)} 个文本块")
        return True

    def is_index_loaded(self) -> bool:
        """检查索引是否已加载"""
        return self.bm25 is not None and self.faiss_gpu_index is not None
