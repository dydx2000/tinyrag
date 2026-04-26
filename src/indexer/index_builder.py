"""索引构建器 - FAISS-GPU + BM25（jieba中文分词）"""
import os
import pickle
import time
import jieba
import numpy as np
from typing import List, Dict, Tuple
from rank_bm25 import BM25Okapi

import faiss
import torch


class IndexBuilder:
    """构建和管理FAISS-GPU向量索引与BM25倒排索引"""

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
        """构建FAISS-GPU索引"""
        # 确保数据是float32
        embeddings = embeddings.astype('float32')

        # 创建CPU索引（IVF更省显存，适合小数据集）
        nlist = min(100, max(1, len(embeddings) // 10))  # 聚类中心数
        quantizer = faiss.IndexFlatIP(self.dim)  # 内积（余弦相似度，因为已归一化）
        cpu_index = faiss.IndexIVFFlat(quantizer, self.dim, nlist, faiss.METRIC_INNER_PRODUCT)

        # 训练索引
        cpu_index.train(embeddings)
        cpu_index.add(embeddings)

        # 将索引移到GPU
        if torch.cuda.is_available():
            res = faiss.StandardGpuResources()
            # 使用Flat存储更省显存
            self.faiss_gpu_index = faiss.index_cpu_to_gpu(res, 0, cpu_index)
            print(f"[IndexBuilder] FAISS索引已移至GPU")
        else:
            self.faiss_gpu_index = cpu_index
            print(f"[IndexBuilder] CUDA不可用，使用CPU版FAISS")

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

        # 移到GPU
        if torch.cuda.is_available():
            res = faiss.StandardGpuResources()
            self.faiss_gpu_index = faiss.index_cpu_to_gpu(res, 0, self.faiss_index)
            print(f"[IndexBuilder] FAISS索引已加载并移至GPU")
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
