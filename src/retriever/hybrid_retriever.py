"""混合检索器 - BM25召回 + FAISS语义检索"""
import time
import jieba
import numpy as np
from typing import List, Dict, Tuple


class HybridRetriever:
    """混合检索器：BM25关键词召回为主，FAISS语义检索为辅"""

    def __init__(self, index_builder):
        """
        初始化检索器

        Args:
            index_builder: IndexBuilder实例（已构建或加载索引）
        """
        self.index_builder = index_builder

    def _tokenize_chinese(self, text: str) -> List[str]:
        """使用jieba对查询进行分词"""
        return list(jieba.cut(text))

    def retrieve_bm25(self, query: str, top_k: int = 10) -> Tuple[List[Dict], float]:
        """
        使用BM25进行关键词召回

        Returns:
            (召回结果列表, 耗时)
        """
        start_time = time.time()

        tokenized_query = self._tokenize_chinese(query)
        scores = self.index_builder.bm25.get_scores(tokenized_query)

        # 获取top_k索引
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            if scores[idx] <= 0:
                continue
            results.append({
                'text': self.index_builder.corpus_texts[idx],
                'source': self.index_builder.corpus_sources[idx],
                'score': float(scores[idx]),
                'index': int(idx),
                'method': 'bm25'
            })

        elapsed = time.time() - start_time
        return results, elapsed

    def retrieve_faiss(self, query: str, top_k: int = 10) -> Tuple[List[Dict], float]:
        """
        使用FAISS进行语义检索

        Returns:
            (检索结果列表, 耗时)
        """
        start_time = time.time()

        # 生成查询向量
        query_embedding, _ = self.index_builder.embedding_model.encode_single(query)
        query_embedding = query_embedding.astype('float32').reshape(1, -1)

        # FAISS检索（在GPU上）
        distances, indices = self.index_builder.faiss_gpu_index.search(query_embedding, top_k)

        results = []
        for i, idx in enumerate(indices[0]):
            if idx < 0 or idx >= len(self.index_builder.corpus_texts):
                continue
            results.append({
                'text': self.index_builder.corpus_texts[idx],
                'source': self.index_builder.corpus_sources[idx],
                'score': float(distances[0][i]),
                'index': int(idx),
                'method': 'faiss'
            })

        elapsed = time.time() - start_time
        return results, elapsed

    def retrieve_hybrid(
        self,
        query: str,
        bm25_top_k: int = 10,
        faiss_top_k: int = 10
    ) -> Tuple[List[Dict], Dict[str, float]]:
        """
        混合检索：BM25 + FAISS，去重合并

        Returns:
            (合并后的候选列表, 各阶段耗时字典)
        """
        timings = {}

        # 1. BM25召回
        bm25_results, bm25_time = self.retrieve_bm25(query, top_k=bm25_top_k)
        timings['bm25'] = bm25_time
        print(f"[Retriever] BM25召回 {len(bm25_results)} 个结果，耗时 {bm25_time:.3f}秒")

        # 2. FAISS语义检索
        faiss_results, faiss_time = self.retrieve_faiss(query, top_k=faiss_top_k)
        timings['faiss'] = faiss_time
        print(f"[Retriever] FAISS检索 {len(faiss_results)} 个结果，耗时 {faiss_time:.3f}秒")

        # 3. 合并去重（优先BM25结果）
        seen_indices = set()
        merged_results = []

        # 先加入BM25结果
        for r in bm25_results:
            if r['index'] not in seen_indices:
                seen_indices.add(r['index'])
                merged_results.append(r)

        # 再加入FAISS结果（去重）
        for r in faiss_results:
            if r['index'] not in seen_indices:
                seen_indices.add(r['index'])
                merged_results.append(r)

        timings['total'] = bm25_time + faiss_time
        print(f"[Retriever] 混合检索完成，共 {len(merged_results)} 个唯一候选")

        return merged_results, timings
