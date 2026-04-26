"""重排器 - 包装Rerank模型，精排Top-K"""
import time
from typing import List, Dict, Tuple


class Reranker:
    """重排器：对召回结果进行精排序"""

    def __init__(self, rerank_model):
        """
        初始化重排器

        Args:
            rerank_model: RerankModel实例
        """
        self.rerank_model = rerank_model

    def rerank(
        self,
        query: str,
        candidates: List[Dict],
        top_k: int = 5
    ) -> Tuple[List[Dict], float]:
        """
        对候选文档进行精排

        Args:
            query: 查询文本
            candidates: 候选文档列表（每个包含'text'键）
            top_k: 返回前k个结果

        Returns:
            (精排结果列表, 耗时)
        """
        start_time = time.time()

        if not candidates:
            return [], 0.0

        # 提取纯文本列表
        texts = [c['text'] for c in candidates]

        # 调用重排模型（在GPU上）
        reranked, model_time = self.rerank_model.rerank(query, texts, top_k=top_k)

        # 将精排结果与原始候选的元数据合并
        results = []
        for r in reranked:
            original = candidates[r['index']]
            results.append({
                'text': r['text'],
                'source': original.get('source', 'unknown'),
                'score': r['score'],
                'original_index': original.get('index', r['index']),
                'recall_method': original.get('method', 'unknown')
            })

        elapsed = time.time() - start_time
        print(f"[Reranker] 精排完成，Top-{top_k}，耗时 {elapsed:.3f}秒")

        return results, elapsed
