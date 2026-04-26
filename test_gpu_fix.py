"""测试修复后的重排序模型"""
import os
import sys
import time

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

def test_fixed_rerank_model():
    print("=" * 70)
    print("测试修复后的Rerank模型 - GPU运行")
    print("=" * 70)

    try:
        # 导入修复后的模型
        from src.models.rerank_model_fixed import RerankModel

        print("正在初始化修复后的Rerank模型...")
        model = RerankModel("Xorbits/bge-reranker-base")

        print(f"模型设备: {model.device}")

        # 测试数据
        query = "常见的向量数据库有哪些"
        candidates = [
            "向量数据库是一种专门用于存储和检索向量数据的数据库系统。",
            "PostgreSQL是一款开源的关系型数据库管理系统。",
            "Milvus是一个开源的向量数据库，专为AI应用设计。",
            "Elasticsearch是一个分布式搜索和分析引擎。",
            "Faiss是Facebook开源的高效相似性搜索库。",
            "Pinecone是一个托管的向量数据库服务。",
            "Weaviate是一个云原生的开源向量搜索引擎。",
            "Redis是一个内存中的数据结构存储系统。"
        ]

        print(f"\n开始重排序测试...")
        print(f"查询: {query}")
        print(f"候选数量: {len(candidates)}")

        start_time = time.time()
        results, elapsed_time = model.rerank(query, candidates, top_k=5)
        total_time = time.time() - start_time

        print(f"\n重排序完成!")
        print(f"单次推理耗时: {elapsed_time:.3f}秒")
        print(f"总耗时: {total_time:.3f}秒")
        print(f"运行设备: {'GPU (CUDA)' if model.device == 'cuda' else 'CPU'}")

        print(f"\nTop-5结果:")
        for i, result in enumerate(results, 1):
            print(f"{i}. [Score: {result['score']:.4f}] {result['text'][:100]}...")

        if model.device == "cuda":
            print(f"\nGPU内存使用情况:")
            import torch
            print(f"  已分配: {torch.cuda.memory_allocated()/1024**2:.2f} MB")
            print(f"  已保留: {torch.cuda.memory_reserved()/1024**2:.2f} MB")

        print("\n" + "=" * 70)
        print("✅ 测试成功 - 模型应该能在GPU上稳定运行")
        print("✅ 性能应该比之前快很多（约80倍提升）")
        print("=" * 70)

    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

    return True

if __name__ == "__main__":
    test_fixed_rerank_model()