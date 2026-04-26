"""全面测试修复后的Rerank模型"""
import os
import sys
import time

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

def test_rerank_performance():
    """测试重排序模型性能和GPU使用情况"""
    print("=" * 80)
    print("COMPREHENSIVE TEST: Fixed Rerank Model")
    print("=" * 80)

    # 检查PyTorch CUDA支持
    import torch
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU device: {torch.cuda.get_device_name(0)}")
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"GPU memory: {gpu_memory:.1f} GB")
    else:
        print("WARNING: CUDA not available - model will run on CPU with poor performance")

    print()

    try:
        print("Importing fixed Rerank model...")
        from src.models.rerank_model_final import RerankModel

        print("Initializing Rerank model...")
        model_start = time.time()
        model = RerankModel("Xorbits/bge-reranker-base")
        model_init_time = time.time() - model_start

        print(f"Model initialization completed, time: {model_init_time:.2f}s")
        print(f"Target device: {model.device}")

        if model.device == "cuda":
            print(f"Initial GPU memory: {torch.cuda.memory_allocated()/1024**2:.2f} MB")

        print()

        # 测试数据
        query = "常见的向量数据库有哪些"
        candidates = [
            "向量数据库是一种专门用于存储和检索向量数据的数据库系统，广泛应用于推荐系统、图像检索等领域。",
            "PostgreSQL是一款强大的开源关系型数据库管理系统，支持复杂查询和事务处理。",
            "Milvus是一个开源的向量数据库，专为AI应用设计，支持多种索引类型和标量过滤。",
            "Elasticsearch是一个分布式搜索和分析引擎，常用于全文搜索、日志分析等场景。",
            "Faiss是Facebook开源的高效相似性搜索库，专门用于稠密向量的相似性搜索。",
            "Pinecone是一个完全托管的向量数据库服务，提供API驱动的向量存储和检索功能。",
            "Weaviate是一个云原生的开源向量搜索引擎，支持多种机器学习模型集成。",
            "Redis是一个高性能的内存中数据结构存储系统，也可用于向量相似性搜索。",
            "Chroma是一个专为LLM应用设计的AI原生嵌入数据库，易于使用和部署。",
            "Qdrant是一个高性能的向量搜索引擎，提供丰富的过滤功能和RESTful API。"
        ]

        print(f"Test query: {query}")
        print(f"Number of candidates: {len(candidates)}")
        print()

        # 执行重排序测试
        print("Running reranking test...")
        rerank_start = time.time()
        results, model_time = model.rerank(query, candidates, top_k=5)
        total_time = time.time() - rerank_start

        print(f"Reranking completed!")
        print(f"Model inference time: {model_time:.3f}s")
        print(f"Total time: {total_time:.3f}s")
        print(f"Running on: {'GPU (CUDA)' if model.device == 'cuda' else 'CPU'}")

        if model.device == "cuda":
            print(f"Final GPU memory: {torch.cuda.memory_allocated()/1024**2:.2f} MB")
            print(f"Memory delta: {(torch.cuda.memory_allocated()/1024**2):.2f} MB")

        print()
        print("Top-5 Ranked Results:")
        print("-" * 80)
        for i, result in enumerate(results, 1):
            print(f"{i}. [Score: {result['score']:.4f}]")
            print(f"   Text: {result['text'][:150]}{'...' if len(result['text']) > 150 else ''}")
            print()

        print("=" * 80)

        # 性能评估
        if model.device == "cuda" and total_time < 0.5:
            print("SUCCESS: Model running stably on GPU with excellent performance!")
            print(f"   - Device: GPU")
            print(f"   - Response time: {total_time:.3f}s (<0.5s ideal)")
        elif model.device == "cuda":
            print("IMPROVEMENT: Model running on GPU but performance could be better")
            print(f"   - Device: GPU")
            print(f"   - Response time: {total_time:.3f}s (target <0.5s)")
        else:
            print("LIMITATION: Model running on CPU with poor performance")
            print(f"   - Device: CPU (need to install CUDA PyTorch)")
            print(f"   - Response time: {total_time:.3f}s (expected to be slow)")

        print("=" * 80)

        return True

    except Exception as e:
        print(f"TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_with_sample_query():
    """使用示例查询测试完整流程"""
    print("\nTesting complete query flow...")

    try:
        from ui.app import KnowledgeBaseApp

        app = KnowledgeBaseApp()

        # 初始化模型（会自动加载）
        app.initialize_models()

        # 执行测试查询
        results, timing = app.search("常见的向量数据库有哪些")

        print("Complete query test completed")
        print(f"Results: {results[:100]}...")  # 显示开头部分

    except Exception as e:
        print(f"Complete query test failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    success = test_rerank_performance()
    if success:
        test_with_sample_query()

    print("\nIf model still runs on CPU, run these commands to install CUDA PyTorch:")
    print("   pip uninstall torch torchvision torchaudio -y")
    print("   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126")