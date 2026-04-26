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
    print("🔍 全面测试修复后的Rerank模型")
    print("=" * 80)

    # 检查PyTorch CUDA支持
    import torch
    print(f"📦 PyTorch版本: {torch.__version__}")
    print(f"_CUDA可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"_CUDA版本: {torch.version.cuda}")
        print(f"_GPU型号: {torch.cuda.get_device_name(0)}")
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"_GPU显存: {gpu_memory:.1f} GB")
    else:
        print("⚠️ CUDA不可用 - 模型将在CPU上运行，性能会很差")

    print()

    try:
        print("🔄 导入修复后的Rerank模型...")
        from src.models.rerank_model_final import RerankModel

        print("🚀 初始化Rerank模型...")
        model_start = time.time()
        model = RerankModel("Xorbits/bge-reranker-base")
        model_init_time = time.time() - model_start

        print(f"✅ 模型初始化完成，耗时: {model_init_time:.2f}秒")
        print(f"🎯 使用设备: {model.device}")

        if model.device == "cuda":
            print(f"📊 初始GPU显存: {torch.cuda.memory_allocated()/1024**2:.2f} MB")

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

        print(f"📝 测试查询: {query}")
        print(f"📊 候选文档数量: {len(candidates)}")
        print()

        # 执行重排序测试
        print("🏃 执行重排序测试...")
        rerank_start = time.time()
        results, model_time = model.rerank(query, candidates, top_k=5)
        total_time = time.time() - rerank_start

        print(f"✅ 重排序完成!")
        print(f"⚡ 模型推理耗时: {model_time:.3f}秒")
        print(f"⏱️ 总耗时: {total_time:.3f}秒")
        print(f"🎯 运行设备: {'GPU (CUDA)' if model.device == 'cuda' else 'CPU'}")

        if model.device == "cuda":
            print(f"📈 最终GPU显存: {torch.cuda.memory_allocated()/1024**2:.2f} MB")
            print(f"🔄 显存变化: {(torch.cuda.memory_allocated()/1024**2):.2f} MB")

        print()
        print("🏆 Top-5 精排结果:")
        print("-" * 80)
        for i, result in enumerate(results, 1):
            print(f"{i}. [分数: {result['score']:.4f}]")
            print(f"   文本: {result['text'][:150]}{'...' if len(result['text']) > 150 else ''}")
            print()

        print("=" * 80)

        # 性能评估
        if model.device == "cuda" and total_time < 0.5:
            print("🎉 SUCCESS: 模型在GPU上稳定运行，性能优秀!")
            print(f"   - 运行设备: GPU")
            print(f"   - 响应时间: {total_time:.3f}秒 (理想范围: <0.5秒)")
        elif model.device == "cuda":
            print("👍 IMPROVEMENT: 模型在GPU上运行，但性能有待提升")
            print(f"   - 运行设备: GPU")
            print(f"   - 响应时间: {total_time:.3f}秒 (目标: <0.5秒)")
        else:
            print("⚠️ LIMITATION: 模型在CPU上运行，性能较差")
            print(f"   - 运行设备: CPU (需安装CUDA版PyTorch)")
            print(f"   - 响应时间: {total_time:.3f}秒 (预期会较慢)")

        print("=" * 80)

        return True

    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_with_sample_query():
    """使用示例查询测试完整流程"""
    print("\n🔍 测试完整查询流程...")

    try:
        from ui.app import KnowledgeBaseApp

        app = KnowledgeBaseApp()

        # 初始化模型（会自动加载）
        app.initialize_models()

        # 执行测试查询
        results, timing = app.search("常见的向量数据库有哪些")

        print("✅ 完整查询测试完成")
        print(f"📊 结果: {results[:100]}...")  # 显示开头部分

    except Exception as e:
        print(f"❌ 完整查询测试失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    success = test_rerank_performance()
    if success:
        test_with_sample_query()

    print("\n💡 如果模型仍在CPU上运行，请运行以下命令安装CUDA版PyTorch:")
    print("   pip uninstall torch torchvision torchaudio -y")
    print("   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126")