"""测试脚本：在CUDA环境中验证Rerank模型"""
import sys
import os

# 添加项目路径
project_path = 'e:/pytharm_projects/tiny_rag'
sys.path.insert(0, project_path)

# 设置环境变量
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['MODELSCOPE_CACHE'] = os.path.join(project_path, 'models')

def test_cuda_rerank():
    print("Testing CUDA-enabled Rerank model...")

    import torch
    print(f'CUDA available: {torch.cuda.is_available()}')
    print(f'CUDA version: {torch.version.cuda if torch.version.cuda else "None"}')
    print(f'PyTorch version: {torch.__version__}')
    print(f'CUDA device count: {torch.cuda.device_count()}')
    if torch.cuda.is_available():
        print(f'CUDA device name: {torch.cuda.get_device_name(0)}')

    print("\nLoading Rerank model...")
    try:
        from src.models.rerank_model_final import RerankModel

        model = RerankModel('Xorbits/bge-reranker-base')
        print(f'Model loaded successfully on: {model.device}')

        # 测试数据
        query = '常见的向量数据库有哪些'
        candidates = [
            '向量数据库是一种专门用于存储和检索向量数据的数据库系统，广泛应用于推荐系统、图像检索等领域。',
            'Milvus是一个开源的向量数据库，专为AI应用设计，支持多种索引类型和标量过滤。',
            'Faiss是Facebook开源的高效相似性搜索库，专门用于稠密向量的相似性搜索。',
            'Pinecone是一个完全托管的向量数据库服务，提供API驱动的向量存储和检索功能。',
            'Weaviate是一个云原生的开源向量搜索引擎，支持多种机器学习模型集成。'
        ]

        print("\nRunning rerank test...")
        results, time_taken = model.rerank(query, candidates, top_k=3)
        print(f'Results: {len(results)} items ranked in {time_taken:.3f}s')
        print(f'Model running on: {model.device}')

        print("\nTop 3 results:")
        for i, r in enumerate(results):
            print(f'{i+1}. Score: {r["score"]:.4f}')
            print(f'   Text: {r["text"][:80]}...')
            print()

        if model.device == 'cuda':
            print("✅ SUCCESS: Model is running on GPU with CUDA acceleration!")
            print("✅ The CUDA device-side assert error should now be fixed.")
        else:
            print("⚠️  Model is not running on CUDA - there may be an issue with device assignment")

        return True

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    test_cuda_rerank()