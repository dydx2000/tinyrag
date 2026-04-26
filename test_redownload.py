import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath('.'))))

from src.models.rerank_model import RerankModel

try:
    print("Attempting to load RerankModel (this will trigger re-download)...")
    model = RerankModel('Xorbits/bge-reranker-base')
    print('SUCCESS: Rerank model loaded and ready!')

    # Test a simple rerank operation
    results, time_taken = model.rerank('测试查询', ['这是测试文档1', '这是测试文档2'], top_k=2)
    print(f'SUCCESS: Rerank test completed, got {len(results)} results')
    for i, result in enumerate(results):
        print(f'  Result {i+1}: Score={result["score"]:.4f}, Text="{result["text"]}"')

except Exception as e:
    print(f'ERROR: {e}')
    import traceback
    traceback.print_exc()