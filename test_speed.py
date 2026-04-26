import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath('.'))))

from ui.app import KnowledgeBaseApp
import time

try:
    print("Creating KnowledgeBaseApp instance...")
    app = KnowledgeBaseApp()

    print("Initializing models...")
    app.initialize_models()

    print("Testing search with improved rerank speed...")
    start_time = time.time()
    results, timing = app.search("向量数据库有哪些类型？")
    end_time = time.time()

    total_time = end_time - start_time
    print(f"Search completed in {total_time:.3f} seconds")
    print(f"Timing breakdown: {timing}")

    # Print first few results
    print(f"Results preview: {results[:200]}...")

except Exception as e:
    print(f'ERROR: {e}')
    import traceback
    traceback.print_exc()