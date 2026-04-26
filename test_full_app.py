import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath('.'))))

from ui.app import KnowledgeBaseApp

try:
    print("Creating KnowledgeBaseApp instance...")
    app = KnowledgeBaseApp()
    print("SUCCESS: KnowledgeBaseApp created successfully!")

    # Test model initialization
    print("Initializing models...")
    app.initialize_models()
    print("SUCCESS: Models initialized successfully!")

    # Test a simple search to ensure reranking works
    print("Testing search functionality...")
    results, timing = app.search("测试查询")
    print(f"Search completed. Results: {results[:50]}...")  # Show first 50 chars

except Exception as e:
    print(f'ERROR: {e}')
    import traceback
    traceback.print_exc()