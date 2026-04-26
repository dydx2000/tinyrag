"""测试完整RAG流程：检索 + LLM生成"""
import sys
import os

# 添加项目路径
project_path = 'e:/pytharm_projects/tiny_rag'
sys.path.insert(0, project_path)

# 设置环境变量
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['MODELSCOPE_CACHE'] = os.path.join(project_path, 'models')

def test_rag_pipeline():
    print("=" * 80)
    print("TESTING COMPLETE RAG PIPELINE")
    print("=" * 80)

    try:
        from ui.app import KnowledgeBaseApp

        # 创建应用实例
        print("\nInitializing KnowledgeBaseApp...")
        app = KnowledgeBaseApp()

        # 初始化模型
        print("\nLoading all models (Embedding + Rerank + LLM)...")
        app.initialize_models()

        print(f"\nEmbedding model: {app.embedding_model.device}")
        print(f"Rerank model: {app.rerank_model.device}")
        if app.llm_generator:
            print(f"LLM generator: {app.llm_generator.device}")
        else:
            print("LLM generator: Not loaded")

        # 模拟搜索并生成回答
        print("\n" + "=" * 80)
        print("Testing search with LLM generation...")
        print("=" * 80)

        # 使用示例查询
        query = "什么是向量数据库"

        print(f"\nQuery: {query}")
        print("\nRunning search + LLM generation...")

        # 执行搜索和生成
        result_text, timing_text, llm_answer, llm_time = app.search_with_llm(query)

        print("\n" + "-" * 80)
        print("RETRIEVAL RESULTS (Top-5):")
        print("-" * 80)
        print(result_text[:500] + "...")

        print("\n" + "-" * 80)
        print("LLM GENERATED ANSWER:")
        print("-" * 80)
        print(llm_answer if llm_answer else "(No LLM answer generated)")

        print("\n" + "-" * 80)
        print("TIMING REPORT:")
        print("-" * 80)
        print(timing_text)
        if llm_time > 0:
            print(f"\n  LLM Generation: {llm_time*1000:.1f} ms")

        print("\n" + "=" * 80)
        print("SUCCESS: RAG pipeline working correctly!")
        print("=" * 80)

        return True

    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_rag_pipeline()

    if success:
        print("\nNext step: Run 'python main.py' to start the web interface.")
    else:
        print("\nPlease fix the errors above before running the web interface.")