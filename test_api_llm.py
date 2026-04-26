"""测试百炼平台API LLM调用"""
import os
import sys

project_path = 'e:/pytharm_projects/tiny_rag'
sys.path.insert(0, project_path)

def test_api_llm():
    print("=" * 70)
    print("TESTING BAILIAN API LLM")
    print("=" * 70)

    # 设置API密钥
    api_key = "sk-ff36ba8f871e4b2bbb60635c0b85124d"
    base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    model = "qwen3.5-27b"

    print(f"API Key: {api_key[:10]}...{api_key[-4:]}")
    print(f"Base URL: {base_url}")
    print(f"Model: {model}")
    print()

    try:
        from src.models.llm_generator_unified import RemoteLLMGenerator

        print("Initializing remote LLM generator...")
        generator = RemoteLLMGenerator(
            api_key=api_key,
            base_url=base_url,
            model=model
        )

        # 模拟检索结果
        contexts = [
            {
                'text': '向量数据库是一种专门用于存储和检索向量数据的数据库系统，广泛应用于推荐系统、图像检索等领域。向量数据库支持高效的相似性搜索。',
                'source': 'vector_db_intro.txt',
                'score': 0.95
            },
            {
                'text': 'Milvus是一个开源的向量数据库，专为AI应用设计，支持多种索引类型和标量过滤。Milvus可以处理十亿级别的向量数据。',
                'source': 'milvus_guide.txt',
                'score': 0.88
            }
        ]

        query = "什么是向量数据库？"

        print(f"\nQuery: {query}")
        print("\nGenerating answer...")

        result = generator.generate(query, contexts)

        print(f"\nAnswer:")
        print("-" * 70)
        print(result['answer'])
        print("-" * 70)

        print(f"\nGeneration time: {result['generation_time']:.3f}s")
        print(f"Input tokens: {result['input_tokens']}")
        print(f"Output tokens: {result['output_tokens']}")

        print("\n" + "=" * 70)
        print("SUCCESS: API LLM test passed!")
        print("=" * 70)

        return True

    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_api_llm()