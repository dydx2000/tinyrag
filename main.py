"""小型中文知识库 - 主入口"""
import os
import sys

# 设置模型缓存目录到项目内
os.environ['MODELSCOPE_CACHE'] = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

# 设置ModelScope日志级别(30=WARNING)，减少"Downloading Model..."等输出
os.environ['MODELSCOPE_LOG_LEVEL'] = '30'

# 确保数据目录存在
os.makedirs("data/documents", exist_ok=True)
os.makedirs("data/faiss_index", exist_ok=True)
os.makedirs("data/bm25_index", exist_ok=True)
os.makedirs("models", exist_ok=True)

from ui.app import create_ui


if __name__ == "__main__":
    print("=" * 70)
    print("  小型中文知识库 - 本地RAG系统")
    print("=" * 70)
    print("\n📁 项目结构:")
    print("   data/documents/    - 放入待索引的文档 (.txt .md .pdf)")
    print("   data/              - 索引存储目录")
    print("   models/            - 模型缓存目录")
    print("\n⏳ 正在加载模型（首次启动需要下载，请耐心等待）...")
    print("=" * 70)

    demo = create_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        inbrowser=False
    )
