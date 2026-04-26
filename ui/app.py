"""Gradio前端界面 - 小型中文知识库"""
import os
import sys
import time
import gradio as gr

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from src.parser.document_parser import DocumentParser
from src.models.embedding_model import EmbeddingModel
from src.models.rerank_model_final import RerankModel
from src.models.llm_generator_unified import UnifiedLLMGenerator
from src.indexer.index_builder import IndexBuilder
from src.retriever.hybrid_retriever import HybridRetriever
from src.reranker.reranker import Reranker


class KnowledgeBaseApp:
    """知识库应用主类"""

    def __init__(self):
        self.parser = None
        self.embedding_model = None
        self.rerank_model = None
        self.index_builder = None
        self.retriever = None
        self.reranker = None
        self.llm_generator = None  # LLM生成器
        self.is_initialized = False
        self.index_timings = {}  # 索引耗时记录
        self.last_search_timings = {}  # 上次检索耗时记录
        self.last_llm_result = None  # 上次LLM生成结果

        # 启动时立即加载所有模型
        self.initialize_models()

    def initialize_models(self):
        """初始化所有模型（懒加载）"""
        if self.is_initialized:
            return

        print("=" * 60)
        print("[初始化] 开始加载模型...")
        t0 = time.time()

        # 1. 初始化Embedding模型（GPU）
        print("\n[1/3] 加载Embedding模型...")
        self.embedding_model = EmbeddingModel("AI-ModelScope/m3e-small")

        # 2. 初始化Rerank模型（GPU）
        print("\n[2/3] 加载Rerank模型...")
        self.rerank_model = RerankModel("Xorbits/bge-reranker-base")

        # 3. 初始化索引构建器
        print("\n[3/3] 初始化索引构建器...")
        self.index_builder = IndexBuilder(self.embedding_model, dim=512)

        # 4. 初始化检索器和重排器
        self.retriever = HybridRetriever(self.index_builder)
        self.reranker = Reranker(self.rerank_model)

        # 5. 初始化LLM生成器（默认使用本地模型，因为API较慢）
        print("\n[4/4] 初始化LLM生成器...")
        try:
            # 默认使用本地模型（API测试显示平均20-80秒，太慢）
            self.llm_generator = UnifiedLLMGenerator(
                use_local=True,  # 默认使用本地模型（更快）
                api_key="sk-ff36ba8f871e4b2bbb60635c0b85124d",
                api_model="qwen3.6-flash",  # 使用轻量级flash模型
                local_model="qwen/Qwen2.5-0.5B-Instruct"
            )
            # 启动时立即预加载模型，避免首次检索时加载
            self.llm_generator.preload()
            print("[初始化] LLM生成器初始化成功（本地模型模式，已预加载）")
        except Exception as e:
            print(f"[初始化] LLM生成器初始化失败: {e}")
            self.llm_generator = None

        # 6. 初始化解析器
        self.parser = DocumentParser(chunk_size=500, overlap=50)

        # 尝试加载已有索引
        if self.index_builder.load_index(save_dir="data"):
            print("\n[初始化] 已加载已有索引")
        else:
            print("\n[初始化] 未找到已有索引，请先索引文档")

        init_time = time.time() - t0
        print(f"\n[初始化] 全部完成，总耗时 {init_time:.2f}秒")
        print("=" * 60)

        self.is_initialized = True

    def index_documents(self, progress=gr.Progress()):
        """
        索引data/documents目录下的所有文档
        返回耗时统计信息
        """
        self.initialize_models()

        doc_dir = "data/documents"
        if not os.path.exists(doc_dir):
            return f"❌ 文档目录不存在: {doc_dir}\n请先创建该目录并放入文档。", ""

        print("\n" + "=" * 60)
        print("[索引] 开始索引文档...")
        t_total = time.time()

        # 1. 解析文档
        progress(0.1, desc="正在解析文档...")
        all_chunks, file_times = self.parser.parse_directory(doc_dir)

        if not all_chunks:
            return "❌ 未找到可解析的文档（支持 .txt .md .pdf）", ""

        parse_total = sum(t for t in file_times.values() if t > 0)
        print(f"[索引] 解析完成，共 {len(all_chunks)} 个文本块")

        # 2. 构建索引
        progress(0.4, desc="正在构建索引...")
        index_timings = self.index_builder.build_index(all_chunks)

        # 3. 保存索引
        progress(0.9, desc="正在保存索引...")
        self.index_builder.save_index(save_dir="data")

        total_time = time.time() - t_total
        progress(1.0, desc="索引完成！")

        # 构建详细耗时报告
        self.index_timings = {
            'file_times': file_times,
            'parse_total': parse_total,
            'bm25_build': index_timings['bm25_build'],
            'embedding': index_timings['embedding'],
            'faiss_build': index_timings['faiss_build'],
            'index_total': index_timings['total'],
            'total': total_time,
            'chunk_count': len(all_chunks),
            'file_count': len(file_times)
        }

        # 格式化输出
        report = self._format_index_report()
        summary = self._format_index_summary()

        print(f"[索引] 全部完成，总耗时 {total_time:.2f}秒")
        print("=" * 60)

        return report, summary

    def _format_index_report(self) -> str:
        """格式化索引详细报告"""
        t = self.index_timings
        lines = []
        lines.append("📊 文档解析耗时明细")
        lines.append("-" * 50)

        for fname, elapsed in t['file_times'].items():
            if elapsed < 0:
                lines.append(f"  ❌ {fname}: 解析失败")
            else:
                lines.append(f"  📄 {fname}: {elapsed:.3f}秒")

        lines.append(f"\n📊 解析总计: {t['parse_total']:.3f}秒 ({t['file_count']} 个文件)")
        lines.append("-" * 50)
        lines.append(f"  🔤 BM25索引构建: {t['bm25_build']:.3f}秒")
        lines.append(f"  🧠 Embedding生成: {t['embedding']:.3f}秒")
        lines.append(f"  📦 FAISS索引构建: {t['faiss_build']:.3f}秒")
        lines.append(f"  📊 索引构建小计: {t['index_total']:.3f}秒")
        lines.append("-" * 50)
        lines.append(f"⏱️ 总耗时: {t['total']:.3f}秒")
        lines.append(f"📑 共生成 {t['chunk_count']} 个文本块")

        return "\n".join(lines)

    def _format_index_summary(self) -> str:
        """格式化索引摘要"""
        t = self.index_timings
        return (
            f"✅ 索引完成！\n"
            f"📄 文件数: {t['file_count']} | 📑 文本块: {t['chunk_count']}\n"
            f"⏱️ 解析: {t['parse_total']:.2f}s | Embedding: {t['embedding']:.2f}s | 总计: {t['total']:.2f}s"
        )

    def search(self, query: str) -> tuple:
        """
        检索知识库
        返回结果和耗时报告
        """
        self.initialize_models()

        if not self.index_builder.is_index_loaded():
            return "❌ 请先索引文档！", ""

        if not query or not query.strip():
            return "请输入查询内容", ""

        print("\n" + "=" * 60)
        print(f"[检索] 查询: {query}")
        t_total = time.time()

        # 1. 混合检索（BM25召回10个 + FAISS语义检索）
        candidates, retrieve_timings = self.retriever.retrieve_hybrid(
            query,
            bm25_top_k=10,
            faiss_top_k=10
        )

        if not candidates:
            return "❌ 未找到相关结果", ""

        # 2. 精排Top-3
        results, rerank_time = self.reranker.rerank(query, candidates, top_k=3)

        total_time = time.time() - t_total

        # 记录耗时
        self.last_search_timings = {
            'bm25': retrieve_timings['bm25'],
            'faiss': retrieve_timings['faiss'],
            'retrieve_total': retrieve_timings['total'],
            'rerank': rerank_time,
            'total': total_time
        }

        # 格式化结果
        result_text = self._format_search_results(results)
        timing_text = self._format_search_timings()

        print(f"[检索] 完成，Top-3，总耗时 {total_time:.3f}秒")
        print("=" * 60)

        return result_text, timing_text, results  # 返回results供LLM使用

    def search_with_llm(self, query: str, use_api_llm: bool = False) -> tuple:
        """
        检索知识库并生成LLM回答
        返回 (检索结果, 耗时报告, LLM生成回答)

        Args:
            query: 查询问题
            use_api_llm: 是否使用本地LLM（默认False使用远程API）
        """
        # 先执行标准检索
        result_text, timing_text, retrieval_results = self.search(query)

        # 如果没有检索结果或没有LLM生成器，直接返回
        if not retrieval_results or not self.llm_generator:
            # 更新timing_text标记无LLM
            timing_text += "\n  🤖 LLM生成:     未启用"
            return result_text, timing_text, ""

        # 切换LLM模式（如果需要）
        # use_api_llm=True 使用API, use_api_llm=False 使用本地模型
        try:
            current_is_local = self.llm_generator.use_local
            want_local = not use_api_llm  # 不勾选API = 使用本地
            if current_is_local != want_local:
                self.llm_generator.switch_mode(
                    use_local=want_local,
                    api_key="sk-ff36ba8f871e4b2bbb60635c0b85124d"
                )
        except Exception as e:
            print(f"[LLM] 模式切换失败: {e}")
            timing_text += f"\n  🤖 LLM生成:     模式切换失败"
            return result_text, timing_text, f"LLM模式切换失败: {e}"

        # 使用LLM生成回答
        try:
            print("\n" + "=" * 60)
            mode_str = "远程API" if use_api_llm else "本地模型"
            print(f"[LLM] 开始生成回答（{mode_str}）...")

            llm_result = self.llm_generator.generate(query, retrieval_results)
            llm_answer = llm_result['answer']
            llm_time = llm_result['generation_time']

            self.last_llm_result = llm_result

            # 获取API专属耗时
            api_time = llm_result.get('api_time', llm_time)

            print(f"[LLM] 生成完成，耗时 {llm_time:.3f}秒")
            print(f"[LLM] 输入token: {llm_result['input_tokens']}, 输出token: {llm_result['output_tokens']}")
            if self.llm_generator.device == "cuda":
                print(f"[LLM] GPU显存: {llm_result.get('gpu_memory_mb', 0):.2f} MB")
            elif self.llm_generator.device == "mps":
                print(f"[LLM] 运行设备: Apple Silicon GPU (MPS)")
            elif self.llm_generator.device == "api":
                first_token = llm_result.get('first_token_time')
                first_token_str = f"{first_token:.2f}s" if first_token else "N/A"
                print(f"[LLM] API模型: {llm_result.get('model', 'unknown')}, 首token: {first_token_str}")
            print("=" * 60)

            # 更新timing_text添加LLM耗时
            mode_label = "API LLM" if use_api_llm else "本地LLM"
            timing_text += f"\n  🤖 {mode_label}:  {llm_time:.3f} 秒"
            if not use_api_llm and api_time != llm_time:
                timing_text += f" (API: {api_time:.3f}秒)"
            timing_text += f"\n  📝 Tokens:      输入{llm_result['input_tokens']} / 输出{llm_result['output_tokens']}"

            # 更新总耗时
            total_with_llm = self.last_search_timings['total'] + llm_time
            timing_text += f"\n" + "-" * 40
            timing_text += f"\n  ⏱️ 完整流程:   {total_with_llm:.3f} 秒 (检索+LLM)"

            return result_text, timing_text, llm_answer

        except Exception as e:
            print(f"[LLM] 生成失败: {e}")
            import traceback
            traceback.print_exc()
            timing_text += f"\n  🤖 LLM生成:     失败 ({str(e)[:30]}...)"
            return result_text, timing_text, f"LLM生成失败: {e}"

    def _format_search_results(self, results: list) -> str:
        """格式化检索结果"""
        lines = []
        lines.append("🔍 检索结果 Top-3")
        lines.append("=" * 60)

        for i, r in enumerate(results, 1):
            lines.append(f"\n【{i}】来源: {r['source']} | 精排分数: {r['score']:.4f}")
            lines.append(f"召回方式: {r['recall_method']}")
            lines.append("-" * 40)
            # 限制显示长度
            text = r['text']
            if len(text) > 300:
                text = text[:300] + "..."
            lines.append(text)

        return "\n".join(lines)

    def _format_search_timings(self) -> str:
        """格式化检索耗时报告"""
        t = self.last_search_timings
        lines = []
        lines.append("⏱️ 检索耗时明细")
        lines.append("-" * 40)
        lines.append(f"  🔍 BM25召回:     {t['bm25']:.3f} 秒")
        lines.append(f"  🔍 FAISS语义检索: {t['faiss']:.3f} 秒")
        lines.append(f"  📊 检索小计:     {t['retrieve_total']:.3f} 秒")
        lines.append(f"  🎯 精排(Rerank): {t['rerank']:.3f} 秒")
        lines.append("-" * 40)
        lines.append(f"  ⏱️ 总耗时:       {t['total']:.3f} 秒")

        return "\n".join(lines)


# 创建应用实例
app = KnowledgeBaseApp()


def create_ui():
    """创建Gradio界面"""
    with gr.Blocks(title="小型中文知识库") as demo:
        gr.Markdown("""
        # 📚 小型中文知识库 (RAG系统)
        ### 基于 BM25 + FAISS-GPU + BGE-Reranker + Qwen-LLM 的智能问答系统
        > 支持 .txt .md .pdf 格式 | 检索 + LLM生成 | 模型运行在 GPU (CUDA/MPS)
        """)

        with gr.Tab("📂 文档索引"):
            gr.Markdown("""
            **使用说明：** 将文档放入 `data/documents/` 目录，然后点击"开始索引"。
            支持格式：`.txt` `.md` `.pdf`
            """)

            with gr.Row():
                index_btn = gr.Button("🚀 开始索引文档", variant="primary", size="lg")

            with gr.Row():
                with gr.Column(scale=2):
                    index_report = gr.Textbox(
                        label="📊 索引详细耗时报告",
                        lines=20,
                        max_lines=30,
                        autoscroll=False
                    )
                with gr.Column(scale=1):
                    index_summary = gr.Textbox(
                        label="✅ 索引摘要",
                        lines=5,
                        interactive=False
                    )

            index_btn.click(
                fn=app.index_documents,
                outputs=[index_report, index_summary]
            )

        with gr.Tab("🔍 智能问答"):
            gr.Markdown("输入问题，系统将通过检索 + LLM生成返回自然语言回答。")

            with gr.Row():
                query_input = gr.Textbox(
                    label="请输入问题",
                    placeholder="例如：什么是机器学习？",
                    lines=2,
                    scale=4
                )
                search_btn = gr.Button("🤖 智能回答", variant="primary", scale=1)

            # LLM模式选择（默认本地模型，API较慢）
            with gr.Row():
                use_api_llm = gr.Checkbox(
                    label="使用百炼API（不勾选使用本地模型，更快更稳定）",
                    value=False,
                    info="⚠️ 百炼API测试显示平均20-80秒响应，本地模型约5-10秒。除非网络极好，否则建议不勾选"
                )

            # LLM生成的答案（放在最前面）
            llm_answer = gr.Textbox(
                label="🤖 LLM智能回答",
                lines=10,
                max_lines=20,
                autoscroll=False,
                interactive=False
            )

            with gr.Row():
                with gr.Column(scale=3):
                    search_results = gr.Textbox(
                        label="📄 参考文档（检索结果Top-3）",
                        lines=20,
                        max_lines=30,
                        autoscroll=False
                    )
                with gr.Column(scale=1):
                    timing_report = gr.Textbox(
                        label="⏱️ 耗时明细",
                        lines=10,
                        interactive=False
                    )

            search_btn.click(
                fn=app.search_with_llm,
                inputs=[query_input, use_api_llm],
                outputs=[search_results, timing_report, llm_answer]
            )

            # 支持回车搜索
            query_input.submit(
                fn=app.search_with_llm,
                inputs=[query_input, use_api_llm],
                outputs=[search_results, timing_report, llm_answer]
            )

        with gr.Tab("ℹ️ 系统信息"):
            import torch
            import platform
            try:
                if torch.backends.mps.is_available():
                    # macOS MPS
                    gpu_info = (
                        f"- **GPU加速**: ✅ Apple Silicon (MPS)\n"
                        f"- **设备**: {platform.processor()}\n"
                        f"- **系统**: macOS\n"
                        f"- **说明**: MPS用于Embedding/Rerank/LLM，FAISS使用CPU"
                    )
                elif torch.cuda.is_available():
                    gpu_name = torch.cuda.get_device_name(0)
                    gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
                    gpu_info = (
                        f"- **GPU加速**: ✅ NVIDIA CUDA\n"
                        f"- **CUDA版本**: {torch.version.cuda}\n"
                        f"- **GPU**: {gpu_name}\n"
                        f"- **GPU显存**: {gpu_mem:.1f} GB (总计)"
                    )
                else:
                    gpu_info = (
                        f"- **GPU加速**: ❌ 不可用\n"
                        f"- **注意**: 模型将在CPU上运行\n"
                        f"- **建议**: 安装GPU版PyTorch以获得更好性能"
                    )
            except Exception as e:
                gpu_info = f"- **GPU检测出错**: {e}"

            # 获取LLM信息
            llm_info = "未加载"
            try:
                if app.llm_generator:
                    if app.llm_generator.use_local:
                        llm_info = "本地模型 (Qwen2.5-0.5B) - 需勾选复选框加载"
                    else:
                        llm_info = "百炼API (qwen3.5-27b) - 默认"
                else:
                    llm_info = "等待初始化..."
            except:
                llm_info = "检查中..."

            gr.Markdown(f"""
            ### 系统配置
            - **PyTorch版本**: {torch.__version__}
            {gpu_info}

            ### 模型配置
            - **Embedding模型**: AI-ModelScope/m3e-small (512维)
            - **Rerank模型**: Xorbits/bge-reranker-base
            - **LLM生成模型**: {llm_info}
            - **向量库**: FAISS (GPU优先，自动回退CPU)
            - **分词器**: jieba (中文BM25)

            ### API配置
            - **百炼平台**: https://dashscope.aliyuncs.com
            - **默认模型**: qwen3.6-flash (轻量级，更快)
            - **本地模型**: Qwen2.5-0.5B-Instruct (约1GB显存)

            ### 索引状态
            - 索引目录: `data/`
            - 文档目录: `data/documents/`
            """)

    return demo


if __name__ == "__main__":
    demo = create_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True
    )
