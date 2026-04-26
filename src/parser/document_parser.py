"""文档解析器 - 支持PDF、MD、TXT"""
import os
import re
import time
import fitz  # pymupdf
import markdown
from typing import List, Dict, Tuple


class DocumentParser:
    """文档解析器，支持PDF、Markdown、TXT格式"""

    def __init__(self, chunk_size: int = 500, overlap: int = 50):
        """
        初始化解析器

        Args:
            chunk_size: 每个文本块的最大字符数
            overlap: 相邻文本块的重叠字符数
        """
        self.chunk_size = chunk_size
        self.overlap = overlap

    def parse_file(self, file_path: str) -> Tuple[List[Dict], float]:
        """
        解析单个文件，返回文本块列表和耗时

        Returns:
            (文本块列表, 解析耗时(秒))
        """
        start_time = time.time()

        ext = os.path.splitext(file_path)[1].lower()

        if ext == '.pdf':
            text = self._parse_pdf(file_path)
        elif ext in ('.md', '.markdown'):
            text = self._parse_markdown(file_path)
        elif ext == '.txt':
            text = self._parse_txt(file_path)
        else:
            raise ValueError(f"不支持的文件格式: {ext}")

        # 分块
        chunks = self._chunk_text(text, file_path)

        elapsed = time.time() - start_time
        return chunks, elapsed

    def _parse_pdf(self, file_path: str) -> str:
        """解析PDF文件 - 使用pymupdf（更轻量）"""
        text = ""
        doc = fitz.open(file_path)
        for page in doc:
            page_text = page.get_text()
            if page_text:
                text += page_text + "\n"
        doc.close()
        return text

    def _parse_markdown(self, file_path: str) -> str:
        """解析Markdown文件"""
        with open(file_path, 'r', encoding='utf-8') as f:
            md_content = f.read()
        # 将Markdown转换为纯文本
        md = markdown.Markdown(extensions=['extra'])
        html = md.convert(md_content)
        # 简单去除HTML标签
        text = re.sub(r'<[^>]+>', '', html)
        # 去除多余空行
        text = re.sub(r'\n{3,}', '\n\n', text)
        return text.strip()

    def _parse_txt(self, file_path: str) -> str:
        """解析TXT文件"""
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()

    def _chunk_text(self, text: str, source_file: str) -> List[Dict]:
        """将文本分块，使用滑动窗口确保语义连贯"""
        chunks = []
        base_name = os.path.basename(source_file)

        # 按段落分割
        paragraphs = [p.strip() for p in text.split('\n') if p.strip()]

        current_chunk = ""
        chunk_id = 0

        for para in paragraphs:
            # 如果当前块加上新段落超过限制，先保存当前块
            if len(current_chunk) + len(para) > self.chunk_size:
                if current_chunk:
                    chunks.append({
                        'id': f"{base_name}_{chunk_id}",
                        'text': current_chunk.strip(),
                        'source': base_name
                    })
                    chunk_id += 1

                # 如果单个段落就超过限制，按句子分割
                if len(para) > self.chunk_size:
                    current_chunk = self._split_long_paragraph(para, chunks, base_name, chunk_id)
                    chunk_id = len(chunks)
                else:
                    current_chunk = para
            else:
                current_chunk += "\n" + para if current_chunk else para

        # 保存最后一个块
        if current_chunk.strip():
            chunks.append({
                'id': f"{base_name}_{chunk_id}",
                'text': current_chunk.strip(),
                'source': base_name
            })

        return chunks

    def _split_long_paragraph(self, para: str, chunks: List[Dict], base_name: str, start_id: int) -> str:
        """处理超长段落，按句子分割"""
        # 中文句子分隔符
        sentences = re.split(r'([。！？；\.\!\?\;])', para)
        # 合并分隔符和句子
        merged = []
        for i in range(0, len(sentences) - 1, 2):
            merged.append(sentences[i] + (sentences[i + 1] if i + 1 < len(sentences) else ''))
        if len(sentences) % 2 == 1:
            merged.append(sentences[-1])

        current_chunk = ""
        chunk_id = start_id

        for sent in merged:
            if len(current_chunk) + len(sent) > self.chunk_size:
                if current_chunk:
                    chunks.append({
                        'id': f"{base_name}_{chunk_id}",
                        'text': current_chunk.strip(),
                        'source': base_name
                    })
                    chunk_id += 1
                current_chunk = sent
            else:
                current_chunk += sent

        return current_chunk

    def parse_directory(self, directory: str) -> Tuple[List[Dict], Dict[str, float]]:
        """
        解析目录下的所有文档

        Returns:
            (所有文本块列表, 每个文件的耗时字典)
        """
        all_chunks = []
        file_times = {}

        supported_exts = {'.pdf', '.md', '.markdown', '.txt'}

        for root, _, files in os.walk(directory):
            for file in files:
                ext = os.path.splitext(file)[1].lower()
                if ext not in supported_exts:
                    continue

                file_path = os.path.join(root, file)
                try:
                    chunks, elapsed = self.parse_file(file_path)
                    all_chunks.extend(chunks)
                    file_times[file] = elapsed
                    print(f"  解析 {file}: {len(chunks)} 个块, 耗时 {elapsed:.3f}秒")
                except Exception as e:
                    print(f"  解析 {file} 失败: {e}")
                    file_times[file] = -1

        return all_chunks, file_times
