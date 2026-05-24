"""
知识库构建器 —— 负责从 data/ 目录加载文件、去重、分割、向量化并持久化。
"""
import os
import hashlib
from datetime import datetime
from typing import List, Optional

from langchain_chroma import Chroma
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import RAGConfig
from .loaders import DocumentLoader


class DedupService:
    """基于 MD5 的内容去重，记录持久化到本地文件"""

    def __init__(self, record_path: str):
        self.record_path = record_path
        self._records: set = self._load_records()

    def _load_records(self) -> set:
        if not os.path.exists(self.record_path):
            open(self.record_path, "w", encoding="utf-8").close()
            return set()
        with open(self.record_path, "r", encoding="utf-8") as f:
            return {line.strip() for line in f if line.strip()}

    # 将字符串转换为md5格式
    @staticmethod
    def _md5(text: str) -> str:
        return hashlib.md5(text.encode("utf-8")).hexdigest()

    # 判断新传进来的字符串是否已经处理过
    def exists(self, content: str) -> bool:
        return self._md5(content) in self._records

    # 添加内容
    def mark(self, content: str) -> None:
        md5_hex = self._md5(content)
        self._records.add(md5_hex)
        with open(self.record_path, "a", encoding="utf-8") as f:
            f.write(md5_hex + "\n")


class TextSplitter:
    """文本分割器封装"""

    def __init__(self, config: RAGConfig):
        self.config = config
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            separators=config.separators,
            length_function=len,
        )

    def split(self, text: str) -> List[str]:
        if len(text) <= self.config.max_split_threshold:
            return [text]
        return self._splitter.split_text(text)


class KnowledgeBaseBuilder:
    """知识库构建入口 —— 编排加载、去重、分割、向量化全流程"""

    def __init__(self, config: Optional[RAGConfig] = None):
        self.config = config or RAGConfig()

        os.makedirs(self.config.chroma_persist_dir, exist_ok=True)

        self.embedding = DashScopeEmbeddings(model=self.config.embedding_model)
        self.splitter = TextSplitter(self.config)
        self.dedup = DedupService(self.config.md5_record_path)

        self.vector_store = Chroma(
            collection_name=self.config.collection_name,
            embedding_function=self.embedding,
            persist_directory=self.config.chroma_persist_dir,
        )

    def build_from_directory(self, directory: Optional[str] = None) -> int:
        """从目录批量构建知识库，返回新入库的文档片段数"""
        directory = directory or self.config.data_dir
        if not os.path.isdir(directory):
            raise FileNotFoundError(f"目录不存在: {directory}")

        print(f"\n{'='*50}")
        print(f"开始构建知识库: {directory}")
        print(f"{'='*50}")

        documents = DocumentLoader.load_directory(directory)
        if not documents:
            print("未找到可加载的文件")
            return 0

        total_chunks = 0
        for doc in documents:
            source = doc.metadata.get("source", "unknown")

            if self.dedup.exists(doc.page_content):
                print(f"  [跳过] {source} — 内容已存在")
                continue

            chunks = self.splitter.split(doc.page_content)
            metadatas = [{
                "source": source,
                "create_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            } for _ in chunks]

            self.vector_store.add_texts(chunks, metadatas=metadatas)
            self.dedup.mark(doc.page_content)
            total_chunks += len(chunks)
            print(f"  [入库] {source} → {len(chunks)} 个片段")

        print(f"\n知识库构建完成，共新增 {total_chunks} 个文档片段\n")
        return total_chunks

    def add_text(self, content: str, source: str = "manual") -> str:
        """手动添加单条文本"""
        if self.dedup.exists(content):
            return "[跳过] 内容已存在"

        chunks = self.splitter.split(content)
        metadatas = [{
            "source": source,
            "create_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        } for _ in chunks]

        self.vector_store.add_texts(chunks, metadatas=metadatas)
        self.dedup.mark(content)
        return f"[成功] {source} → {len(chunks)} 个片段已入库"

    def get_retriever(self):
        """返回检索器，供 RAG 链使用"""
        return self.vector_store.as_retriever(
            search_kwargs={"k": self.config.retrieval_top_k}
        )
