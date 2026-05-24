"""
RAG 模块专用配置 —— 涵盖知识库构建、检索、LLM、MCP 连接。
与项目根目录 config.py（仅服务于 agent_test.py / 独立 MCP 测试）职责分离。
"""
import os
import re
from dataclasses import dataclass, field
from dotenv import load_dotenv

import httpx

load_dotenv()


@dataclass
class RAGConfig:
    """RAG + MCP 一体化配置，实例化后注入各服务"""

    # ========== 路径 ==========
    data_dir: str = "data"
    chroma_persist_dir: str = "./rag/chroma_db"
    collection_name: str = "agent_knowledge"
    md5_record_path: str = "./rag/md5.text"
    chat_history_dir: str = "./rag/chat_history"

    # ========== 文本分割 ==========
    chunk_size: int = 500
    chunk_overlap: int = 50
    separators: list = field(default_factory=lambda: [
        "\n\n", "\n", ".", "!", "?", "。", "！", "？", " ", ""
    ])
    max_split_threshold: int = 500

    # ========== 检索 ==========
    retrieval_top_k: int = 3

    # ========== 模型 ==========
    embedding_model: str = "text-embedding-v4"
    chat_model: str = "qwen3-max"

    # ========== MCP 连接 ==========
    mcp_transport: str = "http"
    mcp_url: str = "https://dashscope.aliyuncs.com/api/v1/mcps/amap-maps/mcp"
    tool_domains: dict = field(default_factory=lambda: {
        "location": ["maps_ip_location"],
        "weather": ["maps_weather"],
    })

    # ========== 用户 IP ==========
    ip: str = field(default_factory=lambda: os.getenv("IP", ""))

    # ========== API 密钥 ==========
    @property
    def api_key(self) -> str:
        return os.getenv("DASHSCOPE_API_KEY", "")

    def __post_init__(self):
        if not self.api_key:
            raise ValueError("请配置 DASHSCOPE_API_KEY 环境变量")

    @staticmethod
    async def get_public_ip() -> str:
        """自动获取当前公网 IPv4 地址，多服务容灾"""
        services = [
            ("https://myip.ipip.net", "text"),
            ("https://cip.cc", "text"),
            ("https://api.ipify.org", "text"),
            ("https://ifconfig.me/ip", "text"),
        ]
        async with httpx.AsyncClient(timeout=5) as client:
            for url, _ in services:
                try:
                    resp = await client.get(url)
                    resp.raise_for_status()
                    match = re.search(
                        r"\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}", resp.text
                    )
                    if match:
                        ip = match.group(0)
                        print(f"[IP检测] {url} → {ip}")
                        return ip
                except Exception:
                    continue
        return ""
