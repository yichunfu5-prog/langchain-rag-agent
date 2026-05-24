"""
配置中心 —— 统一管理环境变量、LLM 实例、MCP 连接参数。
"""
import os
import httpx
from dataclasses import dataclass, field
from dotenv import load_dotenv
from langchain_community.chat_models.tongyi import ChatTongyi
load_dotenv()


@dataclass
class Config:
    """全局配置，单例语义 —— 模块级 CONFIG 实例"""

    # API 密钥
    api_key: str = field(
        default_factory=lambda: os.getenv("DASHSCOPE_API_KEY", "")
    )

    # LLM参数
    model_name: str = "qwen3-max"
    temperature: float = 0.7

    # MCP 连接（阿里百炼高德地图）
    mcp_transport: str = "http"
    mcp_url: str = "https://dashscope.aliyuncs.com/api/v1/mcps/amap-maps/mcp"

    # 工具领域映射
    tool_domains: dict = field(default_factory=lambda: {
        "poi":     ["maps_text_search", "maps_search_detail"],
        "weather": ["maps_weather"],
        "location":   ["maps_ip_location"],
    })

    # 用户 IP 地址（留空则自动获取公网 IP）
    ip: str = os.getenv("IP", "")

    @staticmethod
    async def get_public_ip() -> str:
        """自动获取当前网络的公网 IPv4 地址，多个服务做容灾。"""
        services = [
            # 国内优先（响应更快、不被墙）
            ("https://myip.ipip.net", "text"),
            ("https://cip.cc", "text"),
            # 海外备用
            ("https://api.ipify.org", "text"),
            ("https://ifconfig.me/ip", "text"),
        ]
        async with httpx.AsyncClient(timeout=5) as client:
            for url, mode in services:
                try:
                    resp = await client.get(url)
                    resp.raise_for_status()
                    text = resp.text.strip()
                    if mode == "text":
                        # 从响应中提取第一个合法 IPv4 地址
                        import re
                        match = re.search(r"\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}", text)
                        if match:
                            ip = match.group(0)
                            print(f"[IP检测] {url} → {ip}")
                            return ip
                except Exception:
                    continue
        return ""

    # 自动检查初始化
    def __post_init__(self):
        if not self.api_key:
            raise ValueError("请配置 DASHSCOPE_API_KEY")

    # 创建模型实例对象
    def create_llm(self) -> ChatTongyi:
        return ChatTongyi(
            model=self.model_name,
            api_key=self.api_key,
            temperature=self.temperature,
            streaming=True,          # ← 启用水龙头，流式输出最远走到这里
        )


CONFIG = Config()
