"""
RAG + MCP 混合智能体 —— LLM 自主调用知识库检索、IP定位、天气查询工具，
对话历史自动持久化，后续提问可关联之前的查询结果。
"""
from typing import Optional, List

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langchain_community.chat_models.tongyi import ChatTongyi
from langchain_core.tools import BaseTool

from .config import RAGConfig
from .history import HistoryManager
from .knowledge_base import KnowledgeBaseBuilder

load_dotenv()

SYSTEM_PROMPT = """你是一个专业的扫地机器人客服助手。你可以使用以下工具:

1. **search_knowledge_base** — 搜索扫地机器人知识库，涵盖维护保养、故障排除、选购指南、常见问题等
2. **maps_ip_location** — 根据IP地址查询用户当前所在的地理位置（城市、省份等）
3. **maps_weather** — 查询指定城市的实时天气信息

工作规则:
- 用户询问产品问题时，优先使用 search_knowledge_base 搜索知识库
- 用户询问位置或天气时，调用对应的 MCP 工具查询
- 当用户问题涉及"根据天气"、"这里的气候"等需要结合环境的场景，先查天气和位置，再查知识库给建议
- 回答时明确标注信息来源（知识库/天气查询/位置查询）
- 用中文简洁专业的回答

{ip_hint}"""


class RagAgent:
    """混合智能体——组合 MCP 工具 + RAG 检索工具，LLM 自主决策调用"""

    def __init__(
        self,
        config: Optional[RAGConfig] = None,
        mcp_tools: Optional[List[BaseTool]] = None,
        user_ip: str = "",
    ):
        self.config = config or RAGConfig()
        self.mcp_tools = mcp_tools or []

        self.kb = KnowledgeBaseBuilder(self.config)
        self.history_manager = HistoryManager(self.config.chat_history_dir)
        self.llm = ChatTongyi(
            model=self.config.chat_model,
            api_key=self.config.api_key,
        )

        # 将用户 IP 注入 system prompt，LLM 调用定位工具时可作为参数
        ip_hint = (
            f"当前用户的公网IP地址是: {user_ip}。"
            f"当用户要求查询位置或天气时，请直接使用此IP调用 maps_ip_location。"
            if user_ip
            else ""
        )
        system_prompt = SYSTEM_PROMPT.format(ip_hint=ip_hint)

        all_tools = [self._create_rag_tool()] + self.mcp_tools
        self.agent = create_agent(
            model=self.llm,
            tools=all_tools,
            system_prompt=system_prompt,
        )

    def _create_rag_tool(self):
        """将知识库检索器包装为 LangChain Tool"""
        retriever = self.kb.get_retriever()

        @tool
        def search_knowledge_base(query: str) -> str:
            """搜索扫地机器人知识库。涵盖范围：产品维护保养、故障排除、选购指南、常见问题解答。
            :param query: 搜索关键词或问题，例如"日常如何保养"、"E13错误代码"、"适合宠物家庭的机型"
            """
            docs = retriever.invoke(query)
            if not docs:
                return "[知识库] 未找到相关参考资料"

            parts = []
            for doc in docs:
                source = doc.metadata.get("source", "未知来源")
                parts.append(f"[来源: {source}]\n{doc.page_content}")
            return "\n\n---\n\n".join(parts)

        return search_knowledge_base

    async def query(self, question: str, session_id: str = "default") -> str:
        """异步问答，自动维护对话历史"""
        history = self.history_manager.get(session_id)

        # 组装消息：历史消息 + 新问题
        messages = history.messages + [HumanMessage(content=question)]

        result = await self.agent.ainvoke({"messages": messages})

        # 持久化全部消息（含工具调用中间结果）
        all_messages = result["messages"]
        history.clear()
        history.add_messages(all_messages)

        # 返回最后一条 AI 消息
        return all_messages[-1].content

    def clear_history(self, session_id: str = "default") -> None:
        """清空指定会话的历史"""
        self.history_manager.get(session_id).clear()
