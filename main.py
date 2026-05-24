"""
主入口 —— 构建知识库 + MCP 增强的交互式问答。
用法:
    python main.py               # 构建知识库 + 交互式问答
    python main.py --build        # 仅构建知识库
    python main.py --ask          # 仅交互式问答
"""
import argparse
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mcp_service.mcp_client import McpClientManager
from rag import RAGConfig, KnowledgeBaseBuilder, RagAgent


def build_knowledge_base(config: RAGConfig):
    kb = KnowledgeBaseBuilder(config)
    kb.build_from_directory()


async def interactive_qa(config: RAGConfig):
    # 1. 获取用户 IP
    ip = config.ip or await config.get_public_ip()
    if not ip:
        print("[警告] 无法获取公网 IP，定位功能不可用")
    else:
        print(f"[IP] {ip}")

    # 2. 初始化 MCP 客户端，拉取位置 + 天气工具
    print("[MCP] 正在连接高德地图服务...")
    manager = McpClientManager()
    location_tools = await manager.get_tools_for("location")
    weather_tools = await manager.get_tools_for("weather")
    mcp_tools = [*location_tools, *weather_tools]
    print(f"[MCP] 已加载 {len(mcp_tools)} 个工具: "
          f"{', '.join(t.name for t in mcp_tools)}")

    # 3. 创建智能体（知识库 + MCP 工具）
    agent = RagAgent(config=config, mcp_tools=mcp_tools, user_ip=ip)
    session_id = "interactive"

    print("\n" + "=" * 50)
    print("RAG + MCP 混合智能体")
    print("  /exit  退出    /clear  清空历史")
    print("  试试: 我在哪里？今天天气如何？适合用扫地机器人吗？")
    print("=" * 50)

    while True:
        try:
            question = input("\n🧑 问: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见!")
            break

        if not question:
            continue
        if question.lower() == "/exit":
            print("再见!")
            break
        if question.lower() == "/clear":
            agent.clear_history(session_id)
            print("[已清空对话历史]")
            continue

        try:
            answer = await agent.query(question, session_id)
            print(f"\n🤖 答: {answer}")
        except Exception as e:
            print(f"\n[错误] {e}")


async def main_async():
    parser = argparse.ArgumentParser(description="RAG + MCP 混合智能体")
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--ask", action="store_true")
    args = parser.parse_args()

    if not args.build and not args.ask:
        args.build = True
        args.ask = True

    config = RAGConfig()

    if args.build:
        build_knowledge_base(config)

    if args.ask:
        await interactive_qa(config)


def main():
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
