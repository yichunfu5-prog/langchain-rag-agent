"""
智净灵境 — 扫地/拖地机器人智能客服系统
Streamlit Web 服务，双页面：用户智能问答 + 商家知识库管理
"""
import streamlit as st
import asyncio
import sys
import os
import uuid
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rag import RAGConfig, KnowledgeBaseBuilder, RagAgent
from rag.loaders import DocumentLoader
from mcp_service.mcp_client import McpClientManager

# ============================================================
# 页面配置
# ============================================================
st.set_page_config(
    page_title="智净灵境 · 智能客服",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# CSS 样式
# ============================================================
def inject_css():
    st.markdown("""
    <style>
    .main-header {
        text-align: center;
        padding: 1.8rem 0;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 14px;
        margin-bottom: 0.3rem;
    }
    .main-header h1 {
        color: #fff;
        font-size: 2.4rem;
        margin: 0;
        letter-spacing: 2px;
    }
    .main-header .subtitle {
        color: rgba(255,255,255,0.88);
        font-size: 1.05rem;
        margin: 0.4rem 0 0 0;
    }
    .location-badge {
        text-align: center;
        padding: 0.7rem 1rem;
        background: #f0f2f6;
        border-radius: 10px;
        margin: 0.8rem 0 1.2rem 0;
        font-size: 1rem;
        color: #444;
        border-left: 4px solid #667eea;
    }
    .footer {
        text-align: center;
        padding: 1.2rem;
        color: #aaa;
        font-size: 0.82rem;
        margin-top: 2rem;
    }
    .kb-file-list li {
        margin: 0.3rem 0;
    }
    </style>
    """, unsafe_allow_html=True)


# ============================================================
# 异步 → 同步 桥接
# ============================================================
def run_async(coro):
    """在同步上下文中安全执行异步协程，每次调用新建事件循环"""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    new_loop = asyncio.new_event_loop()
    try:
        return new_loop.run_until_complete(coro)
    finally:
        new_loop.close()


# ============================================================
# 全局缓存资源（跨用户共享的重量级对象）
# ============================================================
@st.cache_resource
def get_config():
    return RAGConfig()


@st.cache_resource
def get_mcp_tools():
    """获取 MCP 定位 + 天气工具，全局缓存；失败时返回空列表"""
    async def _fetch():
        manager = McpClientManager()
        loc_tools = await manager.get_tools_for("location")
        wth_tools = await manager.get_tools_for("weather")
        return [*loc_tools, *wth_tools]
    try:
        return run_async(_fetch())
    except Exception:
        return []


# ============================================================
# 会话状态初始化
# ============================================================
def init_session_state():
    defaults = {
        "session_id": str(uuid.uuid4()),
        "messages": [],            # [{role, content, timestamp, question?}]
        "user_ip": "",
        "user_location": "",       # "湖南省长沙市"
        "location_ready": False,
        "pending_question": "",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def get_or_create_agent():
    """按用户 IP 创建/获取智能体实例，缓存在当前会话中"""
    config = get_config()
    user_ip = st.session_state.get("user_ip", "")
    cache_key = f"_agent_{user_ip}"
    if cache_key not in st.session_state:
        mcp_tools = get_mcp_tools()
        st.session_state[cache_key] = RagAgent(
            config=config,
            mcp_tools=mcp_tools,
            user_ip=user_ip,
        )
    return st.session_state[cache_key]


# ============================================================
# IP 检测 + 位置获取
# ============================================================
async def detect_location(config: RAGConfig):
    """获取公网 IP 并通过 MCP 解析地理位置，失败则优雅降级"""
    # 获取 IP（带超时兜底）
    try:
        ip = await asyncio.wait_for(config.get_public_ip(), timeout=8)
    except Exception:
        ip = ""
    st.session_state.user_ip = ip or ""

    if not ip:
        st.session_state.user_location = "未知地区"
        st.session_state.location_ready = True
        return

    # 通过 MCP 解析位置
    try:
        manager = McpClientManager()
        location_tools = await asyncio.wait_for(
            manager.get_tools_for("location"), timeout=10
        )
        if location_tools:
            result = await asyncio.wait_for(
                location_tools[0].ainvoke({"ip": ip}), timeout=8
            )
            st.session_state.user_location = _parse_location(result)
        else:
            st.session_state.user_location = "未知地区"
    except Exception:
        st.session_state.user_location = "未知地区"

    st.session_state.location_ready = True


def _parse_location(raw) -> str:
    """从 MCP 返回结果中提取 省份+城市"""
    import re
    import json

    # 1. 统一转为字符串
    if isinstance(raw, str):
        text = raw
    elif isinstance(raw, list) and raw:
        item = raw[0]
        text = item.get("text", item.get("content", str(item))) if isinstance(item, dict) else str(item)
    elif isinstance(raw, dict):
        text = raw.get("text", raw.get("content", str(raw)))
    else:
        text = str(raw)

    # 2. 尝试 JSON 解析（MCP 高德地图返回 JSON 格式）
    #    先提取 JSON 对象
    json_match = re.search(r'\{[^{}]*"province"[^{}]*\}', text)
    if json_match:
        try:
            obj = json.loads(json_match.group(0))
            province = obj.get("province", "")
            city = obj.get("city", "")
            # 直辖市 city 可能为空
            if province and city:
                return f"{province}{city}"
            if province:
                return province
        except json.JSONDecodeError:
            pass

    # 3. 正则匹配中文地址模式
    m = re.search(r"([一-龥]{2,4}(?:省|自治区))([一-龥]{2,6}市)", text)
    if m:
        return m.group(0)
    m = re.search(r"([一-龥]{2,4}市)[一-龥]{1,3}区", text)
    if m:
        return m.group(0)

    # 4. 回退
    cleaned = text.strip().replace("\n", " ")[:60]
    return cleaned if len(cleaned) <= 20 else cleaned[:20] + "..."


# ============================================================
# Markdown 导出
# ============================================================
def generate_chat_markdown(messages: list) -> str:
    """将对话历史导出为 Markdown 文件"""
    lines = [
        "# 智净灵境 · 对话记录",
        "",
        f"**导出时间：** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"**用户位置：** {st.session_state.get('user_location', '未知')}",
        f"**会话 ID：** {st.session_state.get('session_id', '')[:8]}...",
        "",
        "---",
        "",
    ]
    for msg in messages:
        role_icon = "🧑" if msg["role"] == "user" else "🤖"
        role_name = "用户" if msg["role"] == "user" else "智净灵境 · 智能客服"
        ts = msg.get("timestamp", "")
        q = msg.get("question", "")
        lines.append(f"### {role_icon} {role_name}")
        if ts:
            lines.append(f"*{ts}*")
        lines.append("")
        if msg["role"] == "assistant" and q:
            lines.append(f"> **关联问题：** {q}")
            lines.append("")
        lines.append(msg["content"])
        lines.append("")
        lines.append("---")
        lines.append("")
    return "\n".join(lines)


def generate_answer_markdown(question: str, answer: str, ts: str) -> str:
    """单条问答导出为 Markdown"""
    return "\n".join([
        "# 智净灵境 · 问答记录",
        "",
        f"**时间：** {ts}",
        f"**用户位置：** {st.session_state.get('user_location', '未知')}",
        "",
        "---",
        "",
        "## 🧑 用户问题",
        "",
        question,
        "",
        "## 🤖 智能回复",
        "",
        answer,
        "",
        "---",
        "",
        "*由智净灵境扫地/拖地机器人智能客服系统生成*",
    ])


# ============================================================
# 页面一：智能客服（用户端）
# ============================================================
def page_customer_service():
    # ---- 标题 ----
    st.markdown("""
    <div class="main-header">
        <h1>🤖 智净灵境</h1>
        <p class="subtitle">扫地 / 拖地机器人 · AI 智能客服系统</p>
    </div>
    """, unsafe_allow_html=True)

    # ---- 位置欢迎语 ----
    loc = st.session_state.get("user_location", "")
    if loc and loc != "未知地区":
        st.markdown(f"""
        <div class="location-badge">
            📍 <strong>{loc}</strong> 的用户，欢迎您咨询
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="location-badge">
            🌐 欢迎您咨询扫地/拖地机器人相关问题
        </div>
        """, unsafe_allow_html=True)

    # ---- 侧边栏 ----
    with st.sidebar:
        st.markdown("## ⚙️ 会话管理")

        msg_count = len(st.session_state.messages)
        st.caption(f"当前会话共 {msg_count} 条消息")

        c1, c2 = st.columns(2)
        with c1:
            if st.button("🗑️ 清空对话", use_container_width=True):
                st.session_state.messages = []
                agent = get_or_create_agent()
                agent.clear_history(st.session_state.session_id)
                st.rerun()
        with c2:
            if st.session_state.messages:
                md_data = generate_chat_markdown(st.session_state.messages)
                st.download_button(
                    label="📥 导出全部",
                    data=md_data,
                    file_name=f"chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
                    mime="text/markdown",
                    use_container_width=True,
                )

        st.divider()

        # ---- 快捷问题 ----
        st.markdown("### ⚡ 快捷提问")
        quick_questions = [
            "扫地机器人日常如何保养？",
            "机器人报E13错误代码怎么办？",
            "如何选购适合宠物家庭的扫地机？",
            "扫拖一体机和单独扫地机哪个好？",
            "机器人吸力变弱如何排查？",
        ]
        for q in quick_questions:
            if st.button(q, use_container_width=True, key=f"qq_{q[:12]}"):
                st.session_state.pending_question = q
                st.rerun()

    # ---- 历史对话展示 ----
    for i, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                ts = msg.get("timestamp", "")
                safe_ts = ts.replace(":", "-").replace(" ", "_") if ts else str(i)
                question = msg.get("question", "")
                md_data = generate_answer_markdown(question, msg["content"], ts)
                st.download_button(
                    label="📥 下载此回答",
                    data=md_data,
                    file_name=f"answer_{safe_ts}.md",
                    mime="text/markdown",
                    key=f"dl_{i}_{safe_ts}",
                )

    # ---- 输入区 ----
    question = st.chat_input("请输入您关于扫地/拖地机器人的问题…")

    # 快捷问题触发
    if not question and st.session_state.get("pending_question"):
        question = st.session_state.pending_question
        st.session_state.pending_question = ""

    if question:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        st.session_state.messages.append({
            "role": "user",
            "content": question,
            "timestamp": ts,
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("🤔 正在为您查找答案…"):
                try:
                    agent = get_or_create_agent()
                    answer = run_async(
                        agent.query(question, st.session_state.session_id)
                    )
                    st.markdown(answer)

                    ans_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "timestamp": ans_ts,
                        "question": question,
                    })
                    # 当前轮立即提供下载入口
                    md_data = generate_answer_markdown(question, answer, ans_ts)
                    safe_ts = ans_ts.replace(":", "-").replace(" ", "_")
                    st.download_button(
                        label="📥 下载此回答",
                        data=md_data,
                        file_name=f"answer_{safe_ts}.md",
                        mime="text/markdown",
                        key=f"dl_inline_{safe_ts}",
                    )
                except Exception as e:
                    st.error(f"抱歉，系统出错了：{e}")

        # 刷新页面以同步历史循环 & 侧边栏导出
        st.rerun()


# ============================================================
# 页面二：知识库管理（商家端）
# ============================================================
def page_knowledge_management():
    config = get_config()

    st.markdown("""
    <div class="main-header">
        <h1>📚 知识库管理</h1>
        <p class="subtitle">上传文档 · 扩充知识 · 提升服务质量</p>
    </div>
    """, unsafe_allow_html=True)

    # ---- 侧边栏 ----
    with st.sidebar:
        st.markdown("## 📋 支持格式")
        st.info("**PDF** (.pdf)  ·  **文本文件** (.txt)\n\n上传的文件将自动分割、去重并加入向量知识库。")

        st.divider()
        st.markdown("## 📊 知识库状态")
        try:
            kb = KnowledgeBaseBuilder(config)
            count = kb.vector_store._collection.count()
            st.metric("向量片段总数", count)
        except Exception as e:
            st.metric("向量片段总数", "加载中…")
            st.caption(f"*ChromaDB 未就绪: {e}*")

        st.divider()
        st.markdown("## 🔄 重建知识库")
        if st.button("从 data 目录全量重建", use_container_width=True):
            with st.spinner("重建中，请稍候…"):
                kb2 = KnowledgeBaseBuilder(config)
                count = kb2.build_from_directory()
            st.success(f"重建完成！共入库 {count} 个文档片段")

    # ---- 主区域 ----
    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.markdown("### 📤 上传新文档")
        uploaded_files = st.file_uploader(
            "选择 PDF 或 TXT 文件（可多选）",
            type=["pdf", "txt"],
            accept_multiple_files=True,
        )

        if uploaded_files:
            if st.button("🚀 导入知识库", type="primary", use_container_width=True):
                kb = KnowledgeBaseBuilder(config)
                total_chunks = 0
                skipped = 0
                progress_bar = st.progress(0)
                status_text = st.empty()

                for idx, file in enumerate(uploaded_files):
                    status_text.text(f"处理中 ({idx + 1}/{len(uploaded_files)}): {file.name}")

                    temp_path = os.path.join(config.data_dir, file.name)
                    os.makedirs(config.data_dir, exist_ok=True)
                    with open(temp_path, "wb") as f:
                        f.write(file.getbuffer())

                    try:
                        docs = DocumentLoader.load(temp_path)
                        for doc in docs:
                            result = kb.add_text(doc.page_content, source=file.name)
                            if "[成功]" in result:
                                total_chunks += 1
                            else:
                                skipped += 1
                    except Exception as e:
                        st.error(f"❌ `{file.name}` 处理失败: {e}")

                    progress_bar.progress((idx + 1) / len(uploaded_files))

                status_text.empty()
                msg = f"导入完成：新增 {total_chunks} 个片段"
                if skipped:
                    msg += f"，跳过 {skipped} 个重复片段"
                st.success(msg)
                st.rerun()

    with col_right:
        st.markdown("### 📁 已入库文件")
        data_dir = config.data_dir
        if os.path.isdir(data_dir):
            files = sorted(
                [f for f in os.listdir(data_dir) if f.endswith((".pdf", ".txt", ".text"))],
                key=lambda x: os.path.getmtime(os.path.join(data_dir, x)),
                reverse=True,
            )
            if files:
                for f in files:
                    fpath = os.path.join(data_dir, f)
                    size_kb = os.path.getsize(fpath) / 1024
                    mtime = datetime.fromtimestamp(os.path.getmtime(fpath))
                    st.markdown(
                        f"- **{f}**  "
                        f"*({size_kb:.1f} KB, {mtime.strftime('%m-%d %H:%M')})*"
                    )
            else:
                st.info("暂无文件，请上传")
        else:
            st.warning("data 目录不存在")


# ============================================================
# 主入口
# ============================================================
def main():
    inject_css()
    init_session_state()
    config = get_config()

    # 首次加载时检测 IP 与位置
    if not st.session_state.location_ready:
        with st.spinner("🌐 正在获取您的位置信息…"):
            run_async(detect_location(config))
        st.rerun()

    # ---- 侧边导航 ----
    with st.sidebar:
        st.markdown("## 🧭 导航")
        page = st.radio(
            "切换页面",
            ["💬 智能客服", "📚 知识库管理"],
            label_visibility="collapsed",
        )
        st.divider()
        st.caption("智净灵境 v1.0")
        st.caption("Powered by LangChain + RAG + MCP")

    if "智能客服" in page:
        page_customer_service()
    else:
        page_knowledge_management()

    st.markdown("""
    <div class="footer">
        智净灵境 &copy; 2026 · 扫地/拖地机器人智能客服系统
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
