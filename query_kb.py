from retriever.retriever import run_retrieval, run_generation, generation_only_llm
import streamlit as st
import uuid
import time

# 页面配置
st.set_page_config(
    page_title="企业 RAG 知识库",
    page_icon="🤖",
    layout="wide"
)


# 工具函数
def new_session():
    return {
        "id": str(uuid.uuid4())[:8],
        "title": "新对话",
        "messages": [],
        "filters": {
            "module": None,
            "severity": None
        }
    }

# Session State 初始化
if "sessions" not in st.session_state:
    s = new_session()
    st.session_state.sessions = {s["id"]: s}
    st.session_state.current_session = s["id"]

if "show_sources" not in st.session_state:
    st.session_state.show_sources = False

# 当前会话
session = st.session_state.sessions[
    st.session_state.current_session
]


# Sidebar
with st.sidebar:
    st.markdown("## 🤖 企业 RAG")
    st.caption("结构化问题知识库")

    # 新建对话
    if st.button("➕ 新建对话", use_container_width=True):
        s = new_session()
        st.session_state.sessions[s["id"]] = s
        st.session_state.current_session = s["id"]
        st.rerun()

    st.divider()

    # 会话列表
    st.markdown("### 💬 历史对话")
    for sid, s in st.session_state.sessions.items():
        label = s["title"]
        if sid == st.session_state.current_session:
            label = "👉 " + label

        if st.button(label, key=f"session_{sid}", use_container_width=True):
            st.session_state.current_session = sid
            st.rerun()

    st.divider()

# =============================
# 主聊天区
# =============================
st.markdown(
    """
    <style>
    .chat-container {
        max-width: 900px;
        margin: auto;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown('<div class="chat-container">', unsafe_allow_html=True)

col_t, _ = st.columns([0.3, 0.7])
with col_t:
    use_rag = st.toggle("🔍 启用知识库检索", value=True, help="开启后模型将参考企业知识库回答")

st.caption(f"当前模式：{'📚 RAG 知识库' if use_rag else '🧠 纯大模型'}")
st.divider()

# 渲染历史消息
for msg in session["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# 输入框
prompt = st.chat_input("请输入你的问题，例如：夜间雨天感知模块常见问题")

def render_source(doc, idx):
    """
    将一个 Document 渲染为结构化引用块
    """
    meta = doc.metadata or {}
    source_name = meta.get("source", '未知文档')
    full_url = f"./data/{source_name}"
    st.markdown(
        f"""
        <div style="display:flex; align-items:baseline; gap:8px;">
            <span style="font-size:1.2rem; font-weight:600;">
                📌 引用 {idx}
            </span>
            <a href="{full_url}" target="_blank" style="
                font-size:0.85rem; 
                color:#4A90E2; 
                text-decoration: none;
                border-bottom: 1px dashed #4A90E2;
            " title="点击预览原始文档">
                {source_name} 📄
            </a>
        </div>
        """,
        unsafe_allow_html=True
    )
    with st.expander("查看原始记录内容"):
        st.text(doc.page_content)


def render_live_status(placeholder, stage, t_ret=0, t_gen=0, model="..."):
    """
    placeholder: st.empty() 对象
    stage: 当前阶段 ('start', 'retrieved', 'finished')
    """
    # 样式定义
    base_style = """
        display: flex; gap: 15px; font-size: 0.8rem; color: #666; 
        background-color: #f0f2f6; padding: 8px 12px; border-radius: 8px; margin-top: 10px; align-items: center;
    """

    # 根据阶段生成 HTML
    if stage == 'start':
        html = f"""
        <div style="{base_style}">
            <span>🚀 <b>System:</b> 启动中...</span>
            <span style="color: #ccc;">|</span>
            <span>🕒 正在检索...</span>
        </div>
        """
    elif stage == 'retrieved':
        html = f"""
        <div style="{base_style}">
            <span>🔍 <b>Retriever:</b> {t_ret:.2f}s</span>
            <span style="color: #ccc;">|</span>
            <span>🧠 <b>Model:</b> 正在生成...</span>
            <span>(⏳ waiting)</span>
        </div>
        """
    elif stage == 'finished':
        total = t_ret + t_gen
        html = f"""
        <div style="{base_style}">
            <span title="模型">🧠 <b>Model:</b> {model}</span>
            <span style="color: #ccc;">|</span>
            <span title="检索耗时">🔍 <b>Retriever:</b> {t_ret:.2f}s</span>
            <span title="生成耗时">⚡ <b>Generator:</b> {t_gen:.2f}s</span>
            <span style="color: #ccc;">|</span>
            <span title="总耗时">⏱️ <b>Total:</b> {total:.2f}s</span>
        </div>
        """

    placeholder.markdown(html, unsafe_allow_html=True)


if prompt:
    # 用户消息
    session["messages"].append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    # Assistant 消息
    with st.chat_message("assistant"):
        answer_placeholder = st.empty()
        status_placeholder = st.empty()
        try:
            render_live_status(status_placeholder, 'start')
            if use_rag:
                ret_result = run_retrieval(prompt)
                docs = ret_result["docs"]
                t_ret = ret_result["time"]
            else:
                ret_result = ''
                docs = ''
                t_ret = 0

            # 更新状态栏：显示检索耗时，提示正在生成
            render_live_status(status_placeholder, 'retrieved', t_ret=t_ret)

            # ========== 阶段 2: 生成 (流式) ==========
            full_response = ""
            t_gen_start = time.perf_counter()

            # 获取生成器
            if use_rag:
                stream = run_generation(prompt, docs)
            else:
                stream = generation_only_llm(prompt)

            # 流式循环
            for chunk in stream:
                full_response += chunk
                answer_placeholder.markdown(full_response + "▌")

                # 计算当前已经消耗的时间
                current_gen_time = time.perf_counter() - t_gen_start

                # 刷新底部状态栏，让时间动起来
                render_live_status(
                    status_placeholder,
                    'retrieved',  # 保持在这个阶段状态
                    t_ret=t_ret,
                    t_gen=current_gen_time  # 传入动态时间
                )

            # 循环结束，记录最终时间
            t_gen_final = time.perf_counter() - t_gen_start

            # 移除光标，显示最终完整文本
            answer_placeholder.markdown(full_response)

            # 显示引用
            if docs:
                with st.expander(f"📚 引用来源（共 {len(docs)} 条）"):
                    for i, doc in enumerate(docs, 1):
                        render_source(doc, i)

            render_live_status(
                status_placeholder,
                'finished',
                t_ret=t_ret,
                t_gen=t_gen_final,
                model="gpt-5.1"
            )

            # ========== 存入历史 ==========
            session["messages"].append({
                "role": "assistant",
                "content": full_response,
                "sources": [{"page_content": d.page_content, "metadata": d.metadata} for d in docs],
                "meta": {
                    "model": "gpt-5.1",
                    "retrieval_time": t_ret,
                    "generation_time": t_gen_final,
                    "total_time": t_ret + t_gen_final
                }
            })

        except Exception as e:
            st.error(f"处理出错: {e}")

    # 自动生成会话标题
    if len(session["messages"]) == 2:
        session["title"] = prompt[:18] + "..."

st.markdown('</div>', unsafe_allow_html=True)
