"""CompanyAgent 多页应用主入口（遵循 Streamlit 1.68 `st.navigation` + `st.Page` 规范）。

启动命令：
    1. 启动 FastAPI 后端：HF_HUB_OFFLINE=1 uv run uvicorn company_agent.api.server:app --host 0.0.0.0 --port 8000
    2. 启动前端工作台：uv run streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import uuid

import streamlit as st
from ui_client import DEFAULT_API_BASE

# 全局共享会话状态仅在入口初始化一次（若为空字符串自动自愈回退默认值）
if not (st.session_state.get("api_base") or "").strip():
    st.session_state.api_base = DEFAULT_API_BASE
if "max_retries" not in st.session_state:
    st.session_state.max_retries = 1
if "chats" not in st.session_state:
    initial_chat_id = uuid.uuid4().hex
    st.session_state.chats = {initial_chat_id: []}
    st.session_state.chat_id = initial_chat_id
if "selected_stock_code" not in st.session_state:
    st.session_state.selected_stock_code = "300496"

chat_page = st.Page(
    "app_pages/chat.py",
    title="智能决策对话",
    icon=":material/chat:",
    url_path="chat",
    default=True,
    help=(
        "多轮连续对话的企业智能分析助手：支持实体指代消解、LangGraph 思考链时间轴、"
        "949列财务SQL与AST沙箱计算、Token级流式输出与来源溯源。"
    ),
)
panorama_page = st.Page(
    "app_pages/panorama.py",
    title="企业全景看板",
    icon=":material/monitoring:",
    url_path="panorama",
    help=(
        "零LLM成本毫秒级浏览全A股5,979家上市公司的财务趋势、研发与AI招聘对标、"
        "总部办公空间布局，并支持一键跳转对话深挖。"
    ),
)

page = st.navigation([chat_page, panorama_page], position="top")
page.run()
