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
if "active_doc_ids" not in st.session_state:
    st.session_state.active_doc_ids = []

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
documents_page = st.Page(
    "app_pages/documents.py",
    title="可信文档库",
    icon=":material/verified_user:",
    url_path="documents",
    help=(
        "上传任意企业年报或券商研报 PDF：自动执行表格感知与货币单位继承解析、"
        "949列权威财务面板交叉对账防篡改、间接提示词注入拦截与物理隔离向量入库。"
    ),
)
research_page = st.Page(
    "app_pages/research.py",
    title="深度尽调",
    icon=":material/science:",
    url_path="research",
    help=(
        "Deep Research 多专家并行尽调工作台：LangGraph interrupt() 大纲审核、"
        "Send API 4专家并行取证、反方风控矛盾审计与自包含交互式 HTML/Markdown 成品报告导出。"
    ),
)

page = st.navigation([chat_page, panorama_page, documents_page, research_page], position="top")
page.run()
