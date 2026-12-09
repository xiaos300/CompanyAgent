"""Streamlit 前端公共 API 客户端、SSE 解析与数据缓存辅助模块（L2 业务级注释）。"""

from __future__ import annotations

import json
import os
from typing import Any, Iterator

import httpx
import streamlit as st

from company_agent.agent.markdown_utils import normalize_cjk_markdown

DEFAULT_API_BASE = os.getenv("COMPANY_AGENT_API_URL", "http://127.0.0.1:8000").rstrip("/")


def normalize_api_base(api_base: str | None) -> str:
    """规范化 FastAPI 后端地址：空值自动回退默认地址，缺少 http(s):// 协议头时自动补全 http://。"""
    raw = (api_base or "").strip()
    if not raw:
        return DEFAULT_API_BASE
    if not raw.startswith(("http://", "https://")):
        raw = f"http://{raw}"
    return raw.rstrip("/")


def _is_local_url(url: str) -> bool:
    return url.startswith(("http://127.0.0.1", "http://localhost", "http://[::1]"))

NODE_DISPLAY: dict[str, str] = {
    "understand_and_plan": "意图识别、领域护栏与多源规划",
    "guardrail_response": "领域边界护栏与能力引导",
    "execute_tools": "多源异构检索与数仓查询",
    "grade_and_verify": "CRAG 证据反思与安全沙箱计算",
    "rewrite_and_retry": "CRAG 证据不足，自动改写二次补查",
    "synthesize_report": "跨源一致性核验与报告合成",
}


def format_step_detail(node: str, trace: dict[str, Any]) -> str:
    """将 LangGraph 节点 Trace 格式化为简洁易读的中文步骤详情。"""
    lat = trace.get("latency_ms", 0)
    if node == "understand_and_plan":
        qtype = trace.get("query_type", "")
        if qtype == "out_of_domain":
            reason = trace.get("reasoning") or "请求超出 A 股企业智能分析与商业决策领域"
            return f"意图判定：**领域外越界请求（`out_of_domain`）** · 已短路拦截（耗时 `{lat} ms`）\n\n{reason}"
        if qtype == "capability_intro":
            reason = trace.get("reasoning") or "系统问候或功能范围咨询"
            return f"意图判定：**系统能力咨询（`capability_intro`）** · 免重工具快速响应（耗时 `{lat} ms`）\n\n{reason}"
        comps = ", ".join(trace.get("companies_found") or []) or "行业 / 全市场"
        tools = ", ".join(trace.get("active_tools") or []) or "直接回答"
        reason = trace.get("reasoning") or ""
        return f"识别主体：`{comps}` · 调度工具：`{tools}` · 耗时 `{lat} ms`\n\n{reason}".strip()
    if node == "guardrail_response":
        qtype = trace.get("query_type", "out_of_domain")
        tag = "越界拒答护栏" if qtype == "out_of_domain" else "系统能力引导"
        return f"触发确定性 **{tag}**（零外部工具调用、零通用大模型越界输出，耗时 `{lat} ms`）"
    if node == "execute_tools":
        executed = "、".join(trace.get("executed") or []) or "无外部工具调用"
        if trace.get("parallel_tools") and trace.get("sum_tool_ms"):
            return f"并行完成：{executed}（并行耗时 `{lat} ms` vs 累计工具耗时 `{trace['sum_tool_ms']} ms`）"
        return f"已完成：{executed}（耗时 `{lat} ms`）"
    if node == "grade_and_verify":
        if trace.get("fast_path"):
            return f"简单查找高置信度快通道放行（Cross-Encoder `{trace.get('top_ar_score', '-')}`，耗时 `{lat} ms`）"
        conf = trace.get("confidence", "-")
        calcs = trace.get("calcs_run", 0)
        suff = "充分" if trace.get("is_sufficient", True) else "不足（触发补查）"
        return f"证据判定：**{suff}**（置信度 `{conf}`）· 沙箱计算 `{calcs}` 项 · 耗时 `{lat} ms`"
    if node == "rewrite_and_retry":
        rq = trace.get("rewritten_query", "")
        added = trace.get("new_chunks_added", 0)
        return f"改写检索词：`{rq}` · 新增高质量证据 `{added}` 条 · 耗时 `{lat} ms`"
    if node == "synthesize_report":
        return f"完成跨源核验与引用标注（共 `{trace.get('answer_chars', 0)}` 字，耗时 `{lat} ms`）"
    return f"耗时 `{lat} ms`"


@st.cache_data(ttl=15, show_spinner=False)
def fetch_health(api_base: str) -> dict[str, Any] | None:
    """轻量探测后端在线状态（15 秒缓存，避免每次界面交互重复请求）。"""
    base = normalize_api_base(api_base)
    try:
        with httpx.Client(timeout=3.0, trust_env=not _is_local_url(base)) as client:
            r = client.get(f"{base}/health")
            r.raise_for_status()
            return r.json()
    except Exception:
        return None


@st.cache_data(ttl=120, show_spinner=False)
def search_companies(api_base: str, query: str, limit: int = 8) -> list[dict[str, Any]]:
    """调用 `/api/companies` 检索 A 股企业（支持代码/简称/全称/历史曾用名）。"""
    base = normalize_api_base(api_base)
    with httpx.Client(timeout=5.0, trust_env=not _is_local_url(base)) as client:
        r = client.get(
            f"{base}/api/companies",
            params={"q": query, "limit": limit},
        )
        r.raise_for_status()
        return r.json().get("companies", [])


@st.cache_data(ttl=300, show_spinner=False)
def fetch_company_panorama(
    api_base: str,
    stock_code: str,
    start_year: int = 2018,
    end_year: int = 2025,
) -> dict[str, Any]:
    """调用 `/api/company/{stock_code}/panorama` 获取企业多维全景数据（DuckDB 毫秒级）。"""
    base = normalize_api_base(api_base)
    with httpx.Client(timeout=15.0, trust_env=not _is_local_url(base)) as client:
        r = client.get(
            f"{base}/api/company/{stock_code}/panorama",
            params={"start_year": start_year, "end_year": end_year},
        )
        r.raise_for_status()
        return r.json()


def stream_agent_sse(
    api_base: str,
    question: str,
    history: list[dict[str, str]],
    max_retries: int = 1,
    chat_id: str | None = None,
    active_doc_ids: list[str] | None = None,
) -> Iterator[dict[str, Any]]:
    """消费 `/api/stream` SSE 事件流，逐条产出节点完成与 Token 增量事件。"""
    base = normalize_api_base(api_base)
    payload: dict[str, Any] = {
        "question": question,
        "history": history[-8:],
        "max_retries": max_retries,
    }
    if chat_id:
        payload["chat_id"] = chat_id
    if active_doc_ids:
        payload["active_doc_ids"] = list(active_doc_ids)
    with httpx.Client(
        timeout=httpx.Timeout(180.0, connect=10.0),
        trust_env=not _is_local_url(base),
    ) as client:
        with client.stream("POST", f"{base}/api/stream", json=payload) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line or not line.startswith("data: "):
                    continue
                yield json.loads(line[6:])


def list_persisted_chats(api_base: str, limit: int = 40) -> list[dict[str, Any]]:
    """从 FastAPI SQLite 存储拉取历史会话摘要列表（后端离线时静默降级返回空）。"""
    base = normalize_api_base(api_base)
    try:
        with httpx.Client(timeout=4.0, trust_env=not _is_local_url(base)) as client:
            r = client.get(f"{base}/api/chats", params={"limit": limit})
            r.raise_for_status()
            return r.json().get("conversations", [])
    except Exception:
        return []


def load_persisted_chat(api_base: str, chat_id: str) -> list[dict[str, Any]]:
    """从 FastAPI SQLite 加载指定会话的完整历史消息与证据元数据。"""
    base = normalize_api_base(api_base)
    try:
        with httpx.Client(timeout=6.0, trust_env=not _is_local_url(base)) as client:
            r = client.get(f"{base}/api/chats/{chat_id}")
            r.raise_for_status()
            return r.json().get("messages", [])
    except Exception:
        return []


def save_persisted_message(
    api_base: str,
    chat_id: str,
    msg: dict[str, Any],
    *,
    title: str | None = None,
) -> bool:
    """将单条用户/助手消息及证据元数据持久化到 SQLite（失败时静默降级不打断主体验）。"""
    base = normalize_api_base(api_base)
    meta = {k: v for k, v in msg.items() if k not in ("id", "role", "content", "feedback_rating")}
    payload = {
        "msg_id": msg["id"],
        "role": msg["role"],
        "content": msg.get("content", ""),
        "meta": meta,
        "title": title,
    }
    try:
        with httpx.Client(timeout=6.0, trust_env=not _is_local_url(base)) as client:
            r = client.post(f"{base}/api/chats/{chat_id}/messages", json=payload)
            r.raise_for_status()
            return True
    except Exception:
        return False


def delete_persisted_chat(api_base: str, chat_id: str) -> bool:
    """从 SQLite 彻底删除指定历史会话。"""
    base = normalize_api_base(api_base)
    try:
        with httpx.Client(timeout=4.0, trust_env=not _is_local_url(base)) as client:
            r = client.delete(f"{base}/api/chats/{chat_id}")
            r.raise_for_status()
            return True
    except Exception:
        return False


def submit_feedback(
    api_base: str,
    *,
    msg_id: str,
    chat_id: str,
    rating: int | None,
    question: str = "",
    answer_preview: str = "",
    query_type: str = "",
    sql_executed: str | None = None,
    latency_ms: float | None = None,
) -> bool:
    """将用户点赞/踩（1/0/None）写入 SQLite 反馈闭环库。"""
    base = normalize_api_base(api_base)
    payload = {
        "msg_id": msg_id,
        "chat_id": chat_id,
        "rating": rating,
        "question": question,
        "answer_preview": answer_preview,
        "query_type": query_type,
        "sql_executed": sql_executed,
        "latency_ms": latency_ms,
    }
    try:
        with httpx.Client(timeout=4.0, trust_env=not _is_local_url(base)) as client:
            r = client.post(f"{base}/api/feedback", json=payload)
            r.raise_for_status()
            fetch_observability_summary.clear()
            return True
    except Exception:
        return False


@st.cache_data(ttl=10, show_spinner=False)
def fetch_observability_summary(api_base: str) -> dict[str, Any] | None:
    """拉取系统可观测性汇总指标（查询量、并发工具耗时、OOD 拦截与用户满意度）。"""
    base = normalize_api_base(api_base)
    try:
        with httpx.Client(timeout=4.0, trust_env=not _is_local_url(base)) as client:
            r = client.get(f"{base}/api/observability/summary")
            r.raise_for_status()
            return r.json()
    except Exception:
        return None


def list_uploaded_documents(api_base: str, limit: int = 50) -> list[dict[str, Any]]:
    """拉取隔离文档库中全部已上传 PDF 及其财务对账与安全扫描状态。"""
    base = normalize_api_base(api_base)
    try:
        with httpx.Client(timeout=5.0, trust_env=not _is_local_url(base)) as client:
            r = client.get(f"{base}/api/documents", params={"limit": limit})
            r.raise_for_status()
            return r.json().get("documents", [])
    except Exception:
        return []


def upload_pdf_document(
    api_base: str,
    *,
    filename: str,
    content: bytes,
    stock_code: str = "",
    report_year: int | None = None,
    session_id: str = "default",
) -> dict[str, Any]:
    """上传 PDF 至后端安全解析、财务交叉对账并写入物理隔离的 `user_uploaded_docs` 向量库。"""
    base = normalize_api_base(api_base)
    data: dict[str, Any] = {"session_id": session_id}
    if stock_code.strip():
        data["stock_code"] = stock_code.strip()
    if report_year is not None:
        data["report_year"] = str(report_year)
    files = {"file": (filename, content, "application/pdf")}
    with httpx.Client(timeout=httpx.Timeout(180.0, connect=10.0), trust_env=not _is_local_url(base)) as client:
        r = client.post(f"{base}/api/documents/upload", data=data, files=files)
        r.raise_for_status()
        return r.json()


def delete_uploaded_document(api_base: str, doc_id: str) -> bool:
    """从 Milvus 隔离库与 SQLite 中彻底删除指定上传文档。"""
    base = normalize_api_base(api_base)
    try:
        with httpx.Client(timeout=10.0, trust_env=not _is_local_url(base)) as client:
            r = client.delete(f"{base}/api/documents/{doc_id}")
            r.raise_for_status()
            return bool(r.json().get("deleted"))
    except Exception:
        return False


def start_deep_research_api(
    api_base: str,
    *,
    company_query: str,
    perspective: str = "商务合作尽调",
    start_year: int = 2019,
    end_year: int = 2024,
    custom_focus: str = "",
    active_doc_ids: list[str] | None = None,
) -> dict[str, Any]:
    """调用 `/api/research/start` 生成大纲并在 LangGraph interrupt() 断点挂起。"""
    base = normalize_api_base(api_base)
    payload = {
        "company_query": company_query,
        "perspective": perspective,
        "start_year": start_year,
        "end_year": end_year,
        "custom_focus": custom_focus,
        "active_doc_ids": list(active_doc_ids or []),
    }
    with httpx.Client(timeout=httpx.Timeout(30.0, connect=10.0), trust_env=not _is_local_url(base)) as client:
        r = client.post(f"{base}/api/research/start", json=payload)
        r.raise_for_status()
        return r.json()


def resume_deep_research_api(
    api_base: str,
    *,
    thread_id: str,
    approved_tasks: list[dict[str, Any]],
    custom_instructions: str = "",
) -> dict[str, Any]:
    """调用 `/api/research/resume` 从 HITL 断点恢复，并行执行 4 专家 → 反方 Critic → 成品报告。"""
    base = normalize_api_base(api_base)
    payload = {
        "thread_id": thread_id,
        "approved_tasks": approved_tasks,
        "custom_instructions": custom_instructions,
    }
    with httpx.Client(timeout=httpx.Timeout(240.0, connect=10.0), trust_env=not _is_local_url(base)) as client:
        r = client.post(f"{base}/api/research/resume", json=payload)
        r.raise_for_status()
        return r.json()


def clean_markdown(text: str) -> str:
    """前端二次兜底修复中文 CommonMark 加粗边界。"""
    return normalize_cjk_markdown(text)


# ------------------------------------------------------------------
# CCv2 轻量复制图标组件（模块级单次注册，适配浅/深双主题，零 rerun 静默复制）
# ------------------------------------------------------------------
_COPY_BUTTON_HTML = """\
<button id="copy-btn" type="button" class="copy-btn" aria-label="复制回复内容" title="复制回复内容">
  <span id="copy-icon" class="icon-wrap" aria-hidden="true"></span>
  <span id="copy-label" class="label" aria-live="polite"></span>
</button>
"""

_COPY_BUTTON_CSS = """\
:host {
  display: inline-flex;
  align-items: center;
}
.copy-btn {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  height: 28px;
  padding: 0 6px;
  border: none;
  border-radius: var(--st-button-radius, 6px);
  background: transparent;
  color: var(--st-gray-color, #71717A);
  font-family: var(--st-font, inherit);
  font-size: 12px;
  line-height: 1;
  cursor: pointer;
  transition: background-color 0.15s ease, color 0.15s ease;
}
.copy-btn:hover {
  background: var(--st-secondary-background-color, rgba(128, 128, 128, 0.12));
  color: var(--st-text-color, #09090B);
}
.copy-btn:focus-visible {
  outline: 2px solid var(--st-primary-color, #2563EB);
  outline-offset: 1px;
}
.copy-btn.copied {
  color: var(--st-green-color, #16A34A);
}
.icon-wrap {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 18px;
  height: 18px;
}
.label:empty {
  display: none;
}
"""

_COPY_BUTTON_JS = """\
const COPY_SVG = `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path></svg>`;
const CHECK_SVG = `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"></polyline></svg>`;

const timers = new WeakMap();

async function writeClipboard(text) {
  if (navigator.clipboard && window.isSecureContext) {
    await navigator.clipboard.writeText(text);
    return;
  }
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.setAttribute("readonly", "");
  ta.style.position = "fixed";
  ta.style.opacity = "0";
  document.body.appendChild(ta);
  ta.select();
  document.execCommand("copy");
  document.body.removeChild(ta);
}

export default function (component) {
  const { data, parentElement } = component;
  const btn = parentElement.querySelector("#copy-btn");
  const iconEl = parentElement.querySelector("#copy-icon");
  const labelEl = parentElement.querySelector("#copy-label");
  if (!btn || !iconEl || !labelEl) return;

  if (!btn.classList.contains("copied")) {
    iconEl.innerHTML = COPY_SVG;
  }

  const textToCopy = (data && typeof data.text === "string") ? data.text : "";

  btn.onclick = async () => {
    try {
      await writeClipboard(textToCopy);
      btn.classList.add("copied");
      btn.setAttribute("aria-label", "已复制到剪贴板");
      btn.setAttribute("title", "已复制到剪贴板");
      iconEl.innerHTML = CHECK_SVG;
      labelEl.textContent = "已复制";

      const prevTimer = timers.get(parentElement);
      if (prevTimer) clearTimeout(prevTimer);
      const t = setTimeout(() => {
        btn.classList.remove("copied");
        btn.setAttribute("aria-label", "复制回复内容");
        btn.setAttribute("title", "复制回复内容");
        iconEl.innerHTML = COPY_SVG;
        labelEl.textContent = "";
      }, 1800);
      timers.set(parentElement, t);
    } catch (_err) {
      labelEl.textContent = "复制失败";
    }
  };

  return () => {
    const prevTimer = timers.get(parentElement);
    if (prevTimer) {
      clearTimeout(prevTimer);
      timers.delete(parentElement);
    }
  };
}
"""

_COPY_BUTTON_COMPONENT = st.components.v2.component(
    "company_agent_copy_button",
    html=_COPY_BUTTON_HTML,
    css=_COPY_BUTTON_CSS,
    js=_COPY_BUTTON_JS,
    isolate_styles=True,
)


def render_copy_button(text: str, *, key: str) -> None:
    """在助手回复底部渲染一键复制图标按钮（使用 CCv2，不触发页面重载）。"""
    _COPY_BUTTON_COMPONENT(
        key=key,
        data={"text": text},
        width="content",
        height="content",
    )

