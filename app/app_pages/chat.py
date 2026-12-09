"""Page 1：多轮连续对话企业智能分析工作台（Streamlit 1.68 现代 Chat UI）。"""

from __future__ import annotations

import time
import uuid
from typing import Any

import httpx
import pandas as pd
import streamlit as st
from chatbi_explorer import render_chatbi_explorer
from company_agent.agent.markdown_utils import build_numbered_sources, format_human_citation
from ui_client import (
    NODE_DISPLAY,
    clean_markdown,
    delete_persisted_chat,
    fetch_health,
    fetch_observability_summary,
    format_step_detail,
    list_persisted_chats,
    load_persisted_chat,
    render_copy_button,
    save_persisted_message,
    stream_agent_sse,
    submit_feedback,
)

st.set_page_config(
    page_title="智能决策对话 · CompanyAgent",
    page_icon=":material/query_stats:",
    layout="centered",
)

STARTER_SUGGESTIONS: dict[str, str] = {
    ":blue[:material/analytics:] 全面评估中科创达创新扩张质量与营收CAGR": (
        "请结合商业分析方法论、2019年年报业务披露、2019-2024年财务表现（营收/净利润/研发费用/ROE）、"
        "研发与AI人才招聘趋势以及空间区域布局，全面评估中科创达（300496）的创新扩张质量，"
        "精确计算2019至2024年营业收入复合年均增长率(CAGR)，并给出面向商务合作方的决策建议。"
    ),
    ":green[:material/compare_arrows:] 对比中科创达与同花顺研发招聘与薪酬": (
        "对比中科创达（300496）与同花顺（300033）在2019年至2024年的研发招聘占比、有效平均月薪以及营业收入增长表现。"
    ),
    ":orange[:material/location_on:] 查广东省注册与办公分离最远的Top5企业": (
        "找出广东省内注册地与办公地分离距离最远的前5家上市公司，列出简称、城市、行业和距离公里数，并分析成因。"
    ),
    ":violet[:material/description:] 查江化微2019年报前五大客户集中度": (
        "根据江化微（603078）2019年年报，报告期内公司前五名客户合计销售额是多少万元？占年度销售总额的比例是多少？是否存在关联方依赖？"
    ),
}

chats: dict[str, list[dict[str, Any]]] = st.session_state.chats
chat_titles: dict[str, str] = st.session_state.setdefault("chat_titles", {})
open_id: str = st.session_state.chat_id

# 首次进入浏览器会话时，从后端 SQLite 恢复历史对话列表（刷新页面 / 重启服务不丢会话）
if not st.session_state.get("chats_hydrated"):
    st.session_state.chats_hydrated = True
    saved_convs = list_persisted_chats(st.session_state.get("api_base", ""))
    for conv in reversed(saved_convs):
        cid = conv["chat_id"]
        if cid not in chats:
            # 惰性加载：先登记标题占位，点开对应会话时再按需拉取全量消息
            chats[cid] = []
            chat_titles[cid] = conv.get("title") or "历史对话"

if open_id not in chats:
    open_id = uuid.uuid4().hex
    chats[open_id] = []
    st.session_state.chat_id = open_id

# 若当前打开的是惰性加载的历史会话，按需拉取其完整消息并还原历史点赞状态
if not chats[open_id] and open_id in chat_titles:
    loaded_msgs = load_persisted_chat(st.session_state.get("api_base", ""), open_id)
    if loaded_msgs:
        chats[open_id] = loaded_msgs
        for m in loaded_msgs:
            if "feedback_rating" in m and f"feedback_{m['id']}" not in st.session_state:
                st.session_state[f"feedback_{m['id']}"] = m["feedback_rating"]

messages: list[dict[str, Any]] = chats[open_id]


def open_chat(target_id: str) -> None:
    st.session_state.chat_id = target_id


def start_new_chat() -> None:
    # 当前对话已有内容时才新建，避免堆积空会话
    cur_id = st.session_state.chat_id
    if chats.get(cur_id) or cur_id in chat_titles:
        new_id = uuid.uuid4().hex
        chats[new_id] = []
        st.session_state.chat_id = new_id


def delete_chat(target_id: str) -> None:
    """删除指定历史对话（同步清理内存与 SQLite）；若删的是当前会话则自动切换。"""
    chats.pop(target_id, None)
    chat_titles.pop(target_id, None)
    delete_persisted_chat(st.session_state.get("api_base", ""), target_id)
    if st.session_state.chat_id == target_id:
        non_empty = [
            cid for cid, msgs in reversed(list(chats.items())) if msgs or cid in chat_titles
        ]
        if non_empty:
            st.session_state.chat_id = non_empty[0]
        else:
            new_id = uuid.uuid4().hex
            chats[new_id] = []
            st.session_state.chat_id = new_id


def _on_feedback_change(msg_id: str, chat_id: str, question: str) -> None:
    """将点赞/踩实时落库 SQLite 形成 LLMOps 反馈闭环。"""
    rating = st.session_state.get(f"feedback_{msg_id}")
    target_msg = next((m for m in chats.get(chat_id, []) if m.get("id") == msg_id), None)
    ok = submit_feedback(
        st.session_state.get("api_base", ""),
        msg_id=msg_id,
        chat_id=chat_id,
        rating=rating,
        question=question,
        answer_preview=(target_msg.get("content", "")[:300] if target_msg else ""),
        query_type=(target_msg.get("query_type", "") if target_msg else ""),
        sql_executed=(target_msg.get("sql_executed") if target_msg else None),
        latency_ms=(round(float(target_msg.get("seconds", 0.0)) * 1000.0, 1) if target_msg else None),
    )
    if ok and rating is not None:
        st.toast(
            "感谢点赞，已记录优质样例。" if rating == 1 else "已记录待优化 Bad Case，将用于后续迭代。",
            icon=":material/thumb_up:" if rating == 1 else ":material/flag:",
        )


def trigger_retry() -> None:
    st.session_state.chat_retry = True


def _render_evidence_details(msg: dict[str, Any]) -> None:
    """按需折叠展示 SQL 查询表、AST 沙箱计算明细与可溯源 Citation 清单。"""
    sql = msg.get("sql_executed")
    sql_rows = msg.get("sql_rows") or []
    calcs = msg.get("calc_results") or []
    citations = msg.get("citations") or []

    if not any((sql, calcs, citations, sql_rows)):
        return

    # 若返回多行结构化数据，优先挂载零 LLM 消耗的 ChatBI 全量交互筛选工作台
    if len(sql_rows) >= 2:
        render_chatbi_explorer(msg["id"], sql_rows)

    companies = msg.get("resolved_companies") or []
    numbered = build_numbered_sources(citations, companies) if citations else []

    with st.container(horizontal=True):
        if sql:
            st.badge("DuckDB SQL", icon=":material/database:", color="blue")
        if calcs:
            st.badge(f"沙箱计算 {len(calcs)} 项", icon=":material/calculate:", color="green")
        if numbered:
            st.badge(f"来源 {len(numbered)} 类", icon=":material/bookmark:", color="gray")

    if sql:
        with st.expander("查看执行的只读 DuckDB SQL 与返回数据", icon=":material/database:"):
            st.code(sql, language="sql")
            if sql_rows:
                df_sql = pd.DataFrame(sql_rows)
                st.dataframe(
                    df_sql,
                    width="stretch",
                    hide_index=True,
                    alt=f"DuckDB SQL 查询结果表，共 {len(df_sql)} 行",
                )

    if calcs:
        with st.expander("查看 Python AST 安全计算沙箱明细", icon=":material/calculate:"):
            calc_df = pd.DataFrame(
                [
                    {
                        "计算项": c.get("label", "-"),
                        "公式表达式": c.get("expression", "-"),
                        "结果": c.get("formatted", str(c.get("value", "-"))),
                        "状态": "通过" if c.get("success") else f"失败: {c.get('error', '')}",
                    }
                    for c in calcs
                ]
            )
            st.dataframe(
                calc_df,
                width="stretch",
                hide_index=True,
                alt=f"Python 安全沙箱确定性计算结果，共 {len(calc_df)} 项",
            )

    if numbered:
        code_to_name = {
            str(c.get("stock_code", "")): str(c.get("short_name", ""))
            for c in companies
            if c.get("stock_code") and c.get("short_name")
        }
        with st.expander(f"查看全部来源溯源（{len(numbered)} 类核心来源）", icon=":material/bookmark:"):
            for item in numbered:
                st.markdown(f"- **{item['ref']}** {item['label']}")
            # 若存在原始技术明细（如具体沙箱公式/表名），折入二级小字方便技术复核
            raw_clean = [format_human_citation(c, code_to_name, collapse_sandbox=False) for c in citations]
            if len(raw_clean) > len(numbered):
                st.caption("技术审计明细：" + " · ".join(raw_clean))


# ------------------------------------------------------------------
# 侧边栏：新建对话、历史会话列表、折叠系统设置（保持主界面极致清爽）
# ------------------------------------------------------------------
with st.sidebar:
    st.button(
        "新建对话",
        icon=":material/edit_square:",
        width="stretch",
        on_click=start_new_chat,
        key="btn_new_chat",
    )

    non_empty_chats = [
        (cid, msgs) for cid, msgs in reversed(list(chats.items())) if msgs or cid in chat_titles
    ]
    if non_empty_chats:
        with st.container(gap="xsmall"):
            st.caption("最近对话（已持久化）")
            with st.container(gap=None):
                for cid, msgs in non_empty_chats:
                    first_q = (
                        msgs[0]["content"].replace("\n", " ").strip()
                        if msgs
                        else chat_titles.get(cid, "历史对话")
                    )
                    short_title = first_q[:16] + ("…" if len(first_q) > 16 else "")
                    is_active = cid == open_id
                    label = f"**{short_title}**" if is_active else short_title
                    with st.container(
                        horizontal=True,
                        horizontal_alignment="distribute",
                        vertical_alignment="center",
                        gap="xsmall",
                    ):
                        # 不设 width="stretch"，避免 tertiary 按钮把短标题居中漂浮，保持自然左对齐
                        st.button(
                            label,
                            icon=":material/chat:" if is_active else ":material/chat_bubble_outline:",
                            type="tertiary",
                            wrap=False,
                            help=first_q[:120],
                            key=f"chat_nav_{cid}",
                            on_click=open_chat,
                            args=(cid,),
                        )
                        st.button(
                            "",
                            icon=":material/delete_outline:",
                            type="tertiary",
                            help="删除该对话",
                            key=f"chat_del_{cid}",
                            on_click=delete_chat,
                            args=(cid,),
                        )

    mounted_docs: list[str] = list(st.session_state.get("active_doc_ids") or [])
    if mounted_docs:
        st.space("small")
        with st.container(border=True):
            st.caption(f"已挂载隔离上传文档（{len(mounted_docs)} 份）")
            if st.button(
                "清空挂载文档",
                icon=":material/link_off:",
                type="tertiary",
                key="btn_clear_mounted_docs",
            ):
                st.session_state.active_doc_ids = []
                st.rerun()

    st.space("small")
    with st.expander("连接与推理设置", icon=":material/tune:"):
        st.text_input(
            "FastAPI 后端地址",
            key="api_base",
            persist_state="session",
            help="默认 http://127.0.0.1:8000（未填协议头时自动补全 http://）",
        )
        st.slider(
            "CRAG 证据反思最大重试次数",
            min_value=0,
            max_value=2,
            key="max_retries",
            persist_state="session",
        )
        health = fetch_health(st.session_state.get("api_base", ""))
        if health:
            st.badge(
                f"在线 · {health.get('llm_provider', 'deepseek')} · Milvus {health.get('milvus_mode', 'lite')}",
                icon=":material/check_circle:",
                color="green",
            )
        else:
            st.badge("后端未连接", icon=":material/error:", color="red")
            st.caption("请先运行 `HF_HUB_OFFLINE=1 uv run uvicorn company_agent.api.server:app --port 8000`")

    obs_exp = st.expander("运行监控与反馈闭环", icon=":material/monitoring:", on_change="rerun")
    if obs_exp.open:
        with obs_exp:
            obs = fetch_observability_summary(st.session_state.get("api_base", ""))
            if obs:
                fb = obs.get("feedback") or {}
                sat = fb.get("satisfaction_pct")
                st.caption(
                    f"累计会话 `{obs.get('conversations_count', 0)}` · 累计查询 `{obs.get('total_queries', 0)}` 次\n\n"
                    f"平均端到端耗时：`{obs.get('avg_latency_ms', 0.0)} ms`\n\n"
                    + (
                        f"并发工具平均耗时：`{obs['avg_parallel_tool_ms']} ms`\n\n"
                        if obs.get("avg_parallel_tool_ms") is not None
                        else ""
                    )
                    + f"越界护栏拦截：`{obs.get('ood_blocked_count', 0)}` 次 · CRAG 补查：`{obs.get('crag_retry_queries', 0)}` 次\n\n"
                    + f"用户反馈：👍 `{fb.get('thumbs_up', 0)}` / 👎 `{fb.get('thumbs_down', 0)}`"
                    + (f"（满意度 **{sat}%**）" if sat is not None else "")
                )
                if bad_cases := obs.get("recent_bad_cases"):
                    st.caption("近期待优化 Bad Cases：")
                    for bc in bad_cases[:3]:
                        st.caption(f"- {bc.get('question', '')[:28]}…")
            else:
                st.caption("暂无监控数据（后端未连接）。")


# ------------------------------------------------------------------
# 底部固定区：上下文快捷追问胶囊 + 支持中断停止的 chat_input
# ------------------------------------------------------------------
followup_slot = st.bottom.empty()
prompt = st.chat_input(
    "输入企业智能分析或追问，例如：对比中科创达与同花顺近5年研发投入…",
    submit_mode="stop",
    key="main_chat_input",
)

# 接收来自“企业全景看板”页面一键跳转带入的分析问题
if not prompt and st.session_state.get("pending_chat_prompt"):
    prompt = st.session_state.pop("pending_chat_prompt")

# 中断恢复检测：如果上一轮用户点了 Stop 导致末尾只有用户消息，提供重试入口
stopped = bool(messages) and messages[-1]["role"] == "user"
retrying = not prompt and stopped and st.session_state.pop("chat_retry", False)
if retrying:
    prompt = messages[-1]["content"]

# 仅在最新消息为助手回复且当前未提交新问题时，于输入框上方展示 3 个追问建议
last_followups = (
    messages[-1].get("followups", {})
    if (messages and messages[-1]["role"] == "assistant")
    else {}
)
if not prompt and last_followups:
    f_key = f"followup_{messages[-1]['id']}"
    picked = st.session_state.get(f_key)
    if picked and picked in last_followups:
        prompt = last_followups[picked]
    else:
        with followup_slot.container():
            st.pills(
                "继续追问",
                list(last_followups.keys()),
                label_visibility="collapsed",
                wrap=False,
                key=f_key,
            )


# ------------------------------------------------------------------
# 主画布：空会话欢迎页 OR 多轮历史对话回放
# ------------------------------------------------------------------
if not messages and not prompt:
    st.space("medium")
    st.header("CompanyAgent 企业智能决策助手", icon=":material/query_stats:")
    st.caption(
        "融合 A 股 20 份年报长文本、949 列多年财务面板、900 万条招聘大数据、企业空间经纬度与经管方法论知识库，"
        "支持多轮上下文追问、949 列自动 SQL 纠错与可溯源商业决策分析。"
    )
    suggestions_slot = st.empty()
    selected_starter = suggestions_slot.pills(
        "快速体验典型分析场景",
        list(STARTER_SUGGESTIONS.keys()),
        label_visibility="collapsed",
        key=f"starter_{open_id}",
    )
    if selected_starter:
        prompt = STARTER_SUGGESTIONS[selected_starter]
        suggestions_slot.empty()
else:
    for idx, msg in enumerate(messages):
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                # 历史消息折叠回放思考步骤，绝不重新触发工具
                if steps := msg.get("steps"):
                    sec = msg.get("seconds", 0.0)
                    status_title = msg.get("status_label") or f"已完成多源推理（耗时 {sec:.1f} 秒）"
                    with st.status(status_title, type="compact", state="complete"):
                        for step in steps:
                            with st.status(step["label"], type="step", state="complete"):
                                st.markdown(step["detail"])
                clean_text = clean_markdown(msg["content"])
                st.markdown(clean_text)
                _render_evidence_details(msg)
                prev_q = messages[idx - 1]["content"] if idx > 0 and messages[idx - 1]["role"] == "user" else ""
                with st.container(horizontal=True, vertical_alignment="center", gap="small"):
                    st.feedback(
                        "thumbs",
                        key=f"feedback_{msg['id']}",
                        persist_state="session",
                        on_change=_on_feedback_change,
                        args=(msg["id"], open_id, prev_q),
                    )
                    render_copy_button(clean_text, key=f"copy_{msg['id']}")
            else:
                st.markdown(msg["content"])

    if not prompt and stopped:
        with st.chat_message("assistant"):
            st.caption("本次推理已被手动中断。")
            st.button(
                "重新生成",
                icon=":material/refresh:",
                type="tertiary",
                on_click=trigger_retry,
                key=f"retry_{open_id}",
            )


# ------------------------------------------------------------------
# 执行新一轮多源 Agentic RAG 推理（实时步骤时间轴 + 真 Token 流式输出）
# ------------------------------------------------------------------
if prompt:
    # 将当前对话置顶到最近对话列表最前
    chats[open_id] = chats.pop(open_id)

    # 在追加当前问题前先截取历史上下文传给后端
    history_payload = [
        {"role": m["role"], "content": m["content"]}
        for m in messages[-8:]
        if m.get("content")
    ]

    if not retrying:
        user_msg = {"id": uuid.uuid4().hex, "role": "user", "content": prompt}
        messages.append(user_msg)
        chat_titles.setdefault(open_id, prompt.replace("\n", " ").strip()[:60])
        save_persisted_message(
            st.session_state.get("api_base", ""),
            open_id,
            user_msg,
            title=chat_titles[open_id],
        )
        with st.chat_message("user"):
            st.markdown(prompt)

    with st.chat_message("assistant"):
        t_start = time.perf_counter()
        collected_steps: list[dict[str, str]] = []
        final_answer = ""
        raw_stream_buf: list[str] = []
        final_meta: dict[str, Any] = {}

        thinking = st.status(":shimmer[正在规划与调度多源证据...]", type="compact", state="running")
        answer_slot = st.empty()

        try:
            for evt in stream_agent_sse(
                st.session_state.api_base,
                prompt,
                history=history_payload,
                max_retries=int(st.session_state.max_retries),
                chat_id=open_id,
                active_doc_ids=list(st.session_state.get("active_doc_ids") or []),
            ):
                etype = evt.get("event")
                if etype == "node_complete":
                    node = evt.get("node", "")
                    tr = evt.get("trace") or {}
                    label = NODE_DISPLAY.get(node, node)
                    detail = format_step_detail(node, tr)
                    collected_steps.append({"label": label, "detail": detail})
                    # 必须在已打开的 compact thinking 容器上直接追加 step，避免重复 with 导致提前闭合
                    step_box = thinking.status(label, type="step", state="complete")
                    step_box.markdown(detail)

                    if evt.get("final_answer") is not None:
                        final_answer = clean_markdown(evt["final_answer"])
                        final_meta = {
                            "query_type": evt.get("query_type", "deep_decision"),
                            "resolved_companies": evt.get("resolved_companies") or [],
                            "citations": evt.get("citations") or [],
                            "sql_executed": evt.get("sql_executed"),
                            "sql_rows": evt.get("sql_rows") or [],
                            "calc_results": evt.get("calc_results") or [],
                            "followups": evt.get("followups") or {},
                        }
                elif etype == "token":
                    delta = evt.get("delta", "")
                    if delta:
                        raw_stream_buf.append(delta)
                        # 流式期间实时清洗中文加粗并附带打字机光标
                        answer_slot.markdown(clean_markdown("".join(raw_stream_buf)) + " ▍")
                elif etype == "error":
                    thinking.update(label="多源推理失败", state="error")
                    st.error(f"后端执行出错：{evt.get('message', '未知错误')}", icon=":material/error:")
                    st.stop()

            elapsed_sec = round(time.perf_counter() - t_start, 1)
            qtype = final_meta.get("query_type", "deep_decision")
            if qtype == "out_of_domain":
                status_label = f"已触发领域边界护栏（耗时 {elapsed_sec:.1f} 秒）"
            elif qtype == "capability_intro":
                status_label = f"已完成系统能力说明（耗时 {elapsed_sec:.1f} 秒）"
            else:
                status_label = f"已完成多源推理（耗时 {elapsed_sec:.1f} 秒）"
            thinking.update(label=status_label, state="complete")

            if not final_answer:
                final_answer = clean_markdown("".join(raw_stream_buf))
            answer_slot.markdown(final_answer)

            assistant_msg: dict[str, Any] = {
                "id": uuid.uuid4().hex,
                "role": "assistant",
                "content": final_answer,
                "steps": collected_steps,
                "seconds": elapsed_sec,
                "status_label": status_label,
                **final_meta,
            }
            messages.append(assistant_msg)
            save_persisted_message(
                st.session_state.get("api_base", ""),
                open_id,
                assistant_msg,
                title=chat_titles.get(open_id),
            )
            fetch_observability_summary.clear()
            st.rerun()

        except httpx.ConnectError:
            thinking.update(label="无法连接后端服务", state="error")
            st.error(
                f"无法连接到 FastAPI 后端（`{st.session_state.api_base}`）。"
                "请先启动后端：`HF_HUB_OFFLINE=1 uv run uvicorn company_agent.api.server:app --port 8000`",
                icon=":material/error:",
            )
        except Exception as exc:
            thinking.update(label="请求异常", state="error")
            st.error(f"执行异常：{exc}", icon=":material/error:")
