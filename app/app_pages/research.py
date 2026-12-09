"""Page 4：Deep Research 多专家并行尽调工作台（HITL 断点审纲 + Send 并行 + 反方 Critic + 报告导出）。"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st
from ui_client import (
    clean_markdown,
    normalize_api_base,
    resume_deep_research_api,
    start_deep_research_api,
)

st.set_page_config(
    page_title="深度尽调 · CompanyAgent",
    page_icon=":material/science:",
    layout="wide",
)

api_base = normalize_api_base(st.session_state.get("api_base"))

st.header("Deep Research 企业深度尽调工作台", icon=":material/science:")
st.caption(
    "采用 **LangGraph `interrupt()` 人在回路大纲确认 → `Send` API 多专家真并行取证 → 规则+LLM 反方风控矛盾审计** 架构，"
    "一键输出带嵌入式 ECharts 图表的自包含交互式 HTML / Markdown 成品商业尽调报告。"
)

# ------------------------------------------------------------------
# Stage 1：设定尽调主体、视角与年份，启动并挂起等待大纲审核
# ------------------------------------------------------------------
with st.container(border=True):
    st.subheader("第一步：设定尽调主体与分析视角", anchor=False)
    col1, col2, col3 = st.columns([2, 1.5, 1.5])
    with col1:
        comp_query = st.text_input(
            "目标 A 股上市公司（代码 / 简称 / 曾用名）",
            value=st.session_state.get("selected_stock_code", "300496"),
            placeholder="例如：300496、科大讯飞、同花顺、深发展A",
            key="dr_company_input",
        )
    with col2:
        perspective = st.segmented_control(
            "尽调视角",
            ["商务合作尽调", "投资尽调", "竞品对标尽调"],
            default="商务合作尽调",
            key="dr_perspective",
        ) or "商务合作尽调"
    with col3:
        year_range = st.slider(
            "核心分析区间",
            min_value=2016,
            max_value=2025,
            value=(2019, 2024),
            key="dr_year_range",
        )

    custom_focus = st.text_input(
        "额外尽调关注点（可选）",
        placeholder="例如：重点核查研发投入资本化风险、经营现金流与净利润背离情况…",
        key="dr_custom_focus",
    )

    mounted_docs = list(st.session_state.get("active_doc_ids") or [])
    if mounted_docs:
        st.badge(
            f"将自动纳入 {len(mounted_docs)} 份已挂载的可信隔离文档参与核验",
            icon=":material/verified_user:",
            color="blue",
        )

    if st.button(
        "生成尽调研究大纲（HITL 审核点）",
        icon=":material/fact_check:",
        type="primary",
        key="btn_dr_start",
    ):
        with st.spinner("正在解析企业画像并构建多专家尽调研究大纲…"):
            try:
                started = start_deep_research_api(
                    api_base,
                    company_query=comp_query.strip(),
                    perspective=perspective,
                    start_year=int(year_range[0]),
                    end_year=int(year_range[1]),
                    custom_focus=custom_focus.strip(),
                    active_doc_ids=mounted_docs,
                )
                st.session_state.dr_pending = started
                st.session_state.pop("dr_result", None)
            except Exception as exc:
                st.error(f"生成尽调大纲失败：{exc}", icon=":material/error:")


# ------------------------------------------------------------------
# Stage 2：Human-in-the-Loop（LangGraph interrupt() 断点审核与修改大纲）
# ------------------------------------------------------------------
pending: dict[str, Any] | None = st.session_state.get("dr_pending")
if pending and not st.session_state.get("dr_result"):
    prof = pending.get("company_profile") or {}
    outline = pending.get("outline") or []
    tid = pending["thread_id"]

    with st.container(border=True):
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            st.subheader(
                f"第二步：审核并微调尽调大纲 — {prof.get('short_name', '-')}（{prof.get('stock_code', '-')}）",
                anchor=False,
            )
            st.badge(f"HITL 已挂起 · {tid}", icon=":material/pause_circle:", color="orange")

        st.caption(
            "LangGraph 状态机已在 `human_review_gate` 节点通过原生 `interrupt()` 真实挂起。你可以勾选需要启用的并行专家、"
            "直接改写各专家调研重点，点击下方按钮后将通过 `Command(resume=...)` 无损恢复并并行扇出。"
        )

        edited_tasks: list[dict[str, Any]] = []
        for idx, t in enumerate(outline):
            with st.container(border=True):
                c_chk, c_txt = st.columns([1.2, 3.8])
                with c_chk:
                    enabled = st.checkbox(
                        t.get("title", t["expert_id"]),
                        value=bool(t.get("enabled", True)),
                        key=f"dr_en_{tid}_{idx}",
                    )
                    st.caption(f"专家角色：`{t['expert_id']}`")
                with c_txt:
                    fq = st.text_area(
                        f"{t.get('title', '')} 重点调研指令",
                        value=t.get("focus_question", ""),
                        height=76,
                        label_visibility="collapsed",
                        key=f"dr_fq_{tid}_{idx}",
                    )
                edited_tasks.append({**t, "enabled": enabled, "focus_question": fq.strip()})

        extra_instr = st.text_input(
            "补充全局尽调指令（可选，同步下发至全部专家与反方风控官）",
            placeholder="例如：结论中明确给出“建议合作 / 谨慎观望 / 不建议”三档评级及核心理由",
            key=f"dr_extra_{tid}",
        )

        if st.button(
            "确认大纲并并行启动多专家尽调",
            icon=":material/rocket_launch:",
            type="primary",
            key=f"btn_dr_resume_{tid}",
        ):
            with st.spinner("4 位领域专家正在并行取证推理，随后将由反方风控 Critic 交叉质证并合成报告（约 15–25 秒）…"):
                try:
                    done = resume_deep_research_api(
                        api_base,
                        thread_id=tid,
                        approved_tasks=edited_tasks,
                        custom_instructions=extra_instr.strip(),
                    )
                    st.session_state.dr_result = done
                    st.rerun()
                except Exception as exc:
                    st.error(f"并行尽调执行失败：{exc}", icon=":material/error:")


# ------------------------------------------------------------------
# Stage 3：成品尽调工作台（KPI + 反方矛盾卡片 + 双图 + 专家过程 + 一键导出）
# ------------------------------------------------------------------
result: dict[str, Any] | None = st.session_state.get("dr_result")
if result:
    prof = result.get("company_profile") or {}
    short_name = prof.get("short_name") or "目标企业"
    stock_code = prof.get("stock_code") or ""
    metrics = result.get("metrics_summary") or {}
    contradictions = result.get("contradictions") or []
    findings = result.get("expert_findings") or []
    final_md = clean_markdown(result.get("final_markdown") or "")
    final_html = result.get("final_html") or ""
    chart_data = result.get("chart_data") or {}
    fin_rows = chart_data.get("financial_rows") or []
    rec_yearly = chart_data.get("recruitment_yearly") or []

    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        st.subheader(f"{short_name}（{stock_code}）· {result.get('perspective', '')}成品报告", anchor=False)
        with st.container(horizontal=True, gap="small"):
            st.download_button(
                "导出交互式 HTML 报告（可打印 PDF）",
                data=final_html.encode("utf-8"),
                file_name=f"{short_name}_{stock_code}_deep_research.html",
                mime="text/html",
                icon=":material/html:",
                type="primary",
                on_click="ignore",
                key=f"dl_html_{result['thread_id']}",
            )
            st.download_button(
                "导出 Markdown",
                data=final_md.encode("utf-8"),
                file_name=f"{short_name}_{stock_code}_deep_research.md",
                mime="text/markdown",
                icon=":material/download:",
                type="secondary",
                on_click="ignore",
                key=f"dl_md_{result['thread_id']}",
            )

    # KPI 指标墙
    with st.grid(4):
        st.metric(
            "并行执行专家数",
            f"{metrics.get('experts_run', len(findings))} 位",
            delta="LangGraph Send 真并行",
            delta_color="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "并行阶段耗时 / 加速比",
            f"{metrics.get('parallel_wall_s', 0)} s",
            delta=f"累计 {metrics.get('sum_expert_s', 0)}s · {metrics.get('parallel_speedup', 1.0)}x 加速",
            delta_color="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "反方审计风险/矛盾信号",
            f"{len(contradictions)} 项",
            delta=f"确定性规则检出 {metrics.get('rule_contradiction_count', 0)} 项",
            delta_color="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "总消耗 Token / 溯源数",
            f"{metrics.get('total_tokens', 0):,}",
            delta=f"{metrics.get('citation_count', 0)} 类参考来源",
            delta_color="off",
            border=True,
            height="stretch",
        )

    # 反方风控与跨源矛盾审计卡片
    if contradictions:
        with st.container(border=True):
            st.markdown("**反方风控与跨源矛盾审计（Devil's Advocate Critic）**")
            if result.get("critic_summary"):
                st.caption(result["critic_summary"])
            sev_badge = {
                "high": ("高危风险", ":material/gpp_bad:", "red"),
                "medium": ("中度关注", ":material/warning:", "orange"),
                "low": ("提示观察", ":material/info:", "blue"),
            }
            for a in contradictions:
                b_txt, b_ico, b_col = sev_badge.get(a.get("severity", "medium"), ("关注", ":material/info:", "gray"))
                with st.container(border=True):
                    with st.container(horizontal=True, vertical_alignment="center"):
                        st.badge(b_txt, icon=b_ico, color=b_col)
                        st.markdown(f"**{a.get('title', '')}**")
                    st.markdown(
                        f"- **信号 A**：{a.get('signal_a', '-')}\n"
                        f"- **信号 B**：{a.get('signal_b', '-')}\n"
                        f"- **风控解读**：{a.get('interpretation', '-')}"
                    )

    # 双交互图表预览（与导出的 HTML 内嵌图表完全同源）
    if fin_rows or rec_yearly:
        c1, c2 = st.columns(2)
        with c1:
            with st.container(border=True):
                st.markdown("**核心财务成长趋势（亿元）**")
                if fin_rows:
                    df_f = pd.DataFrame(
                        [
                            {
                                "年份": str(r.get("report_year", "")),
                                "营业收入(亿元)": round(float(r["营业收入"]) / 1e8, 2) if r.get("营业收入") is not None else None,
                                "净利润(亿元)": round(float(r["净利润"]) / 1e8, 2) if r.get("净利润") is not None else None,
                            }
                            for r in fin_rows
                        ]
                    )
                    st.echarts_chart(
                        {
                            "tooltip": {"trigger": "axis"},
                            "legend": {"bottom": 0},
                            "grid": {"left": 46, "right": 20, "top": 20, "bottom": 36},
                            "dataset": {"source": df_f},
                            "xAxis": {"type": "category"},
                            "yAxis": {"type": "value", "name": "亿元"},
                            "series": [
                                {"type": "bar", "name": "营业收入(亿元)", "encode": {"x": "年份", "y": "营业收入(亿元)"}},
                                {"type": "bar", "name": "净利润(亿元)", "encode": {"x": "年份", "y": "净利润(亿元)"}},
                            ],
                        },
                        height=280,
                        alt=f"{short_name} 营业收入与净利润成长柱状图",
                    )
        with c2:
            with st.container(border=True):
                st.markdown("**研发人才招聘密度 vs 行业均值（%）**")
                if rec_yearly:
                    df_r = pd.DataFrame(
                        [
                            {
                                "年份": str(r.get("year", "")),
                                "企业研发占比(%)": r.get("rd_pct"),
                                "行业研发均值(%)": r.get("industry_rd_pct"),
                            }
                            for r in rec_yearly
                        ]
                    )
                    st.echarts_chart(
                        {
                            "tooltip": {"trigger": "axis"},
                            "legend": {"bottom": 0},
                            "grid": {"left": 46, "right": 20, "top": 20, "bottom": 36},
                            "dataset": {"source": df_r},
                            "xAxis": {"type": "category"},
                            "yAxis": {"type": "value", "name": "%", "max": 100},
                            "series": [
                                {"type": "line", "name": "企业研发占比(%)", "smooth": True, "encode": {"x": "年份", "y": "企业研发占比(%)"}},
                                {"type": "line", "name": "行业研发均值(%)", "lineStyle": {"type": "dashed"}, "encode": {"x": "年份", "y": "行业研发均值(%)"}},
                            ],
                        },
                        height=280,
                        alt=f"{short_name} 研发招聘占比与同行业均值对比折线图",
                    )

    # 分专家并行过程透明展示
    with st.expander(f"查看 {len(findings)} 位并行专家的原始结构化产出", icon=":material/groups:"):
        for f in findings:
            st.markdown(f"#### {f.get('expert_name', '')}（耗时 `{f.get('latency_ms', 0)} ms`）")
            st.markdown(f.get("summary", ""))
            for pt in f.get("findings") or []:
                st.markdown(f"- {pt}")

    # 完整尽调报告正文
    with st.container(border=True):
        st.markdown(final_md)
