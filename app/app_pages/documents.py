"""Page 3：可信动态文档库（BYOD 安全上传、跨源财务自动对账防篡改与反提示词注入沙箱）。"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st
from ui_client import (
    delete_uploaded_document,
    list_uploaded_documents,
    normalize_api_base,
    upload_pdf_document,
)

st.set_page_config(
    page_title="可信文档库 · CompanyAgent",
    page_icon=":material/verified_user:",
    layout="wide",
)

_STATUS_BADGE: dict[str, tuple[str, str, str]] = {
    "verified_consistent": ("权威数仓核验一致", ":material/verified:", "green"),
    "minor_diff": ("存在轻微口径差异", ":material/info:", "orange"),
    "conflict_suspected": ("高危数值冲突（疑似篡改）", ":material/gpp_bad:", "red"),
    "unverified_new_period": ("未核验用户上传来源", ":material/help:", "orange"),
}

_CHECK_STATUS_CN: dict[str, str] = {
    "verified": "一致（≤1.5%）",
    "minor_diff": "轻微差异（1.5%-5%）",
    "conflict": "高危冲突（>5%或符号反转）",
    "missing_official": "数仓缺失该指标",
}

api_base = normalize_api_base(st.session_state.get("api_base"))
active_doc_ids: list[str] = list(st.session_state.get("active_doc_ids") or [])

st.header("可信动态文档库（BYOD 安全沙箱）", icon=":material/verified_user:")
st.caption(
    "上传任意企业 2024/2025 年报或券商研报 PDF：系统自动执行 **表格感知与货币单位继承解析**、"
    "**国泰安 949 列权威财务面板交叉对账（防恶意篡改/投毒）** 及 **间接提示词注入扫描清洗**，"
    "并物理隔离写入 `user_uploaded_docs` 向量库，绝不污染官方只读底座。"
)


def _render_reconciliation_table(recon: dict[str, Any], doc_name: str) -> None:
    checks = recon.get("checks") or []
    if not checks:
        st.caption(recon.get("summary") or "暂无可比对的财务锚点指标。")
        return

    rows = []
    for c in checks:
        pdf_v = c.get("pdf_value_yuan")
        off_v = c.get("official_value_yuan")
        dev = c.get("deviation_pct")
        rows.append(
            {
                "核心财务锚点": c.get("metric_name", "-"),
                "上传 PDF 声称值（亿元）": round(pdf_v / 1e8, 3) if pdf_v is not None else None,
                "国泰安权威合并报表（亿元）": round(off_v / 1e8, 3) if off_v is not None else None,
                "相对偏差（%）": dev,
                "盈亏反转": "是" if c.get("sign_flipped") else "否",
                "识别单位": c.get("unit_applied", "元"),
                "核验结论": _CHECK_STATUS_CN.get(c.get("status", ""), c.get("status", "-")),
            }
        )
    st.dataframe(
        pd.DataFrame(rows),
        width="stretch",
        hide_index=True,
        alt=f"{doc_name} 与国泰安权威财务面板的逐项锚点对账明细表",
    )


# ------------------------------------------------------------------
# 上传区：拖入 PDF + 可选主体/年份提示 → 自动解析对账入库
# ------------------------------------------------------------------
with st.container(border=True):
    st.subheader("上传并安全核验企业 PDF 文档", anchor=False)
    uploaded = st.file_uploader(
        "选择企业年报、季报或深度研报（PDF 格式，上限 30 MB / 400 页）",
        type=["pdf"],
        key="byod_pdf_uploader",
    )
    with st.container(horizontal=True, vertical_alignment="bottom", gap="small"):
        hint_code = st.text_input(
            "目标企业代码或简称（可选，留空自动识别）",
            placeholder="例如：002230 或 科大讯飞",
            key="byod_hint_code",
        )
        hint_year_str = st.text_input(
            "报告年份（可选，留空自动识别）",
            placeholder="例如：2024",
            key="byod_hint_year",
        )
        do_upload = st.button(
            "解析、自动对账并安全入库",
            icon=":material/upload_file:",
            type="primary",
            disabled=uploaded is None,
            key="btn_byod_ingest",
        )

    if do_upload and uploaded is not None:
        parsed_year: int | None = None
        if hint_year_str.strip().isdigit():
            parsed_year = int(hint_year_str.strip())
        with st.spinner("正在执行表格感知解析、国泰安财务交叉对账、提示词注入清洗与隔离向量入库…"):
            try:
                rec = upload_pdf_document(
                    api_base,
                    filename=uploaded.name,
                    content=uploaded.getvalue(),
                    stock_code=hint_code,
                    report_year=parsed_year,
                    session_id=st.session_state.get("chat_id", "default"),
                )
                vstatus = rec.get("verification_status", "unverified_new_period")
                recon = rec.get("reconciliation") or {}
                if vstatus == "conflict_suspected":
                    st.error(
                        recon.get("summary") or "检测到上传文档财务数值与权威数仓存在严重冲突！",
                        title="高危数值冲突告警（已隔离防污染）",
                        icon=":material/gpp_bad:",
                    )
                elif vstatus == "verified_consistent":
                    st.success(
                        recon.get("summary") or "文档已通过权威财务面板交叉核验！",
                        title="已通过权威财务数仓核验",
                        icon=":material/verified:",
                    )
                    if rec["doc_id"] not in active_doc_ids:
                        active_doc_ids.append(rec["doc_id"])
                        st.session_state.active_doc_ids = active_doc_ids
                else:
                    st.warning(
                        recon.get("summary") or "文档已入库至隔离沙箱，但未完成权威对账。",
                        title="未核验 / 轻微差异提示",
                        icon=":material/info:",
                    )
                if rec.get("injection_flagged_chunks", 0) > 0:
                    st.warning(
                        f"安全扫描已拦截并原地脱敏 {rec['injection_flagged_chunks']} 个切片中的疑似间接提示词注入载荷。",
                        title="已拦截间接提示词注入",
                        icon=":material/shield:",
                    )
                _render_reconciliation_table(recon, uploaded.name)
            except Exception as exc:
                st.error(f"上传解析失败：{exc}", icon=":material/error:")


# ------------------------------------------------------------------
# 已入库隔离文档管理台
# ------------------------------------------------------------------
st.subheader("已入库隔离文档与对账审计台", anchor=False)
docs = list_uploaded_documents(api_base)

if not docs:
    st.info(
        "当前隔离文档库为空。上传任意 A 股年报或研报 PDF 后，即可在此查看自动财务对账结果，并按需勾选纳入对话联合分析。",
        icon=":material/folder_open:",
    )
else:
    for doc in docs:
        did = doc["doc_id"]
        fname = doc.get("filename", did)
        vstatus = doc.get("verification_status", "unverified_new_period")
        badge_text, badge_icon, badge_color = _STATUS_BADGE.get(
            vstatus, ("未核验", ":material/help:", "gray")
        )
        recon = doc.get("reconciliation") or {}
        inj_cnt = int(doc.get("injection_flagged_chunks") or 0)
        is_mounted = did in active_doc_ids

        with st.container(border=True):
            with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
                comp_tag = (
                    f"{doc.get('company_name') or doc.get('stock_code')} ({doc.get('stock_code')}) · {doc.get('report_year') or '-'}年"
                    if doc.get("stock_code")
                    else "未匹配特定 A 股主体"
                )
                st.markdown(f"**{fname}**  ·  `{comp_tag}`")
                with st.container(horizontal=True, gap="small"):
                    mounted_now = st.toggle(
                        "纳入对话分析",
                        value=is_mounted,
                        key=f"mount_{did}",
                        help="勾选后，在「智能决策对话」中提问将自动联合检索该隔离文档（带 XML 防注入边界）",
                    )
                    if mounted_now and did not in active_doc_ids:
                        active_doc_ids.append(did)
                        st.session_state.active_doc_ids = active_doc_ids
                    elif not mounted_now and did in active_doc_ids:
                        active_doc_ids = [x for x in active_doc_ids if x != did]
                        st.session_state.active_doc_ids = active_doc_ids

                    if st.button(
                        "携带提问",
                        icon=":material/chat:",
                        type="tertiary",
                        key=f"ask_doc_{did}",
                    ):
                        if did not in active_doc_ids:
                            active_doc_ids.append(did)
                            st.session_state.active_doc_ids = active_doc_ids
                        comp_name = doc.get("company_name") or doc.get("stock_code") or fname
                        st.session_state.pending_chat_prompt = (
                            f"请结合我上传的文档《{fname}》以及权威财务面板、招聘与空间数据，"
                            f"核验并综合分析{comp_name}的核心经营表现与潜在风险。"
                        )
                        st.switch_page("app_pages/chat.py")

                    if st.button(
                        "删除",
                        icon=":material/delete_outline:",
                        type="tertiary",
                        key=f"del_doc_{did}",
                    ):
                        if delete_uploaded_document(api_base, did):
                            st.session_state.active_doc_ids = [x for x in active_doc_ids if x != did]
                            st.toast(f"已彻底清理文档《{fname}》及其隔离向量。", icon=":material/delete:")
                            st.rerun()

            with st.container(horizontal=True):
                st.badge(badge_text, icon=badge_icon, color=badge_color)
                st.badge(f"{doc.get('page_count', 0)} 页 · {doc.get('chunk_count', 0)} 切片 · {doc.get('table_count', 0)} 表格", icon=":material/article:", color="gray")
                if inj_cnt > 0:
                    st.badge(f"已清洗疑似注入 {inj_cnt} 处", icon=":material/shield:", color="red")

            st.caption(recon.get("summary") or "")
            with st.expander("查看财务锚点交叉对账明细", icon=":material/fact_check:"):
                _render_reconciliation_table(recon, fname)
