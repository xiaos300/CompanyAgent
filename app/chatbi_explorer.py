"""对话内嵌交互式 ChatBI 数据工作台（L2 业务级注释）。

设计定位（顶级 ChatBI / Wind 级产品体验）：
    当 Agentic RAG 通过 DuckDB Text-to-SQL 返回结构化多行结果（如“合肥 87 家上市公司”或“广东空间分离 Top 50”）时：
    1. 正文只输出精炼洞察与代表性摘要，节省 80%+ LLM Token 并保持研报级阅读体验；
    2. 在回答下方挂载独立的 `@st.fragment` 交互式全量数据工作台——筛选、搜索、看分布图、导出 CSV 全部在本地
       <20ms 毫秒级完成，**零 LLM 消耗、不触发整页重载**；
    3. 自动识别并支持按「股别（A/B股）」「上市板块（主板/创业板/科创板/北交所）」「在市状态（正常在市/ST/退市转板）」
       「所属行业」「年份范围」与关键词联动筛选，实时更新 Apache ECharts 分布图；
    4. 表格每行内置 Streamlit 1.68 `ButtonColumn`，支持一键跳转至 Page 2「企业全景看板」或在当前对话一键发起深度分析。
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

# 常见数仓英文字段 → 研报级中文列名映射（仅用于展示与导出美化）
_COL_RENAME_MAP: dict[str, str] = {
    "stock_code": "证券代码",
    "latest_short_name": "公司简称",
    "stock_name": "公司简称",
    "full_name": "公司全称",
    "industry_name": "所属行业",
    "industry_code": "行业代码",
    "province": "注册省份",
    "city": "注册城市",
    "fin_year_min": "最早财报年份",
    "fin_year_max": "最新财报年份",
    "report_year": "报告年份",
    "publish_year": "招聘年份",
    "reg_office_distance_km": "注册办公距离(km)",
    "is_reg_office_separated": "注册办公分离",
    "total_postings": "招聘岗位数",
    "rd_postings": "研发岗位数",
    "rd_ratio": "研发岗占比",
    "avg_monthly_salary": "平均月薪(元)",
    "median_monthly_salary": "中位月薪(元)",
}

_CODE_COL_CANDIDATES = ("证券代码", "公司代码", "股票代码", "stock_code")
_NAME_COL_CANDIDATES = ("公司简称", "股票简称", "latest_short_name", "stock_name")
_IND_COL_CANDIDATES = ("所属行业", "行业名称", "行业", "industry_name")
_YEAR_COL_CANDIDATES = ("上市年份", "最早财报年份", "报告年份", "招聘年份", "fin_year_min", "report_year", "publish_year")


def prepare_explorer_dataframe(sql_rows: list[dict[str, Any]]) -> pd.DataFrame:
    """将后端返回的全量 SQL 结果转换为标准化中文列名 DataFrame，并自动补全缺省股别/板块维度。"""
    df = pd.DataFrame(sql_rows)
    if df.empty:
        return df

    # 避免重命名后产生重复列名
    rename_effective = {
        old: new
        for old, new in _COL_RENAME_MAP.items()
        if old in df.columns and new not in df.columns
    }
    if rename_effective:
        df = df.rename(columns=rename_effective)

    # 兜底：若历史消息（旧后端返回）尚未附带 股别/上市板块，在前端根据 6 位代码规则即时推导
    code_col = next((c for c in _CODE_COL_CANDIDATES if c in df.columns), None)
    if code_col and "上市板块" not in df.columns:
        codes = df[code_col].astype(str).str.strip().str.zfill(6)
        df["股别"] = codes.map(lambda c: "B股" if c.startswith(("200", "900")) else "A股")

        def _infer_board(c: str) -> str:
            if c.startswith(("200", "900")):
                return "B股"
            if c.startswith("60"):
                return "沪市主板"
            if c.startswith(("688", "689")):
                return "科创板"
            if c.startswith(("000", "001", "002", "003")):
                return "深市主板"
            if c.startswith(("300", "301")):
                return "创业板"
            if c.startswith(("8", "4", "92")):
                return "北交所"
            return "其他"

        df["上市板块"] = codes.map(_infer_board)

    return df


def _to_excel_csv_bytes(df: pd.DataFrame) -> bytes:
    """导出带 UTF-8 BOM 的 CSV 字节流，确保 Windows Excel 双击打开中文零乱码。"""
    return df.to_csv(index=False).encode("utf-8-sig")


def _reset_explorer_filters(prefix: str) -> None:
    """清空指定消息交互工作台的全部筛选条件（保留展开状态）。"""
    for suffix in ("search", "share", "board", "status", "industry", "year"):
        st.session_state.pop(f"{prefix}_{suffix}", None)


@st.fragment
def render_chatbi_explorer(
    msg_id: str,
    sql_rows: list[dict[str, Any]],
) -> None:
    """渲染独立刷新的 ChatBI 全量交互式数据工作台（多维筛选 + 实时分布图 + CSV 导出 + 行级下钻）。"""
    if not sql_rows or len(sql_rows) < 2:
        return

    df_all = prepare_explorer_dataframe(sql_rows)
    if df_all.empty:
        return

    prefix = f"bi_{msg_id}"
    total_count = len(df_all)

    # ------------------------------------------------------------------
    # 默认紧凑操作条：一键展开全量交互清单 + 一键导出全量 CSV
    # ------------------------------------------------------------------
    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        is_open = st.toggle(
            f"展开全量交互清单（共 {total_count} 条）",
            key=f"{prefix}_open",
            help="零 LLM 消耗本地毫秒级筛选：支持按股别、板块、在市状态、行业与年份动态过滤、看分布图与一键下钻单家企业",
        )
        st.download_button(
            f"导出全量 CSV ({total_count})",
            data=_to_excel_csv_bytes(df_all),
            file_name=f"company_agent_data_{msg_id[:6]}.csv",
            mime="text/csv",
            icon=":material/download:",
            type="tertiary",
            on_click="ignore",
            key=f"{prefix}_dl_all",
        )

    if not is_open:
        return

    # ------------------------------------------------------------------
    # 展开态：多维动态筛选面板（自动适配任意 SQL 返回字段）
    # ------------------------------------------------------------------
    with st.container(border=True):
        code_col = next((c for c in _CODE_COL_CANDIDATES if c in df_all.columns), None)
        name_col = next((c for c in _NAME_COL_CANDIDATES if c in df_all.columns), None)
        ind_col = next((c for c in _IND_COL_CANDIDATES if c in df_all.columns), None)
        year_col = next((c for c in _YEAR_COL_CANDIDATES if c in df_all.columns), None)

        df_filtered = df_all.copy()
        active_filters = 0

        # 第一行：关键词搜索 + 重置按钮
        with st.container(horizontal=True, vertical_alignment="bottom", gap="small"):
            kw = st.text_input(
                "关键词快速检索（代码 / 简称 / 行业 / 任意字段）",
                placeholder="例如：科大讯飞、002230、软件、科创板…",
                key=f"{prefix}_search",
            )
            st.button(
                "重置筛选",
                icon=":material/restart_alt:",
                type="tertiary",
                on_click=_reset_explorer_filters,
                args=(prefix,),
                key=f"{prefix}_reset",
            )

        if kw.strip():
            needle = kw.strip().lower()
            mask = df_filtered.astype(str).apply(lambda col: col.str.lower().str.contains(needle, regex=False)).any(axis=1)
            df_filtered = df_filtered[mask]
            active_filters += 1

        # 低基数业务维度：使用多选胶囊 st.pills（2-6 项直观可见，无需反复点下拉）
        pill_dims = [
            ("股别", "股别（A/B股）", "share"),
            ("上市板块", "上市板块", "board"),
            ("在市状态", "在市状态", "status"),
        ]
        avail_pills = [
            (col, label, suf, [str(v) for v in df_all[col].dropna().unique().tolist()])
            for col, label, suf in pill_dims
            if col in df_all.columns and df_all[col].nunique(dropna=True) >= 1
        ]
        if avail_pills:
            p_cols = st.columns(len(avail_pills))
            for idx, (col, label, suf, opts) in enumerate(avail_pills):
                with p_cols[idx]:
                    picked = st.pills(
                        label,
                        opts,
                        selection_mode="multi",
                        key=f"{prefix}_{suf}",
                    )
                    if picked:
                        df_filtered = df_filtered[df_filtered[col].astype(str).isin(picked)]
                        active_filters += 1

        # 高基数行业多选 + 数值年份滑块
        extra_cols = st.columns(2) if (ind_col and year_col) else [st.container()]
        col_ptr = 0
        if ind_col:
            ind_counts = df_all[ind_col].fillna("未披露").astype(str).value_counts()
            ind_options = list(ind_counts.index)
            with extra_cols[col_ptr]:
                picked_inds = st.multiselect(
                    "所属行业（按企业数降序）",
                    options=ind_options,
                    format_func=lambda x: f"{x} ({ind_counts[x]})",
                    placeholder="全部行业",
                    key=f"{prefix}_industry",
                )
                if picked_inds:
                    df_filtered = df_filtered[df_filtered[ind_col].fillna("未披露").astype(str).isin(picked_inds)]
                    active_filters += 1
            col_ptr += 1

        if year_col:
            y_series = pd.to_numeric(df_all[year_col], errors="coerce").dropna()
            if not y_series.empty:
                y_min, y_max = int(y_series.min()), int(y_series.max())
                if y_min < y_max:
                    target_slot = extra_cols[min(col_ptr, len(extra_cols) - 1)]
                    with target_slot:
                        y_range = st.slider(
                            f"{year_col}范围",
                            min_value=y_min,
                            max_value=y_max,
                            value=(y_min, y_max),
                            key=f"{prefix}_year",
                        )
                        if y_range != (y_min, y_max):
                            y_cur = pd.to_numeric(df_filtered[year_col], errors="coerce")
                            df_filtered = df_filtered[(y_cur >= y_range[0]) & (y_cur <= y_range[1])]
                            active_filters += 1

        # ------------------------------------------------------------------
        # 实时命中统计栏 + 导出当前筛选结果
        # ------------------------------------------------------------------
        filtered_count = len(df_filtered)
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            st.markdown(
                f"当前命中 **{filtered_count}** / {total_count} 条"
                + (f"（已启用 {active_filters} 项筛选）" if active_filters else "（全量数据）")
            )
            st.download_button(
                f"导出当前筛选 CSV ({filtered_count})",
                data=_to_excel_csv_bytes(df_filtered),
                file_name=f"company_agent_filtered_{msg_id[:6]}.csv",
                mime="text/csv",
                icon=":material/download:",
                type="secondary",
                on_click="ignore",
                disabled=filtered_count == 0,
                key=f"{prefix}_dl_filtered",
            )

        if filtered_count == 0:
            st.info("当前筛选条件下暂无匹配记录，可点击上方“重置筛选”恢复全量数据。", icon=":material/filter_alt_off:")
            return

        # ------------------------------------------------------------------
        # 实时联动结构分布微图（板块分布 / 行业 Top 10）
        # ------------------------------------------------------------------
        chart_dims = []
        if "上市板块" in df_filtered.columns and df_filtered["上市板块"].nunique() >= 2:
            chart_dims.append("板块分布")
        if ind_col and df_filtered[ind_col].nunique() >= 2:
            chart_dims.append("行业 Top 10")

        if filtered_count >= 3 and chart_dims:
            if len(chart_dims) > 1:
                chart_mode = st.segmented_control(
                    "实时分布视角",
                    chart_dims,
                    default=chart_dims[0],
                    label_visibility="collapsed",
                    key=f"{prefix}_chart_mode",
                )
            else:
                chart_mode = chart_dims[0]

            if chart_mode == "板块分布":
                vc = df_filtered["上市板块"].fillna("其他").astype(str).value_counts().reset_index()
                vc.columns = ["类别", "数量"]
            else:
                vc = df_filtered[ind_col].fillna("未披露").astype(str).value_counts().head(10).reset_index()
                vc.columns = ["类别", "数量"]
            vc_plot = vc.iloc[::-1].reset_index(drop=True)
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "grid": {"left": 140, "right": 28, "top": 8, "bottom": 24},
                    "dataset": {"source": vc_plot},
                    "xAxis": {"type": "value", "minInterval": 1},
                    "yAxis": {"type": "category", "axisLabel": {"width": 128, "overflow": "truncate"}},
                    "series": [{"type": "bar", "name": "数量", "encode": {"x": "数量", "y": "类别"}}],
                },
                height=max(160, 36 + 24 * len(vc_plot)),
                alt=f"当前筛选出的 {filtered_count} 条记录按{chart_mode}的数量统计柱状图",
                key=f"{prefix}_chart",
            )

        # ------------------------------------------------------------------
        # 全量交互式明细表 + 行级 ButtonColumn 一键下钻（全景看板 / 深度分析）
        # ------------------------------------------------------------------
        df_display = df_filtered.reset_index(drop=True)
        col_config: dict[str, Any] = {}
        action_key = f"{prefix}_row_action"

        if code_col:
            df_display = df_display.copy()
            df_display.insert(
                0,
                "快捷操作",
                [[":material/monitoring: 全景看板", ":material/chat: 深度分析"] for _ in range(len(df_display))],
            )
            col_config["快捷操作"] = st.column_config.ButtonColumn(
                "快捷操作",
                help="点击一键查看该公司全景看板，或直接在当前对话发起深度决策分析",
                type="tertiary",
                pinned=True,
                key=action_key,
            )

        st.dataframe(
            df_display,
            width="stretch",
            hide_index=True,
            height=min(440, 42 + 35 * len(df_display)),
            column_config=col_config or None,
            alt=f"全量交互式数据明细表，当前展示 {filtered_count} 条筛选记录",
            key=f"{prefix}_table",
        )

        # 处理行级 ButtonColumn 点击事件（跨页跳转全景看板 / 当前页发起深度分析）
        if code_col and (click := st.session_state.get(action_key)):
            row_idx = int(click["row"])
            clicked_label = str(click["label"])
            if 0 <= row_idx < len(df_filtered):
                picked_row = df_filtered.iloc[row_idx]
                picked_code = str(picked_row[code_col]).strip().zfill(6)
                picked_name = str(picked_row[name_col]).strip() if name_col else picked_code
                if "全景看板" in clicked_label:
                    st.session_state.selected_stock_code = picked_code
                    st.switch_page("app_pages/panorama.py")
                elif "深度分析" in clicked_label:
                    st.session_state.pending_chat_prompt = (
                        f"请结合商业分析方法论、年报披露、2019-2024年财务表现、研发与AI招聘趋势及空间区域布局，"
                        f"全面评估{picked_name}（{picked_code}）的经营质量与核心竞争力，并给出面向商业合作方的决策建议。"
                    )
                    st.rerun(scope="app")

        st.caption(
            "口径注释：股别与上市板块由 6 位证券代码规则确定性映射；在市状态依据国泰安主表最新年报年份（≥2024）及简称标识推断，"
            "不含注册地在未披露/下辖县市口径差异（如需查看或调整底层筛选条件，可展开下方只读 SQL 核对）。"
        )
