"""Page 2：A 股企业多维全景看板（DuckDB 毫秒级可视化 + 一键跳转深度对话）。"""

from __future__ import annotations

import pandas as pd
import streamlit as st
from ui_client import fetch_company_panorama, normalize_api_base, search_companies

st.set_page_config(
    page_title="企业全景看板 · CompanyAgent",
    page_icon=":material/monitoring:",
    layout="wide",
)

FLAGSHIP_COMPANIES: dict[str, str] = {
    "中科创达 (300496)": "300496",
    "同花顺 (300033)": "300033",
    "乐鑫科技 (688018)": "688018",
    "杰瑞股份 (002353)": "002353",
    "中信证券 (600030)": "600030",
    "江化微 (603078)": "603078",
}

st.header("企业多维全景看板", icon=":material/monitoring:")
st.caption("直连 DuckDB 统一数仓（零 LLM 消耗、毫秒级响应），支持检索全 A 股 5,979 家上市公司并一键发起深度决策对话。")

# 顶部筛选工具条
with st.container(horizontal=True, vertical_alignment="bottom"):
    search_q = st.text_input(
        "检索任意 A 股公司（代码 / 简称 / 曾用名）",
        placeholder="例如：300496、同花顺、深发展A",
        key="panorama_search_input",
    )
    year_range = st.slider(
        "时间范围",
        min_value=2016,
        max_value=2025,
        value=(2019, 2024),
        key="panorama_year_range",
    )

# 若用户输入了搜索词，展示候选企业下拉；否则提供旗舰企业快捷胶囊
selected_code: str = st.session_state.get("selected_stock_code", "300496")
api_base: str = normalize_api_base(st.session_state.get("api_base"))

if search_q.strip():
    try:
        matches = search_companies(api_base, search_q.strip(), limit=8)
        if matches:
            option_map = {
                f"{m['short_name']} ({m['stock_code']}) · {m.get('industry') or '未知行业'}": m["stock_code"]
                for m in matches
            }
            picked_label = st.selectbox(
                "选择匹配企业",
                list(option_map.keys()),
                key="panorama_match_select",
            )
            selected_code = option_map[picked_label]
            st.session_state.selected_stock_code = selected_code
        else:
            st.warning(f"未找到与“{search_q}”匹配的上市公司。", icon=":material/search_off:")
    except Exception as exc:
        st.error(f"企业检索失败（请确认 FastAPI 后端已启动）：{exc}", icon=":material/error:")
else:
    quick_pick = st.pills(
        "常用标杆企业",
        list(FLAGSHIP_COMPANIES.keys()),
        default=next(
            (k for k, v in FLAGSHIP_COMPANIES.items() if v == selected_code),
            "中科创达 (300496)",
        ),
        key="panorama_flagship_pills",
    )
    if quick_pick:
        selected_code = FLAGSHIP_COMPANIES[quick_pick]
        st.session_state.selected_stock_code = selected_code

# 拉取所选企业全景数据
try:
    data = fetch_company_panorama(
        api_base,
        selected_code,
        start_year=int(year_range[0]),
        end_year=int(year_range[1]),
    )
except Exception as exc:
    st.error(
        f"无法加载企业全景数据（`{api_base}`）：{exc}。请先启动后端服务："
        "`HF_HUB_OFFLINE=1 uv run uvicorn company_agent.api.server:app --port 8000`",
        icon=":material/error:",
    )
    st.stop()

profile = data.get("profile") or {}
fin_rows = (data.get("financials") or {}).get("rows") or []
rec = data.get("recruitment") or {}
rec_yearly = rec.get("yearly_trend") or []
rec_cities = rec.get("top_work_cities") or []
spatial = data.get("spatial") or {}

short_name = profile.get("short_name") or selected_code
industry = profile.get("industry") or "未披露行业"
region = profile.get("region") or "-"

# 企业头部信息栏 + 一键跳转深度对话按钮
with st.container(horizontal=True, vertical_alignment="center"):
    st.subheader(f"{short_name}（{selected_code}）", width="stretch")
    if st.button(
        f"深度分析 {short_name}",
        icon=":material/chat:",
        type="primary",
        key="btn_jump_to_chat",
    ):
        st.session_state.pending_chat_prompt = (
            f"请结合商业分析方法论、年报披露、{year_range[0]}-{year_range[1]}年财务表现、"
            f"研发与AI招聘趋势以及空间区域布局，全面评估{short_name}（{selected_code}）的经营质量与扩张韧性，"
            "并给出面向商业合作方的决策建议。"
        )
        st.switch_page("app_pages/chat.py")

with st.container(horizontal=True):
    st.badge(industry, icon=":material/category:", color="blue")
    st.badge(region, icon=":material/location_on:", color="gray")
    if profile.get("has_annual_report_2019"):
        st.badge("已入库 2019 完整年报", icon=":material/description:", color="green")
    if spatial.get("is_reg_office_separated"):
        st.badge("注册-办公空间分离", icon=":material/alt_route:", color="orange")

# ------------------------------------------------------------------
# KPI 指标墙（4 等宽卡片）
# ------------------------------------------------------------------
latest_fin = fin_rows[-1] if fin_rows else {}
prev_fin = fin_rows[-2] if len(fin_rows) >= 2 else {}
latest_rev = latest_fin.get("营业收入")
prev_rev = prev_fin.get("营业收入")
rev_delta = (
    f"{((latest_rev - prev_rev) / abs(prev_rev) * 100):+.1f}% YoY"
    if (latest_rev is not None and prev_rev not in (None, 0))
    else None
)
latest_roe = latest_fin.get("净资产收益率A")
total_rec_posts = sum(r.get("total_postings", 0) for r in rec_yearly)
total_rd_posts = sum(r.get("rd_postings", 0) for r in rec_yearly)
avg_rd_pct = (total_rd_posts / total_rec_posts * 100.0) if total_rec_posts > 0 else None
dist_km = spatial.get("reg_office_distance_km")

with st.grid(4):
    st.metric(
        f"最新营收（{latest_fin.get('report_year', '-')}）",
        f"{latest_rev / 1e8:.2f} 亿" if latest_rev is not None else "-",
        delta=rev_delta,
        border=True,
        height="stretch",
    )
    st.metric(
        f"最新 ROE（{latest_fin.get('report_year', '-')}）",
        f"{latest_roe * 100:.2f}%" if latest_roe is not None else "-",
        border=True,
        height="stretch",
    )
    st.metric(
        f"研发岗占比（{year_range[0]}-{year_range[1]}）",
        f"{avg_rd_pct:.1f}%" if avg_rd_pct is not None else "-",
        delta=f"共 {total_rec_posts:,} 条岗位" if total_rec_posts else None,
        delta_color="off",
        border=True,
        height="stretch",
    )
    st.metric(
        "注册-办公直线距离",
        f"{dist_km:.1f} km" if dist_km is not None else "-",
        delta="空间分离" if spatial.get("is_reg_office_separated") else "同城集中",
        delta_color="off",
        border=True,
        height="stretch",
    )

# ------------------------------------------------------------------
# 双核心交互式 ECharts 图表（使用 dataset.source DataFrame + 有意义 alt 描述）
# ------------------------------------------------------------------
chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    with st.container(border=True):
        st.markdown("**财务成长与研发投入趋势**")
        if fin_rows:
            df_fin = pd.DataFrame(
                [
                    {
                        "年份": str(r["report_year"]),
                        "营业收入(亿元)": round(r["营业收入"] / 1e8, 2) if r.get("营业收入") is not None else None,
                        "净利润(亿元)": round(r["净利润"] / 1e8, 2) if r.get("净利润") is not None else None,
                        "研发费用率(%)": (
                            round(r["研发费用"] / r["营业收入"] * 100, 2)
                            if (r.get("研发费用") is not None and r.get("营业收入"))
                            else None
                        ),
                    }
                    for r in fin_rows
                ]
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "legend": {"bottom": 0},
                    "grid": {"left": 48, "right": 48, "top": 24, "bottom": 42},
                    "dataset": {"source": df_fin},
                    "xAxis": {"type": "category"},
                    "yAxis": [
                        {"type": "value", "name": "亿元"},
                        {"type": "value", "name": "%"},
                    ],
                    "series": [
                        {"type": "bar", "name": "营业收入(亿元)", "encode": {"x": "年份", "y": "营业收入(亿元)"}},
                        {"type": "bar", "name": "净利润(亿元)", "encode": {"x": "年份", "y": "净利润(亿元)"}},
                        {
                            "type": "line",
                            "name": "研发费用率(%)",
                            "yAxisIndex": 1,
                            "smooth": True,
                            "encode": {"x": "年份", "y": "研发费用率(%)"},
                        },
                    ],
                },
                height=320,
                alt=f"{short_name} {year_range[0]}至{year_range[1]}年营业收入、净利润与研发费用率变化趋势",
            )
        else:
            st.caption("所选年份区间暂无合并财务记录。")

with chart_col2:
    with st.container(border=True):
        st.markdown("**研发人才密度 vs 同行业基准**")
        if rec_yearly:
            df_rec = pd.DataFrame(
                [
                    {
                        "年份": str(r["year"]),
                        "总岗位数": r.get("total_postings", 0),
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
                    "grid": {"left": 48, "right": 48, "top": 24, "bottom": 42},
                    "dataset": {"source": df_rec},
                    "xAxis": {"type": "category"},
                    "yAxis": [
                        {"type": "value", "name": "岗位数"},
                        {"type": "value", "name": "%", "max": 100},
                    ],
                    "series": [
                        {"type": "bar", "name": "总岗位数", "encode": {"x": "年份", "y": "总岗位数"}},
                        {
                            "type": "line",
                            "name": "企业研发占比(%)",
                            "yAxisIndex": 1,
                            "smooth": True,
                            "encode": {"x": "年份", "y": "企业研发占比(%)"},
                        },
                        {
                            "type": "line",
                            "name": "行业研发均值(%)",
                            "yAxisIndex": 1,
                            "lineStyle": {"type": "dashed"},
                            "encode": {"x": "年份", "y": "行业研发均值(%)"},
                        },
                    ],
                },
                height=320,
                alt=f"{short_name} {year_range[0]}至{year_range[1]}年招聘总岗位数及研发岗占比与行业均值对比",
            )
        else:
            st.caption("所选年份区间暂无招聘统计记录。")

# ------------------------------------------------------------------
# 底部详情：Top 招聘城市分布 + 区域生态与财务明细
# ------------------------------------------------------------------
bot_col1, bot_col2 = st.columns(2)

with bot_col1:
    with st.container(border=True):
        st.markdown("**异地人才布局（Top 招聘工作城市）**")
        if rec_cities:
            df_city = pd.DataFrame(rec_cities).rename(
                columns={"city": "城市", "postings": "岗位数", "rd_postings": "研发岗", "median_salary": "月薪中位数"}
            )
            df_city_plot = df_city.iloc[::-1].reset_index(drop=True)
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "grid": {"left": 72, "right": 24, "top": 12, "bottom": 28},
                    "dataset": {"source": df_city_plot},
                    "xAxis": {"type": "value"},
                    "yAxis": {"type": "category"},
                    "series": [
                        {"type": "bar", "name": "岗位数", "encode": {"x": "岗位数", "y": "城市"}},
                    ],
                },
                height=max(220, 40 + 26 * len(df_city_plot)),
                alt=f"{short_name} 招聘岗位分布最多的前 {len(df_city_plot)} 个工作城市",
            )
        else:
            st.caption("暂无城市分布数据。")

with bot_col2:
    with st.container(border=True):
        st.markdown("**区域生态与核心财务明细**")
        cluster = spatial.get("regional_cluster") or {}
        st.markdown(
            f"- **注册地址**：{spatial.get('reg_address') or '-'}\n"
            f"- **办公地址**：{spatial.get('office_address') or '-'}\n"
            f"- **同省同行业上市公司数**：`{cluster.get('same_province_industry_peers', 0)}` 家"
            + (
                f"（示例：{'、'.join(cluster.get('sample_peers', [])[:5])}）"
                if cluster.get("sample_peers")
                else ""
            )
        )
        if fin_rows:
            df_fin_tbl = pd.DataFrame(fin_rows)
            st.dataframe(
                df_fin_tbl,
                width="stretch",
                hide_index=True,
                height=220,
                alt=f"{short_name} {year_range[0]}至{year_range[1]}年核心合并财务指标明细表",
            )

