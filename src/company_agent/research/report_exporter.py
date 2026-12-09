"""自包含交互式 HTML 尽调报告导出器（内嵌 ECharts 图表 + 打印友好 CSS）（L2 业务级注释）。

设计优势（遵循 DEC-009）：
    - 零 Chromium / WeasyPrint 服务端重依赖，不吃 WSL 内存；
    - 输出单个 `.html` 文件：包含完整的商业尽调正文、风险矛盾卡片、数据溯源清单以及真实可悬停交互的
      Apache ECharts 财务成长图与研发招聘对标图，双击即可浏览器审阅，按 `Ctrl+P` 可直接打印/另存为高清 PDF 研报。
"""

from __future__ import annotations

import html
import json
import re
from datetime import datetime
from typing import Any


def _md_to_simple_html(md_text: str) -> str:
    """将结构化尽调 Markdown（标题、加粗、表格、列表、段落）转为干净安全的 HTML 片段。"""
    lines = (md_text or "").splitlines()
    out: list[str] = []
    in_ul = False
    in_table = False
    table_rows: list[list[str]] = []

    def _flush_ul() -> None:
        nonlocal in_ul
        if in_ul:
            out.append("</ul>")
            in_ul = False

    def _inline(s: str) -> str:
        esc = html.escape(s)
        esc = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", esc)
        esc = re.sub(r"`([^`]+)`", r"<code>\1</code>", esc)
        esc = re.sub(r"\[(\d+)\]", r'<sup class="ref">[\1]</sup>', esc)
        return esc

    def _flush_table() -> None:
        nonlocal in_table, table_rows
        if not in_table or not table_rows:
            in_table = False
            table_rows = []
            return
        out.append("<table><thead><tr>")
        for cell in table_rows[0]:
            out.append(f"<th>{_inline(cell)}</th>")
        out.append("</tr></thead><tbody>")
        for row in table_rows[1:]:
            out.append("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in row) + "</tr>")
        out.append("</tbody></table>")
        in_table = False
        table_rows = []

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            _flush_ul()
            _flush_table()
            continue

        if line.startswith("|") and line.endswith("|"):
            _flush_ul()
            cells = [c.strip() for c in line.strip("|").split("|")]
            if all(re.fullmatch(r":?-{2,}:?", c or "") for c in cells):
                continue
            in_table = True
            table_rows.append(cells)
            continue
        _flush_table()

        if line.startswith("### "):
            _flush_ul()
            out.append(f"<h3>{_inline(line[4:])}</h3>")
        elif line.startswith("## "):
            _flush_ul()
            out.append(f"<h2>{_inline(line[3:])}</h2>")
        elif line.startswith("# "):
            _flush_ul()
            out.append(f"<h1>{_inline(line[2:])}</h1>")
        elif line.startswith(("- ", "* ")):
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            out.append(f"<li>{_inline(line[2:])}</li>")
        else:
            _flush_ul()
            out.append(f"<p>{_inline(line)}</p>")

    _flush_ul()
    _flush_table()
    return "\n".join(out)


def render_standalone_html_report(
    *,
    company_profile: dict[str, Any],
    perspective: str,
    start_year: int,
    end_year: int,
    final_markdown: str,
    contradictions: list[dict[str, Any]],
    metrics_summary: dict[str, Any],
    financial_rows: list[dict[str, Any]],
    recruitment_yearly: list[dict[str, Any]],
) -> str:
    """生成自包含单文件交互式 HTML 尽调报告（内嵌 ECharts 图表 + 打印友好样式）。"""
    short_name = html.escape(str(company_profile.get("short_name") or "目标企业"))
    stock_code = html.escape(str(company_profile.get("stock_code") or "-"))
    industry = html.escape(str(company_profile.get("industry") or "-"))
    region = html.escape(str(company_profile.get("region") or "-"))
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")

    # 构造嵌入图表 JSON 数据
    fin_years = [str(r.get("report_year", "")) for r in financial_rows]
    fin_rev = [
        round(float(r["营业收入"]) / 1e8, 2) if r.get("营业收入") is not None else None
        for r in financial_rows
    ]
    fin_np = [
        round(float(r["净利润"]) / 1e8, 2) if r.get("净利润") is not None else None
        for r in financial_rows
    ]
    rec_years = [str(r.get("year", "")) for r in recruitment_yearly]
    rec_rd = [r.get("rd_pct") for r in recruitment_yearly]
    rec_ind = [r.get("industry_rd_pct") for r in recruitment_yearly]

    alert_cards_html: list[str] = []
    sev_label = {"high": "高危风险", "medium": "中度关注", "low": "提示观察"}
    for a in contradictions:
        sev = a.get("severity", "medium")
        alert_cards_html.append(
            f"""
            <div class="alert-card sev-{html.escape(sev)}">
              <div class="alert-head">
                <span class="badge badge-{html.escape(sev)}">{sev_label.get(sev, '关注')}</span>
                <strong>{html.escape(str(a.get('title', '')))}</strong>
              </div>
              <div class="alert-body">
                <div><b>信号 A：</b>{html.escape(str(a.get('signal_a', '')))}</div>
                <div><b>信号 B：</b>{html.escape(str(a.get('signal_b', '')))}</div>
                <div><b>尽调解读：</b>{html.escape(str(a.get('interpretation', '')))}</div>
              </div>
            </div>
            """
        )

    alerts_section = (
        f"""
        <section class="panel">
          <h2>反方风控与跨源矛盾审计（{len(contradictions)} 项重点信号）</h2>
          {''.join(alert_cards_html)}
        </section>
        """
        if contradictions
        else ""
    )

    body_html = _md_to_simple_html(final_markdown)

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{short_name}（{stock_code}）深度尽调报告 · CompanyAgent</title>
  <script src="https://cdn.jsdelivr.net/npm/echarts@5/dist/echarts.min.js"></script>
  <style>
    :root {{
      --bg: #ffffff; --surface: #fafafa; --border: #e4e4e7; --text: #09090b;
      --muted: #71717a; --blue: #2563eb; --green: #16a34a; --red: #dc2626; --orange: #ea580c;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; padding: 32px 20px; background: var(--surface); color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Inter", "PingFang SC", "Microsoft YaHei", sans-serif;
      line-height: 1.65; font-size: 14.5px;
    }}
    .container {{ max-width: 980px; margin: 0 auto; background: var(--bg); border: 1px solid var(--border); border-radius: 10px; padding: 36px 42px; }}
    .hero {{ border-bottom: 2px solid var(--text); padding-bottom: 18px; margin-bottom: 24px; }}
    .hero h1 {{ margin: 0 0 8px 0; font-size: 26px; }}
    .meta-row {{ display: flex; flex-wrap: wrap; gap: 10px; color: var(--muted); font-size: 13px; }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 18px 0 24px 0; }}
    .kpi {{ border: 1px solid var(--border); border-radius: 8px; padding: 12px 14px; background: var(--surface); }}
    .kpi .k {{ font-size: 12px; color: var(--muted); }}
    .kpi .v {{ font-size: 20px; font-weight: 700; margin-top: 4px; }}
    .charts-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin: 20px 0 28px 0; }}
    .chart-box {{ border: 1px solid var(--border); border-radius: 8px; padding: 14px; }}
    .chart-title {{ font-weight: 600; font-size: 14px; margin-bottom: 8px; }}
    .chart-canvas {{ width: 100%; height: 270px; }}
    .panel {{ margin: 22px 0; }}
    .alert-card {{ border: 1px solid var(--border); border-left: 4px solid var(--orange); border-radius: 6px; padding: 12px 14px; margin-bottom: 10px; background: #fff; }}
    .alert-card.sev-high {{ border-left-color: var(--red); background: #fef2f2; }}
    .alert-card.sev-low {{ border-left-color: var(--blue); background: #eff6ff; }}
    .alert-head {{ display: flex; align-items: center; gap: 8px; margin-bottom: 6px; }}
    .badge {{ display: inline-block; padding: 2px 8px; border-radius: 99px; font-size: 11px; font-weight: 600; color: #fff; }}
    .badge-high {{ background: var(--red); }} .badge-medium {{ background: var(--orange); }} .badge-low {{ background: var(--blue); }}
    .alert-body {{ font-size: 13.5px; color: #27272a; }}
    h2 {{ font-size: 19px; margin-top: 26px; border-bottom: 1px solid var(--border); padding-bottom: 6px; }}
    h3 {{ font-size: 15.5px; margin-top: 18px; }}
    table {{ width: 100%; border-collapse: collapse; margin: 14px 0; font-size: 13.5px; }}
    th, td {{ border: 1px solid var(--border); padding: 7px 10px; text-align: left; }}
    th {{ background: var(--surface); font-weight: 600; }}
    sup.ref {{ color: var(--blue); font-weight: 600; margin-left: 1px; }}
    code {{ background: #f4f4f5; padding: 1px 5px; border-radius: 4px; font-size: 12.5px; }}
    footer {{ margin-top: 32px; padding-top: 14px; border-top: 1px solid var(--border); color: var(--muted); font-size: 12px; display: flex; justify-content: space-between; }}
    @media print {{
      body {{ background: #fff; padding: 0; }}
      .container {{ border: none; padding: 0; max-width: 100%; }}
    }}
  </style>
</head>
<body>
  <div class="container">
    <div class="hero">
      <h1>{short_name}（{stock_code}）· {html.escape(perspective)}深度尽调报告</h1>
      <div class="meta-row">
        <span>所属行业：{industry}</span>
        <span>· 所在地区：{region}</span>
        <span>· 分析区间：{start_year}–{end_year}</span>
        <span>· 生成时间：{now_str}</span>
      </div>
    </div>

    <div class="kpi-grid">
      <div class="kpi"><div class="k">并行专家数</div><div class="v">{metrics_summary.get('experts_run', 0)} 位</div></div>
      <div class="kpi"><div class="k">并行阶段耗时 / 加速比</div><div class="v">{metrics_summary.get('parallel_wall_s', 0)}s ({metrics_summary.get('parallel_speedup', 1.0)}x)</div></div>
      <div class="kpi"><div class="k">反方审计风险信号</div><div class="v">{len(contradictions)} 项</div></div>
      <div class="kpi"><div class="k">多源溯源条目</div><div class="v">{metrics_summary.get('citation_count', 0)} 条</div></div>
    </div>

    <div class="charts-grid">
      <div class="chart-box">
        <div class="chart-title">核心财务成长趋势（亿元）</div>
        <div id="fin-chart" class="chart-canvas"></div>
      </div>
      <div class="chart-box">
        <div class="chart-title">研发人才招聘密度 vs 行业基准（%）</div>
        <div id="rec-chart" class="chart-canvas"></div>
      </div>
    </div>

    {alerts_section}

    <main class="report-body">
      {body_html}
    </main>

    <footer>
      <span>Generated by CompanyAgent Deep Research Engine (LangGraph Parallel Multi-Expert + Cross-Source Critic)</span>
      <span>提示：按 Ctrl+P / Cmd+P 可直接将本报告打印或另存为高清 PDF</span>
    </footer>
  </div>

  <script>
    if (typeof echarts !== 'undefined') {{
      const finYears = {json.dumps(fin_years, ensure_ascii=False)};
      const finRev = {json.dumps(fin_rev)};
      const finNp = {json.dumps(fin_np)};
      if (finYears.length > 0) {{
        const c1 = echarts.init(document.getElementById('fin-chart'));
        c1.setOption({{
          tooltip: {{ trigger: 'axis' }},
          legend: {{ bottom: 0 }},
          grid: {{ left: 46, right: 20, top: 20, bottom: 36 }},
          xAxis: {{ type: 'category', data: finYears }},
          yAxis: {{ type: 'value', name: '亿元' }},
          series: [
            {{ name: '营业收入', type: 'bar', data: finRev, itemStyle: {{ color: '#2563eb' }} }},
            {{ name: '净利润', type: 'bar', data: finNp, itemStyle: {{ color: '#16a34a' }} }}
          ]
        }});
      }}
      const recYears = {json.dumps(rec_years, ensure_ascii=False)};
      const recRd = {json.dumps(rec_rd)};
      const recInd = {json.dumps(rec_ind)};
      if (recYears.length > 0) {{
        const c2 = echarts.init(document.getElementById('rec-chart'));
        c2.setOption({{
          tooltip: {{ trigger: 'axis' }},
          legend: {{ bottom: 0 }},
          grid: {{ left: 46, right: 20, top: 20, bottom: 36 }},
          xAxis: {{ type: 'category', data: recYears }},
          yAxis: {{ type: 'value', name: '%', max: 100 }},
          series: [
            {{ name: '企业研发占比', type: 'line', smooth: true, data: recRd, itemStyle: {{ color: '#2563eb' }} }},
            {{ name: '行业研发均值', type: 'line', smooth: true, lineStyle: {{ type: 'dashed' }}, data: recInd, itemStyle: {{ color: '#ea580c' }} }}
          ]
        }});
      }}
    }}
  </script>
</body>
</html>
"""
