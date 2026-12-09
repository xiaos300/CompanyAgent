"""跨源财务 × 招聘 × 空间确定性矛盾审计规则引擎（Rule Layer before LLM Critic）（L3 核心级注释）。

设计价值（避免多智能体“集体夸夸 / 群体附和”）：
    纯 LLM 反方专家有时会漏掉藏在多张表里的细微定量背离；本模块先基于真实 DuckDB 财务面板、
    899 万条招聘趋势与企业空间特征运行 5 条确定性商业尽调异常检测规则，产出零幻觉的
    `ContradictionAlert` 列表，再交给 LLM 反方风控专家（Devil's Advocate）进行深度归因与追问扩展：
    1. `rd_spend_vs_rd_hiring_divergence`：研发费用大幅增长 vs 研发招聘收缩（警惕研发资本化注水或团队缩编）；
    2. `profit_vs_ocf_divergence`：净利润为正但经营现金流净额持续弱于利润（警惕纸面富贵/应收账款膨胀）；
    3. `high_leverage_roe_dependency`：资产负债率偏高（>65%），提示核查偿债与财务杠杆风险；
    4. `rd_density_below_industry_benchmark`：研发招聘占比显著低于同行业均值（>10pp），警惕技术护城河薄弱；
    5. `hq_office_spatial_separation`：注册地与办公地远距离分离（>100km），提示核查跨区域治理与补贴可持续性。
"""

from __future__ import annotations

from typing import Any

from company_agent.research.state import ContradictionAlert


def detect_deterministic_contradictions(
    *,
    company_name: str,
    financial_rows: list[dict[str, Any]],
    recruitment_profile: dict[str, Any],
    spatial_profile: dict[str, Any],
) -> list[ContradictionAlert]:
    """跨 3 大结构化数据源运行确定性异常检测，返回按严重度排序的矛盾预警清单。"""
    alerts: list[ContradictionAlert] = []
    fin_sorted = sorted(
        [r for r in financial_rows if r.get("report_year") is not None],
        key=lambda x: int(x["report_year"]),
    )
    rec_trend = sorted(
        [r for r in (recruitment_profile.get("yearly_trend") or []) if r.get("year") is not None],
        key=lambda x: int(x["year"]),
    )

    # 规则 1：财报研发费用增长 vs 招聘大数据研发岗变化背离
    rd_rows = [r for r in fin_sorted if r.get("研发费用") is not None and float(r["研发费用"]) > 0]
    if len(rd_rows) >= 2 and len(rec_trend) >= 2:
        rd_prev, rd_curr = float(rd_rows[-2]["研发费用"]), float(rd_rows[-1]["研发费用"])
        rd_yoy = (rd_curr - rd_prev) / abs(rd_prev) * 100.0
        rec_prev_posts = int(rec_trend[-2].get("rd_postings") or 0)
        rec_curr_posts = int(rec_trend[-1].get("rd_postings") or 0)
        if rec_prev_posts >= 10:
            rec_yoy = (rec_curr_posts - rec_prev_posts) / rec_prev_posts * 100.0
            if rd_yoy >= 12.0 and rec_yoy <= -15.0:
                alerts.append(
                    ContradictionAlert(
                        rule_id="rd_spend_vs_rd_hiring_divergence",
                        severity="high",
                        title="研发费用扩张与研发招聘收缩出现背离",
                        signal_a=(
                            f"财务面板显示 {rd_rows[-1]['report_year']} 年研发费用达 "
                            f"{rd_curr / 1e8:.2f} 亿元，同比增长 {rd_yoy:+.1f}%"
                        ),
                        signal_b=(
                            f"同期招聘大数据显示 {rec_trend[-1]['year']} 年研发岗发布量由 "
                            f"{rec_prev_posts} 条降至 {rec_curr_posts} 条（{rec_yoy:+.1f}%）"
                        ),
                        interpretation=(
                            "账面研发投入快速上升但外部研发人才扩招显著放缓或收缩，需核查是人均薪酬/算力外包采购大幅增加、"
                            "研发支出资本化比例提升，还是研发团队扩张已进入平台期。"
                        ),
                        verification_question=(
                            f"请核实{company_name}近两年研发费用增量中，职工薪酬、折旧摊销、委托外包与资本化部分的各自占比变化。"
                        ),
                    )
                )

    # 规则 2：净利润与经营活动现金流净额背离（盈利含金量校验）
    ocf_rows = [
        r
        for r in fin_sorted[-3:]
        if r.get("净利润") is not None and r.get("经营活动产生的现金流量净额") is not None
    ]
    if ocf_rows:
        latest = ocf_rows[-1]
        np_val = float(latest["净利润"])
        ocf_val = float(latest["经营活动产生的现金流量净额"])
        if np_val > 0 and (ocf_val < 0 or ocf_val / np_val < 0.5):
            ratio_pct = ocf_val / np_val * 100.0
            alerts.append(
                ContradictionAlert(
                    rule_id="profit_vs_ocf_divergence",
                    severity="high" if ocf_val < 0 else "medium",
                    title="账面盈利与经营性现金流含金量背离",
                    signal_a=f"{latest['report_year']} 年合并净利润为 {np_val / 1e8:.2f} 亿元",
                    signal_b=f"同期经营活动现金流净额为 {ocf_val / 1e8:.2f} 亿元（净现比仅 {ratio_pct:.1f}%）",
                    interpretation=(
                        "净利润未能同步转化为经营现金流入，可能存在大客户账期拉长、应收账款与存货积压或非经常性损益占比偏高风险。"
                    ),
                    verification_question=(
                        f"请核查{company_name}最近两年应收账款账龄结构、前五大客户回款周期及非经常性损益占净利润比例。"
                    ),
                )
            )

    # 规则 3：资产负债率偏高与杠杆依赖预警
    lev_rows = [r for r in fin_sorted if r.get("资产负债率") is not None]
    if lev_rows:
        latest_lev = float(lev_rows[-1]["资产负债率"])
        lev_pct = latest_lev * 100.0 if latest_lev <= 1.5 else latest_lev
        if lev_pct >= 65.0:
            alerts.append(
                ContradictionAlert(
                    rule_id="high_leverage_roe_dependency",
                    severity="high" if lev_pct >= 75.0 else "medium",
                    title="资产负债率偏高，需警惕财务杠杆与偿债压力",
                    signal_a=f"{lev_rows[-1]['report_year']} 年资产负债率达 {lev_pct:.1f}%",
                    signal_b="显著高于常规制造业/科技企业稳健安全阈值（60%–65%）",
                    interpretation=(
                        "若 ROE 主要依赖高权益乘数拉动，在行业下行或利率波动期易放大流动性压力。"
                    ),
                    verification_question=(
                        f"请核查{company_name}有息负债期限结构、货币资金受限比例及短期债务覆盖倍数。"
                    ),
                )
            )

    # 规则 4：研发人才密度显著落后于同行业基准
    gap_years = [
        r
        for r in rec_trend[-3:]
        if r.get("rd_pct") is not None
        and r.get("industry_rd_pct") is not None
        and int(r.get("total_postings") or 0) >= 20
        and (float(r["industry_rd_pct"]) - float(r["rd_pct"])) >= 10.0
    ]
    if gap_years:
        last_g = gap_years[-1]
        gap_pp = float(last_g["industry_rd_pct"]) - float(last_g["rd_pct"])
        alerts.append(
            ContradictionAlert(
                rule_id="rd_density_below_industry_benchmark",
                severity="medium",
                title="研发人才招聘密度显著低于同行业基准",
                signal_a=f"{last_g['year']} 年公司研发岗位占比为 {last_g['rd_pct']:.1f}%",
                signal_b=f"同期同行业均值达 {last_g['industry_rd_pct']:.1f}%（落后行业 {gap_pp:.1f} 个百分点）",
                interpretation=(
                    "招聘结构偏向营销/交付或传统岗位，若公司对外定位为高壁垒技术驱动型企业，需核实其核心研发外包或人力结构真实性。"
                ),
                verification_question=(
                    f"请对比{company_name}年报披露研发人员占比与招聘结构差异，确认是否存在研发岗位外包或口径宽泛化。"
                ),
            )
        )

    # 规则 5：注册地与办公地远距离分离（治理与区域政策风险）
    dist = spatial_profile.get("reg_office_distance_km")
    if spatial_profile.get("is_reg_office_separated") and dist is not None and float(dist) >= 100.0:
        alerts.append(
            ContradictionAlert(
                rule_id="hq_office_spatial_separation",
                severity="low",
                title="注册地与实际办公总部存在远距离空间分离",
                signal_a=f"注册地址位于：{spatial_profile.get('reg_address') or '-'}",
                signal_b=f"实际办公总部位于：{spatial_profile.get('office_address') or '-'}（直线距离 {float(dist):.1f} km）",
                interpretation=(
                    "结合经管顶刊关于总部-注册地分离的研究框架，异地布局既可能是为了贴近核心人才/客户市场，"
                    "也需关注跨区域管理协同成本及原注册地税收优惠政策变动风险。"
                ),
                verification_question=(
                    f"请核实{company_name}在注册地与核心办公城市之间的研发/业务分工及政府补助依赖度。"
                ),
            )
        )

    sev_rank = {"high": 0, "medium": 1, "low": 2}
    alerts.sort(key=lambda a: sev_rank.get(a.severity, 9))
    return alerts
