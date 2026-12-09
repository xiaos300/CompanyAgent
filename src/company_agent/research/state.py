"""Phase 8 Deep Research 多专家并行尽调状态契约（L2 业务级注释）。

设计要点：
    1. 使用 `Annotated[list[dict[str, Any]], operator.add]` 作为 LangGraph `Send` 并行分支的归约器（Reducer），
       确保 4 位并行专家的 `ExpertFinding` 在汇总阶段无锁合并、不互相覆盖；
    2. 强类型 Pydantic 模型约束专家产出与反方矛盾审计清单，杜绝长报告合成时的二次数字漂移。
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

from pydantic import BaseModel, Field


class ResearchSubTask(BaseModel):
    """可供用户在 Human-in-the-Loop 阶段勾选或编辑的尽调子课题。"""

    expert_id: Literal["financial", "talent", "spatial", "annual_methodology"]
    title: str
    focus_question: str
    enabled: bool = True


class ExpertFinding(BaseModel):
    """单个领域专家的结构化尽调产出（绑定定量指标、沙箱计算与引用，防总编二次幻觉）。"""

    expert_id: str
    expert_name: str
    title: str
    summary: str
    key_metrics: dict[str, Any] = Field(default_factory=dict)
    findings: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    tokens: int = 0


class ContradictionAlert(BaseModel):
    """反方风控专家（Rule + LLM Critic）识别的跨源矛盾或高危异常信号。"""

    rule_id: str = "llm_critic"
    severity: Literal["high", "medium", "low"] = "medium"
    title: str
    signal_a: str
    signal_b: str
    interpretation: str
    verification_question: str = ""


class DeepResearchState(TypedDict, total=False):
    """贯穿 LangGraph Deep Research 并行状态机的共享状态。"""

    # 输入参数
    thread_id: str
    company_query: str
    perspective: str  # 投资尽调 | 商务合作尽调 | 竞品对标尽调
    start_year: int
    end_year: int
    custom_focus: str
    active_doc_ids: list[str]

    # Node 1: 主体解析与默认大纲
    company_profile: dict[str, Any]
    outline: list[dict[str, Any]]

    # Node 2: HITL 确认后的执行大纲
    approved_tasks: list[dict[str, Any]]
    custom_instructions: str

    # Node 3 (Send 并行扇出): 使用 operator.add 自动归约多位专家的并发结果
    expert_findings: Annotated[list[dict[str, Any]], operator.add]
    raw_chart_data: Annotated[list[dict[str, Any]], operator.add]
    all_citations: Annotated[list[str], operator.add]

    # Node 4: 反方风控与跨源矛盾审计 Critic
    contradictions: list[dict[str, Any]]
    critic_summary: str
    due_diligence_questions: list[str]

    # Node 5: 最终成品尽调报告与性能观测
    final_markdown: str
    final_html: str
    metrics_summary: dict[str, Any]
    total_tokens: int
    started_at_monotonic: float
