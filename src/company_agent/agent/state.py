"""LangGraph Agentic RAG 状态定义与响应数据结构（L2 业务级注释）。

核心职责：
    1. 定义贯穿 LangGraph `StateGraph` 全部 5 个节点的共享状态 `AgentState`；
    2. 定义 Planner 节点输出的强类型结构化执行计划 `ExecutionPlan`（Pydantic 校验防字段漂移）；
    3. 定义面向调用方 / FastAPI / 评测系统的标准化最终返回 `AgentResponse`（含答案、引用溯源、完整思考轨迹与耗时）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field


class ExecutionPlan(BaseModel):
    """Planner 节点生成的结构化多源路由与工具调度计划。"""

    query_type: Literal[
        "simple_lookup",      # 简单年报/基础信息查找
        "financial_analysis", # 财务健康度与跨年指标分析
        "talent_spatial",     # 人才招聘与空间布局分析
        "deep_decision",      # 多源综合商业决策/深度诊断
        "capability_intro",   # 问候语或询问系统身份、功能与数据覆盖范围
        "out_of_domain",      # 越界请求（如写通用代码/排序算法、闲聊、天气、娱乐等）
    ] = "deep_decision"
    use_methodology_rag: bool = False
    methodology_query: str = ""
    use_annual_report_rag: bool = False
    annual_report_query: str = ""
    use_recruitment_tool: bool = False
    use_spatial_tool: bool = False
    use_text_to_sql: bool = False
    sql_question: str = ""
    needs_calculation: bool = False
    start_year: int = 2019
    end_year: int = 2024
    reasoning: str = ""


class CalcSpec(BaseModel):
    """待交给 Python AST 安全沙箱执行的计算任务声明。"""

    label: str
    expression: str
    variables: dict[str, Any] = Field(default_factory=dict)


class CRAGGrade(BaseModel):
    """CRAG 证据反思评估节点的输出契约。"""

    is_sufficient: bool = True
    confidence: float = 0.8
    missing_info: str = ""
    rewritten_annual_query: str = ""
    calculations: list[CalcSpec] = Field(default_factory=list)
    verification_notes: str = ""


class AgentState(TypedDict, total=False):
    """LangGraph 状态机流转状态（所有节点按约定增量更新对应字段）。"""

    # 输入与配置
    question: str
    chat_history: list[dict[str, str]]
    active_doc_ids: list[str]
    max_retries: int
    retry_count: int

    # Node 1: 实体解析与规划
    resolved_companies: list[dict[str, Any]]
    plan: dict[str, Any]

    # Node 2 & Node 4: 多源证据池
    methodology_docs: list[dict[str, Any]]
    annual_report_docs: list[dict[str, Any]]
    user_doc_chunks: list[dict[str, Any]]
    user_doc_audits: list[dict[str, Any]]
    recruitment_profiles: list[dict[str, Any]]
    spatial_profiles: list[dict[str, Any]]
    sql_result: dict[str, Any] | None

    # Node 3: CRAG 评估与安全计算结果
    crag_grade: dict[str, Any]
    calc_results: list[dict[str, Any]]

    # Node 5: 最终输出与全链路可观测性
    citations: list[str]
    final_answer: str
    trace: list[dict[str, Any]]
    total_tokens: int


@dataclass
class AgentResponse:
    """对外暴露的 Agentic RAG 完整执行结果对象。"""

    question: str
    answer: str
    query_type: str
    resolved_companies: list[dict[str, Any]] = field(default_factory=list)
    plan: dict[str, Any] = field(default_factory=dict)
    citations: list[str] = field(default_factory=list)
    sql_executed: str | None = None
    calc_results: list[dict[str, Any]] = field(default_factory=list)
    retry_count: int = 0
    trace: list[dict[str, Any]] = field(default_factory=list)
    total_tokens: int = 0
    latency_ms: float = 0.0
