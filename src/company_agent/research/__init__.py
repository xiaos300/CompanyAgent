"""Phase 8 Deep Research 多专家并行尽调引擎（LangGraph Send + HITL + Critic + 报告导出）。"""

from company_agent.research.contradiction_rules import detect_deterministic_contradictions
from company_agent.research.graph import DeepResearchOrchestrator
from company_agent.research.report_exporter import render_standalone_html_report
from company_agent.research.state import ContradictionAlert, DeepResearchState, ExpertFinding, ResearchSubTask

__all__ = [
    "ContradictionAlert",
    "DeepResearchOrchestrator",
    "DeepResearchState",
    "ExpertFinding",
    "ResearchSubTask",
    "detect_deterministic_contradictions",
    "render_standalone_html_report",
]
