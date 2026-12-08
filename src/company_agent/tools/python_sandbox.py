"""受限 AST 安全 Python 财务与统计计算沙箱（L3 核心级注释）。

设计意图（为什么必须建安全计算沙箱，绝不允许 LLM 心算，也绝不能直接用裸 `eval()`？）：
    1. **消除数值幻觉**：大语言模型基于 Next-Token 预测，多位数加减乘除、复合年化增长率（CAGR）、
       杜邦拆解与百分位排名极易出错；所有数值运算必须由 Python 确定性执行；
    2. **杜绝代码注入风险**：直接对 LLM 输出调用 `eval()` / `exec()` 存在严重 RCE（远程代码执行）漏洞
       （如 `__import__('os').system(...)` 或 `().__class__.__bases__[0].__subclasses__()`）；
    3. **AST 白名单递归求值器**：本模块使用 Python 标准库 `ast.parse(..., mode="eval")` 将表达式解析为
       抽象语法树（AST），**严禁属性访问（`ast.Attribute`）、严禁 import、严禁 lambda/循环、限制幂运算指数上限**，
       仅放行纯算术/比较/容器操作与白名单财务函数，既安全又毫秒级响应！

内置企业财务/商业分析专用函数：
    - `yoy_growth(curr, prev)`：同比增长率（返回小数或百分比 `pct=True`）
    - `cagr(start_val, end_val, periods)`：复合年均增长率
    - `safe_div(num, denom, pct=False)`：防除零安全除法
    - `dupont_roe(net_margin, asset_turnover, equity_multiplier)`：杜邦 ROE 三因子乘积
    - `ratio_pct(part, total)`：占比百分比（如研发费用率、研发人员占比）
    - `percentile_rank(val, peers)`：目标企业在同行列表中的分位排名（0–100%）
    - `mean`, `median`, `stdev`, `min`, `max`, `sum`, `round`, `abs`, `sqrt`, `log`, `pow`
"""

from __future__ import annotations

import ast
import math
import operator
import statistics
from dataclasses import dataclass
from typing import Any, Callable, Sequence


@dataclass
class CalcResult:
    """确定性计算沙箱输出结构。"""

    success: bool
    expression: str
    value: Any = None
    formatted: str = ""
    error: str | None = None


def safe_div(num: float, denom: float, pct: bool = False, digits: int = 4) -> float | None:
    """防除零安全除法；当 `pct=True` 时直接返回百分比数值（例如 12.34 表示 12.34%）。"""
    if denom == 0 or denom is None or num is None:
        return None
    res = (float(num) / float(denom)) * (100.0 if pct else 1.0)
    return round(res, digits)


def yoy_growth(curr: float, prev: float, pct: bool = True, digits: int = 2) -> float | None:
    """计算同比增长率 `(curr - prev) / abs(prev)`（默认返回百分比，保留 2 位小数）。"""
    if prev == 0 or prev is None or curr is None:
        return None
    res = ((float(curr) - float(prev)) / abs(float(prev))) * (100.0 if pct else 1.0)
    return round(res, digits)


def cagr(start_val: float, end_val: float, periods: int | float, pct: bool = True, digits: int = 2) -> float | None:
    """计算复合年均增长率 `(end_val / start_val) ** (1 / periods) - 1`。"""
    if periods <= 0 or start_val <= 0 or end_val <= 0:
        return None
    res = ((float(end_val) / float(start_val)) ** (1.0 / float(periods)) - 1.0) * (100.0 if pct else 1.0)
    return round(res, digits)


def ratio_pct(part: float, total: float, digits: int = 2) -> float | None:
    """计算占比百分比（如营业成本率、研发人员占比），默认保留 2 位小数。"""
    return safe_div(part, total, pct=True, digits=digits)


def dupont_roe(
    net_margin: float,
    asset_turnover: float,
    equity_multiplier: float,
    digits: int = 4,
) -> float:
    """杜邦三因子拆解核验：`ROE = 营业净利率 * 总资产周转率 * 权益乘数`。"""
    return round(float(net_margin) * float(asset_turnover) * float(equity_multiplier), digits)


def percentile_rank(val: float, peers: Sequence[float], digits: int = 2) -> float | None:
    """计算目标数值在同行数组中的百分位排名（0–100，越大越靠前）。"""
    clean = [float(x) for x in peers if x is not None and math.isfinite(float(x))]
    if not clean:
        return None
    less_or_eq = sum(1 for x in clean if x <= float(val))
    return round((less_or_eq / len(clean)) * 100.0, digits)


_SAFE_BIN_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}

_SAFE_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Not: operator.not_,
}

_SAFE_CMP_OPS: dict[type[ast.cmpop], Callable[[Any, Any], bool]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}

_SAFE_FUNCTIONS: dict[str, Callable[..., Any]] = {
    # 基础数学与统计
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "len": len,
    "sorted": sorted,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "pow": pow,
    "mean": lambda xs: round(statistics.mean(xs), 6),
    "median": lambda xs: round(statistics.median(xs), 6),
    "stdev": lambda xs: round(statistics.stdev(xs), 6) if len(xs) >= 2 else 0.0,
    # 企业财务与商业分析专用函数
    "safe_div": safe_div,
    "yoy_growth": yoy_growth,
    "cagr": cagr,
    "ratio_pct": ratio_pct,
    "dupont_roe": dupont_roe,
    "percentile_rank": percentile_rank,
}


class SafeEvalError(ValueError):
    """AST 白名单拦截非法表达式时抛出的安全异常。"""


def _eval_node(node: ast.AST, variables: dict[str, Any], depth: int = 0) -> Any:
    """递归求值受限 AST 节点，严禁属性访问、import 及任意代码执行。"""
    if depth > 40:
        raise SafeEvalError("表达式嵌套深度超过安全上限 (40)。")

    if isinstance(node, ast.Expression):
        return _eval_node(node.body, variables, depth + 1)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float, bool, str, type(None))):
            return node.value
        raise SafeEvalError(f"不允许的常量类型: {type(node.value).__name__}")
    if isinstance(node, ast.Name):
        if node.id in variables:
            return variables[node.id]
        if node.id in _SAFE_FUNCTIONS:
            return _SAFE_FUNCTIONS[node.id]
        raise SafeEvalError(f"未定义或不在白名单中的标识符: '{node.id}'")
    if isinstance(node, ast.List):
        return [_eval_node(el, variables, depth + 1) for el in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_eval_node(el, variables, depth + 1) for el in node.elts)
    if isinstance(node, ast.Dict):
        return {
            _eval_node(k, variables, depth + 1): _eval_node(v, variables, depth + 1)
            for k, v in zip(node.keys, node.values)
            if k is not None
        }
    if isinstance(node, ast.UnaryOp):
        op_fn = _SAFE_UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise SafeEvalError(f"不允许的一元运算符: {type(node.op).__name__}")
        return op_fn(_eval_node(node.operand, variables, depth + 1))
    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left, variables, depth + 1)
        right = _eval_node(node.right, variables, depth + 1)
        if isinstance(node.op, ast.Pow):
            # 防止恶意超大指数 DoS（如 9**9**9）
            if isinstance(right, (int, float)) and abs(right) > 100:
                raise SafeEvalError(f"幂运算指数 {right} 超过安全上限 (100)。")
            return left**right
        op_fn = _SAFE_BIN_OPS.get(type(node.op))
        if op_fn is None:
            raise SafeEvalError(f"不允许的二元运算符: {type(node.op).__name__}")
        return op_fn(left, right)
    if isinstance(node, ast.Compare):
        left = _eval_node(node.left, variables, depth + 1)
        for op, comp in zip(node.ops, node.comparators):
            op_fn = _SAFE_CMP_OPS.get(type(op))
            if op_fn is None:
                raise SafeEvalError(f"不允许的比较运算符: {type(op).__name__}")
            right = _eval_node(comp, variables, depth + 1)
            if not op_fn(left, right):
                return False
            left = right
        return True
    if isinstance(node, ast.IfExp):
        cond = _eval_node(node.test, variables, depth + 1)
        return _eval_node(node.body if cond else node.orelse, variables, depth + 1)
    if isinstance(node, ast.Subscript):
        target = _eval_node(node.value, variables, depth + 1)
        slc = _eval_node(node.slice, variables, depth + 1)
        return target[slc]
    if isinstance(node, ast.Call):
        # 仅允许直接按名称调用白名单函数，彻底封杀 obj.method() 属性链逃逸
        if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCTIONS:
            raise SafeEvalError("仅允许调用白名单内的安全数学与财务函数。")
        fn = _SAFE_FUNCTIONS[node.func.id]
        args = [_eval_node(a, variables, depth + 1) for a in node.args]
        kwargs = {kw.arg: _eval_node(kw.value, variables, depth + 1) for kw in node.keywords if kw.arg}
        return fn(*args, **kwargs)

    raise SafeEvalError(f"安全沙箱禁止使用语法节点: {type(node).__name__}")


def run_safe_calc(
    expression: str,
    variables: dict[str, Any] | None = None,
) -> CalcResult:
    """在受限 AST 安全沙箱中求值财务/数学表达式，返回确定性结果。"""
    expr = (expression or "").strip()
    if not expr:
        return CalcResult(success=False, expression=expr, error="计算表达式为空。")
    if len(expr) > 1000:
        return CalcResult(success=False, expression=expr, error="表达式长度超过安全上限 (1000 字符)。")

    try:
        tree = ast.parse(expr, mode="eval")
        val = _eval_node(tree, variables or {})
        if isinstance(val, float):
            if not math.isfinite(val):
                return CalcResult(success=False, expression=expr, error="计算结果为 NaN 或无穷大。")
            formatted = f"{val:,.4f}".rstrip("0").rstrip(".")
        else:
            formatted = str(val)
        return CalcResult(success=True, expression=expr, value=val, formatted=formatted)
    except Exception as exc:
        return CalcResult(success=False, expression=expr, error=f"{type(exc).__name__}: {exc}")
