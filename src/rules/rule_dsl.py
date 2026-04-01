"""自定义规则 DSL 解析器

支持简单条件表达式：
- FIELD_EXISTS: 字段是否存在
- CONTAINS: 字段是否包含关键词
- REGEX_MATCH: 字段是否匹配正则表达式
- AND/OR/NOT: 条件组合

DSL 语法示例（YAML 格式）：
  - id: CUSTOM_001
    description: 入院记录必须包含主诉和现病史
    applicable_types: 入院记录
    severity: critical
    condition:
      operator: AND
      conditions:
        - operator: FIELD_EXISTS
          field_name: content
        - operator: CONTAINS
          field_name: content
          value: "主诉"
        - operator: CONTAINS
          field_name: content
          value: "现病史"
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Dict, Any
import yaml
import re


class DSLOperator(Enum):
    """DSL 操作符"""
    FIELD_EXISTS = "FIELD_EXISTS"
    CONTAINS = "CONTAINS"
    REGEX_MATCH = "REGEX_MATCH"
    AND = "AND"
    OR = "OR"
    NOT = "NOT"


@dataclass
class DSLCondition:
    """DSL 条件表达式"""
    operator: DSLOperator
    field_name: str | None = None
    value: Any | None = None
    conditions: list = field(default_factory=list)  # 用于 AND/OR/NOT

    def __repr__(self) -> str:
        if self.operator in (DSLOperator.AND, DSLOperator.OR, DSLOperator.NOT):
            return f"DSLCondition({self.operator.value}, conditions={self.conditions})"
        return f"DSLCondition({self.operator.value}, field_name={self.field_name!r}, value={self.value!r})"


@dataclass
class CustomRule:
    """自定义规则数据类"""
    id: str
    description: str
    applicable_types: List[str]
    severity: str
    condition: DSLCondition
    message_template: str = ""


class DSLParseError(Exception):
    """DSL 解析错误"""
    pass


def _parse_operator(value: str) -> DSLOperator:
    """解析操作符字符串"""
    if not value:
        return DSLOperator.FIELD_EXISTS

    value_upper = value.upper()
    try:
        return DSLOperator(value_upper)
    except ValueError:
        return DSLOperator.FIELD_EXISTS


def _dict_to_condition(data: Dict[str, Any]) -> DSLCondition:
    """将字典转换为 DSLCondition 对象"""
    operator_str = data.get("operator", "FIELD_EXISTS")
    operator = _parse_operator(operator_str)

    field_name = data.get("field_name") or data.get("field")
    value = data.get("value")

    # 解析子条件（用于 AND/OR/NOT）
    conditions_data = data.get("conditions", [])
    conditions = [_dict_to_condition(c) for c in conditions_data] if conditions_data else []

    return DSLCondition(
        operator=operator,
        field_name=field_name,
        value=value,
        conditions=conditions
    )


def _dict_to_custom_rule(data: Dict[str, Any]) -> CustomRule:
    """将字典转换为 CustomRule 对象"""
    rule_id = data.get("id", "")
    description = data.get("description", "")

    # 解析 applicable_types
    applicable_types_raw = data.get("applicable_types", "")
    if isinstance(applicable_types_raw, str):
        applicable_types = [t.strip() for t in applicable_types_raw.split(",") if t.strip()]
    elif isinstance(applicable_types_raw, list):
        applicable_types = applicable_types_raw
    else:
        applicable_types = []

    severity = data.get("severity", "info")
    message = data.get("message", "")

    # 解析 condition
    condition_data = data.get("condition", {})
    condition = _dict_to_condition(condition_data)

    return CustomRule(
        id=rule_id,
        description=description,
        applicable_types=applicable_types,
        severity=severity,
        condition=condition,
        message_template=message
    )


class RuleDSLParser:
    """规则 DSL 解析器（基于 YAML 格式）"""

    @staticmethod
    def parse(content: str) -> List[CustomRule]:
        """解析 DSL 文本为自定义规则列表"""
        data = yaml.safe_load(content)
        if not data:
            return []

        rules = []
        for item in data:
            if isinstance(item, dict) and "id" in item:
                try:
                    rule = _dict_to_custom_rule(item)
                    rules.append(rule)
                except Exception as e:
                    print(f"Warning: Failed to parse rule {item.get('id', 'unknown')}: {e}")

        return rules

    @staticmethod
    def parse_file(file_path: str) -> List[CustomRule]:
        """从文件解析 DSL 规则"""
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
        return RuleDSLParser.parse(content)


class DSLEvaluator:
    """DSL 条件评估器"""

    def __init__(self, try_re2: bool = True):
        self._try_re2 = try_re2
        self._re2_available = False
        if try_re2:
            try:
                import re2
                self._re2_available = True
                self._re_module = re2
            except ImportError:
                self._re_module = re
                self._re2_available = False

    def evaluate(self, condition: DSLCondition, record: Dict[str, Any]) -> bool:
        """评估条件是否满足"""
        op = condition.operator

        if op == DSLOperator.FIELD_EXISTS:
            field = condition.field_name or "content"
            return field in record and bool(record[field])

        elif op == DSLOperator.CONTAINS:
            field = condition.field_name or "content"
            value = condition.value
            if field in record:
                text = str(record[field])
                return value in text
            return False

        elif op == DSLOperator.REGEX_MATCH:
            field = condition.field_name or "content"
            pattern = condition.value
            if field in record:
                text = str(record[field])
                try:
                    if self._re2_available:
                        return bool(self._re_module.match(pattern, text))
                    else:
                        return bool(re.search(pattern, text))
                except re.error:
                    return False
            return False

        elif op == DSLOperator.AND:
            return all(self.evaluate(c, record) for c in condition.conditions)

        elif op == DSLOperator.OR:
            return any(self.evaluate(c, record) for c in condition.conditions)

        elif op == DSLOperator.NOT:
            if condition.conditions:
                return not self.evaluate(condition.conditions[0], record)
            return True

        return False

    def get_violations(self, condition: DSLCondition, record: Dict[str, Any]) -> List[str]:
        """获取不满足的条件列表"""
        violations = []
        self._collect_violations(condition, record, violations)
        return violations

    def _collect_violations(self, condition: DSLCondition, record: Dict[str, Any], violations: List[str]) -> None:
        """递归收集违规条件"""
        op = condition.operator

        if op == DSLOperator.FIELD_EXISTS:
            field = condition.field_name or "content"
            if not (field in record and bool(record[field])):
                violations.append(f"缺少必填字段: {field}")

        elif op == DSLOperator.CONTAINS:
            field = condition.field_name or "content"
            value = condition.value
            if field in record:
                text = str(record[field])
                if value not in text:
                    violations.append(f"字段 {field} 未包含关键词: {value}")
            else:
                violations.append(f"字段 {field} 不存在或为空")

        elif op == DSLOperator.REGEX_MATCH:
            field = condition.field_name or "content"
            pattern = condition.value
            if field in record:
                text = str(record[field])
                try:
                    if self._re2_available:
                        matched = bool(self._re_module.match(pattern, text))
                    else:
                        matched = bool(re.search(pattern, text))
                    if not matched:
                        violations.append(f"字段 {field} 不匹配正则: {pattern}")
                except re.error as e:
                    violations.append(f"正则表达式错误: {pattern} - {e}")
            else:
                violations.append(f"字段 {field} 不存在或为空")

        elif op == DSLOperator.AND:
            for c in condition.conditions:
                self._collect_violations(c, record, violations)

        elif op == DSLOperator.OR:
            # OR 条件下，只要有一个满足就不违规
            if not self.evaluate(condition, record):
                violations.append(f"OR 条件均不满足")

        elif op == DSLOperator.NOT:
            if condition.conditions and self.evaluate(condition.conditions[0], record):
                violations.append(f"NOT 条件被满足（应该不满足）: {condition.conditions[0]}")


def parse_dsl_file(file_path: str) -> List[CustomRule]:
    """从文件解析 DSL 规则"""
    return RuleDSLParser.parse_file(file_path)


def evaluate_record(record: Dict[str, Any], rules: List[CustomRule]) -> Dict[str, Any]:
    """评估单条病历记录，返回违规信息"""
    evaluator = DSLEvaluator()
    results = []

    for rule in rules:
        is_valid = evaluator.evaluate(rule.condition, record)
        violations = [] if is_valid else evaluator.get_violations(rule.condition, record)
        results.append({
            "rule_id": rule.id,
            "description": rule.description,
            "passed": is_valid,
            "violations": violations,
            "message": rule.message_template if not is_valid else ""
        })

    return {
        "record_id": record.get("id", record.get("patient_id", "")),
        "results": results,
        "overall_passed": all(r["passed"] for r in results)
    }