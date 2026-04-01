"""质控规则数据模型和解析器"""
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import List, Optional, Dict, Any, Union
import json
import yaml

from .rule_dsl import (
    RuleDSLParser,
    CustomRule,
    DSLCondition,
    DSLOperator,
    parse_dsl_file
)


class RuleType(Enum):
    """规则类型枚举"""
    COMPLETENESS = "completeness"           # 完整性检查
    TIMELINESS = "timeliness"                # 时效性检查
    CONSISTENCY = "consistency"             # 一致性检查
    FORMAT = "format"                        # 格式规范检查
    LOGIC = "logic"                          # 逻辑合理性检查
    CUSTOM = "custom"                        # 自定义规则


class SeverityLevel(Enum):
    """严重级别枚举"""
    CRITICAL = "critical"    # 严重（必须修复）
    WARNING = "warning"     # 警告（建议修复）
    INFO = "info"           # 提示（参考）


@dataclass
class Rule:
    """质控规则数据类"""
    id: str                           # 规则唯一标识
    type: RuleType                     # 规则类型
    description: str                   # 规则描述（人类可读）
    applicable_types: List[str]        # 适用的病历类型列表
    severity: SeverityLevel            # 严重级别
    keywords: List[str] = field(default_factory=list)      # 关键词列表（用于匹配）
    required_fields: List[str] = field(default_factory=list) # 必填字段列表
    patterns: List[str] = field(default_factory=list)       # 正则表达式模式列表
    message_template: str = ""        # 违规提示模板

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "id": self.id,
            "type": self.type.value,
            "description": self.description,
            "applicable_types": self.applicable_types,
            "severity": self.severity.value,
            "keywords": self.keywords,
            "required_fields": self.required_fields,
            "patterns": self.patterns,
            "message_template": self.message_template
        }

    def __repr__(self) -> str:
        return (f"Rule(id={self.id!r}, type={self.type.value}, "
                f"severity={self.severity.value}, description={self.description!r})")


class RuleParser:
    """规则解析器：从 JSON/YAML 文件解析为 Rule 对象列表"""

    # 字段映射（支持多种命名方式）
    FIELD_MAPPING = {
        "id": ["id", "rule_id", "ruleId"],
        "type": ["type", "rule_type", "ruleType"],
        "description": ["description", "desc"],
        "applicable_types": ["applicable_types", "applicableTypes", "applies_to", "appliesTo"],
        "severity": ["severity", "level", "priority"],
        "keywords": ["keywords", "keys", "check_items", "checkItems"],
        "required_fields": ["required_fields", "requiredFields", "required"],
        "patterns": ["patterns", "regex", "rules"],
        "message_template": ["message_template", "messageTemplate", "template"]
    }

    @staticmethod
    def _parse_rule_type(value: str) -> RuleType:
        """解析规则类型"""
        if not value:
            return RuleType.CUSTOM

        # 支持中文描述
        type_mapping = {
            "完整性": RuleType.COMPLETENESS,
            "completeness": RuleType.COMPLETENESS,
            "complete": RuleType.COMPLETENESS,
            "时效性": RuleType.TIMELINESS,
            "timeliness": RuleType.TIMELINESS,
            "timely": RuleType.TIMELINESS,
            "一致性": RuleType.CONSISTENCY,
            "consistency": RuleType.CONSISTENCY,
            "consistent": RuleType.CONSISTENCY,
            "格式": RuleType.FORMAT,
            "format": RuleType.FORMAT,
            "规范性": RuleType.FORMAT,
            "逻辑": RuleType.LOGIC,
            "logic": RuleType.LOGIC,
            "自定义": RuleType.CUSTOM,
            "custom": RuleType.CUSTOM,
        }

        # 尝试直接映射
        value_lower = value.lower()
        for key, rule_type in type_mapping.items():
            if key.lower() == value_lower:
                return rule_type

        try:
            return RuleType(value)
        except ValueError:
            return RuleType.CUSTOM

    @staticmethod
    def _parse_severity(value: str) -> SeverityLevel:
        """解析严重级别"""
        if not value:
            return SeverityLevel.INFO

        # 支持中文和高/中/低映射
        severity_mapping = {
            "严重": SeverityLevel.CRITICAL,
            "高": SeverityLevel.CRITICAL,
            "critical": SeverityLevel.CRITICAL,
            "high": SeverityLevel.CRITICAL,
            "warning": SeverityLevel.WARNING,
            "警告": SeverityLevel.WARNING,
            "中": SeverityLevel.WARNING,
            "medium": SeverityLevel.WARNING,
            "info": SeverityLevel.INFO,
            "低": SeverityLevel.INFO,
            "low": SeverityLevel.INFO,
            "提示": SeverityLevel.INFO,
        }

        value_lower = value.lower()
        for key, level in severity_mapping.items():
            if key.lower() == value_lower:
                return level

        try:
            return SeverityLevel(value)
        except ValueError:
            return SeverityLevel.INFO

    @classmethod
    def _get_field(cls, data: Dict[str, Any], field: str, default: Any = None) -> Any:
        """从字典中获取字段，支持多种命名方式"""
        for key in cls.FIELD_MAPPING.get(field, [field]):
            if key in data:
                return data[key]
        return default

    @classmethod
    def _dict_to_rule(cls, data: Dict[str, Any]) -> Rule:
        """将字典转换为 Rule 对象"""
        # 获取 ID（优先使用 id 或 rule_id）
        rule_id = cls._get_field(data, "id", "")
        if not rule_id:
            # 生成默认 ID
            rule_id = f"rule_{hash(str(data)) % 10000}"

        # 处理关键词（支持 check_items 格式）
        keywords = cls._get_field(data, "keywords", [])
        if not keywords and "check_items" in data:
            keywords = data["check_items"]

        return Rule(
            id=str(rule_id),
            type=cls._parse_rule_type(cls._get_field(data, "type", "custom")) or RuleType.CUSTOM,
            description=cls._get_field(data, "description", ""),
            applicable_types=cls._get_field(data, "applicable_types", []),
            severity=cls._parse_severity(cls._get_field(data, "severity", "info")),
            keywords=keywords if isinstance(keywords, list) else [],
            required_fields=cls._get_field(data, "required_fields", []),
            patterns=cls._get_field(data, "patterns", []),
            message_template=cls._get_field(data, "message_template", "")
        )

    @classmethod
    def from_json(cls, file_path: str) -> List[Rule]:
        """从 JSON 文件解析规则"""
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        rules = data if isinstance(data, list) else data.get("rules", [])
        return [cls._dict_to_rule(r) for r in rules]

    @classmethod
    def from_yaml(cls, file_path: str) -> List[Rule]:
        """从 YAML 文件解析规则"""
        with open(file_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        rules = data if isinstance(data, list) else data.get("rules", [])
        return [cls._dict_to_rule(r) for r in rules]

    @classmethod
    def from_dict_list(cls, rules_data: List[Dict[str, Any]]) -> List[Rule]:
        """从字典列表解析规则"""
        return [cls._dict_to_rule(r) for r in rules_data]

    @classmethod
    def from_custom_dsl(cls, file_path: str) -> List[Rule]:
        """从自定义 DSL 文件解析规则

        DSL 支持格式:
            - id: CUSTOM_001
              description: 入院记录必须包含主诉和现病史
              applicable_types: 入院记录
              severity: high
              condition:
                AND:
                  - FIELD_EXISTS: content
                  - CONTAINS: content, "主诉"
                  - CONTAINS: content, "现病史"

            - id: CUSTOM_002
              description: 诊断编码必须符合 ICD-10 格式
              applicable_types: 出院小结,病案首页
              severity: warning
              condition:
                REGEX_MATCH: diagnosis, "^[A-Z][0-9]{2}(\\.[0-9]{1,2})?$"
        """
        custom_rules = parse_dsl_file(file_path)
        return cls._custom_rules_to_rules(custom_rules)

    @classmethod
    def _custom_rules_to_rules(cls, custom_rules: List[CustomRule]) -> List[Rule]:
        """将 CustomRule 列表转换为 Rule 列表"""
        rules = []
        for cr in custom_rules:
            # 将 DSL 条件转换为关键词/模式（用于相似度比较）
            keywords = []
            patterns = []
            required_fields = []

            _extract_dsl_to_rule_parts(cr.condition, keywords, patterns, required_fields)

            rule = Rule(
                id=cr.id,
                type=RuleType.CUSTOM,
                description=cr.description,
                applicable_types=cr.applicable_types,
                severity=cls._parse_severity(cr.severity),
                keywords=keywords,
                required_fields=required_fields,
                patterns=patterns,
                message_template=cr.message_template
            )
            rules.append(rule)
        return rules


def _extract_dsl_to_rule_parts(
    condition: DSLCondition,
    keywords: List[str],
    patterns: List[str],
    required_fields: List[str]
) -> None:
    """递归提取 DSL 条件中的关键词、模式和必填字段"""
    if condition.operator == DSLOperator.FIELD_EXISTS:
        if condition.field_name:
            required_fields.append(condition.field_name)

    elif condition.operator == DSLOperator.CONTAINS:
        if condition.field_name and condition.value:
            required_fields.append(condition.field_name)
            if condition.value not in keywords:
                keywords.append(condition.value)

    elif condition.operator == DSLOperator.REGEX_MATCH:
        if condition.field_name:
            required_fields.append(condition.field_name)
        if condition.value:
            patterns.append(condition.value)

    elif condition.operator in (DSLOperator.AND, DSLOperator.OR):
        for sub in condition.conditions:
            _extract_dsl_to_rule_parts(sub, keywords, patterns, required_fields)

    elif condition.operator == DSLOperator.NOT:
        for sub in condition.conditions:
            _extract_dsl_to_rule_parts(sub, keywords, patterns, required_fields)
