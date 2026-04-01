"""规则匹配引擎：根据病历类型返回适用规则列表"""
from typing import List, Optional, Dict
from .rule_parser import Rule, RuleType, SeverityLevel


class RuleEngine:
    """规则匹配引擎"""

    def __init__(self, rules: List[Rule]):
        """初始化规则引擎

        Args:
            rules: 规则列表
        """
        self.rules = rules
        self._rules_by_type: Dict[str, List[Rule]] = {}
        self._build_index()

    def _build_index(self) -> None:
        """构建病历类型到规则的索引，加速查询"""
        for rule in self.rules:
            for record_type in rule.applicable_types:
                if record_type not in self._rules_by_type:
                    self._rules_by_type[record_type] = []
                self._rules_by_type[record_type].append(rule)

    def get_applicable_rules(self, record_type: str) -> List[Rule]:
        """获取指定病历类型适用的所有规则

        Args:
            record_type: 病历类型（如"入院记录"、"病程记录"等）

        Returns:
            适用规则列表（按严重级别降序排列）
        """
        applicable = self._rules_by_type.get(record_type, [])
        # 按严重级别排序：critical > warning > info
        severity_order = {
            SeverityLevel.CRITICAL: 0,
            SeverityLevel.WARNING: 1,
            SeverityLevel.INFO: 2
        }
        return sorted(applicable, key=lambda r: severity_order.get(r.severity, 3))

    def get_rules_by_type(self, rule_type: RuleType) -> List[Rule]:
        """获取指定规则类型的所有规则

        Args:
            rule_type: 规则类型

        Returns:
            规则列表
        """
        return [r for r in self.rules if r.type == rule_type]

    def get_rules_by_severity(self, severity: SeverityLevel) -> List[Rule]:
        """获取指定严重级别的所有规则

        Args:
            severity: 严重级别

        Returns:
            规则列表
        """
        return [r for r in self.rules if r.severity == severity]

    def get_rule_by_id(self, rule_id: str) -> Optional[Rule]:
        """根据 ID 获取规则

        Args:
            rule_id: 规则 ID

        Returns:
            规则对象，若不存在返回 None
        """
        for rule in self.rules:
            if rule.id == rule_id:
                return rule
        return None

    def filter_rules(
        self,
        record_type: Optional[str] = None,
        rule_type: Optional[RuleType] = None,
        severity: Optional[SeverityLevel] = None
    ) -> List[Rule]:
        """多条件过滤规则

        Args:
            record_type: 病历类型（可选）
            rule_type: 规则类型（可选）
            severity: 严重级别（可选）

        Returns:
            满足条件的规则列表
        """
        result = self.rules

        if record_type:
            result = [r for r in result if record_type in r.applicable_types]

        if rule_type:
            result = [r for r in result if r.type == rule_type]

        if severity:
            result = [r for r in result if r.severity == severity]

        return result

    def get_statistics(self) -> Dict[str, int]:
        """获取规则统计信息

        Returns:
            统计字典 {规则类型: 数量}
        """
        stats = {}
        for rule in self.rules:
            type_name = rule.type.value
            stats[type_name] = stats.get(type_name, 0) + 1
        return stats
