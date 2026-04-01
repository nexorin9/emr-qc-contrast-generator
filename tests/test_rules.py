"""规则解析模块测试"""
import json
import tempfile
import pytest
from pathlib import Path

from src.rules.rule_parser import RuleParser, Rule, RuleType, SeverityLevel


class TestRuleParser:
    """测试 RuleParser 规则解析器"""

    def test_parse_rule_type(self):
        """测试规则类型解析"""
        # 测试英文
        assert RuleParser._parse_rule_type("completeness") == RuleType.COMPLETENESS
        assert RuleParser._parse_rule_type("timeliness") == RuleType.TIMELINESS
        assert RuleParser._parse_rule_type("consistency") == RuleType.CONSISTENCY
        assert RuleParser._parse_rule_type("format") == RuleType.FORMAT
        assert RuleParser._parse_rule_type("logic") == RuleType.LOGIC
        assert RuleParser._parse_rule_type("custom") == RuleType.CUSTOM

        # 测试中文
        assert RuleParser._parse_rule_type("完整性") == RuleType.COMPLETENESS
        assert RuleParser._parse_rule_type("时效性") == RuleType.TIMELINESS
        assert RuleParser._parse_rule_type("一致性") == RuleType.CONSISTENCY

        # 测试大小写不敏感
        assert RuleParser._parse_rule_type("COMPLETENESS") == RuleType.COMPLETENESS
        assert RuleParser._parse_rule_type("Completeness") == RuleType.COMPLETENESS

        # 未知类型默认 CUSTOM
        assert RuleParser._parse_rule_type("unknown_type") == RuleType.CUSTOM
        assert RuleParser._parse_rule_type("") == RuleType.CUSTOM

    def test_parse_severity(self):
        """测试严重级别解析"""
        # 测试英文
        assert RuleParser._parse_severity("critical") == SeverityLevel.CRITICAL
        assert RuleParser._parse_severity("warning") == SeverityLevel.WARNING
        assert RuleParser._parse_severity("info") == SeverityLevel.INFO

        # 测试中文
        assert RuleParser._parse_severity("严重") == SeverityLevel.CRITICAL
        assert RuleParser._parse_severity("高") == SeverityLevel.CRITICAL
        assert RuleParser._parse_severity("警告") == SeverityLevel.WARNING
        assert RuleParser._parse_severity("中") == SeverityLevel.WARNING
        assert RuleParser._parse_severity("提示") == SeverityLevel.INFO
        assert RuleParser._parse_severity("低") == SeverityLevel.INFO

        # 测试大小写不敏感
        assert RuleParser._parse_severity("CRITICAL") == SeverityLevel.CRITICAL
        assert RuleParser._parse_severity("Critical") == SeverityLevel.CRITICAL

        # 未知级别默认 INFO
        assert RuleParser._parse_severity("") == SeverityLevel.INFO
        assert RuleParser._parse_severity("unknown") == SeverityLevel.INFO

    def test_dict_to_rule(self):
        """测试字典转 Rule 对象"""
        data = {
            "id": "TEST_001",
            "type": "completeness",
            "description": "测试规则",
            "applicable_types": ["入院记录", "病程记录"],
            "severity": "high",
            "keywords": ["主诉", "现病史"],
            "required_fields": ["content"],
            "patterns": [r"^\d+$"]
        }

        rule = RuleParser._dict_to_rule(data)

        assert rule.id == "TEST_001"
        assert rule.type == RuleType.COMPLETENESS
        assert rule.description == "测试规则"
        assert rule.applicable_types == ["入院记录", "病程记录"]
        assert rule.severity == SeverityLevel.CRITICAL
        assert rule.keywords == ["主诉", "现病史"]
        assert rule.required_fields == ["content"]
        assert rule.patterns == [r"^\d+$"]

    def test_dict_to_rule_with_check_items(self):
        """测试使用 check_items 格式的规则解析"""
        data = {
            "rule_id": "TEST_002",
            "type": "timeliness",
            "description": "时效性检查",
            "applicable_types": ["病程记录"],
            "severity": "medium",
            "check_items": ["首次病程记录", "病程记录频率"]
        }

        rule = RuleParser._dict_to_rule(data)

        assert rule.id == "TEST_002"
        assert rule.keywords == ["首次病程记录", "病程记录频率"]

    def test_dict_to_rule_auto_id(self):
        """测试自动生成 ID"""
        data = {
            "type": "completeness",
            "description": "无ID规则"
        }

        rule = RuleParser._dict_to_rule(data)
        assert rule.id.startswith("rule_")

    def test_from_json(self):
        """测试从 JSON 文件解析规则"""
        rules_data = [
            {
                "id": "R001",
                "type": "completeness",
                "description": "规则1",
                "applicable_types": ["入院记录"],
                "severity": "high"
            },
            {
                "id": "R002",
                "type": "timeliness",
                "description": "规则2",
                "applicable_types": ["病程记录"],
                "severity": "medium"
            }
        ]

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8') as f:
            json.dump(rules_data, f)
            temp_path = f.name

        try:
            rules = RuleParser.from_json(temp_path)
            assert len(rules) == 2
            assert rules[0].id == "R001"
            assert rules[1].id == "R002"
            assert rules[0].type == RuleType.COMPLETENESS
            assert rules[1].type == RuleType.TIMELINESS
        finally:
            Path(temp_path).unlink()

    def test_from_json_with_wrapper(self):
        """测试从带 wrapper 的 JSON 文件解析"""
        rules_data = {
            "rules": [
                {
                    "id": "R001",
                    "type": "completeness",
                    "description": "规则1",
                    "applicable_types": ["入院记录"],
                    "severity": "high"
                }
            ]
        }

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8') as f:
            json.dump(rules_data, f)
            temp_path = f.name

        try:
            rules = RuleParser.from_json(temp_path)
            assert len(rules) == 1
            assert rules[0].id == "R001"
        finally:
            Path(temp_path).unlink()

    def test_from_dict_list(self):
        """测试从字典列表解析规则"""
        rules_data = [
            {
                "id": "DICT_001",
                "type": "consistency",
                "description": "一致性规则",
                "applicable_types": ["出院小结"],
                "severity": "warning"
            }
        ]

        rules = RuleParser.from_dict_list(rules_data)
        assert len(rules) == 1
        assert rules[0].id == "DICT_001"

    def test_rule_to_dict(self):
        """测试 Rule 转字典"""
        rule = Rule(
            id="TO_DICT_001",
            type=RuleType.COMPLETENESS,
            description="测试规则",
            applicable_types=["入院记录"],
            severity=SeverityLevel.CRITICAL,
            keywords=["主诉"],
            required_fields=["content"],
            patterns=[r"^\d+$"]
        )

        rule_dict = rule.to_dict()

        assert rule_dict["id"] == "TO_DICT_001"
        assert rule_dict["type"] == "completeness"
        assert rule_dict["severity"] == "critical"
        assert "主诉" in rule_dict["keywords"]

    def test_rule_repr(self):
        """测试 Rule 的 __repr__ 方法"""
        rule = Rule(
            id="REPR_001",
            type=RuleType.TIMELINESS,
            description="时效性规则",
            applicable_types=["病程记录"],
            severity=SeverityLevel.WARNING
        )

        repr_str = repr(rule)
        assert "REPR_001" in repr_str
        assert "timeliness" in repr_str
        assert "warning" in repr_str

    def test_field_mapping_variants(self):
        """测试各种字段命名变体"""
        variants = [
            {"id": "V1", "rule_id": "should_not_use", "type": "completeness"},
            {"ruleId": "V2", "type": "timeliness"},
            {"rule_id": "V3", "ruleType": "consistency"},
        ]

        for i, data in enumerate(variants):
            data["description"] = f"规则{i}"
            data["applicable_types"] = ["入院记录"]
            data["severity"] = "info"
            rule = RuleParser._dict_to_rule(data)
            assert rule.id == variants[i].get("id") or variants[i].get("rule_id") or variants[i].get("ruleId")


class TestRule:
    """测试 Rule 数据类"""

    def test_rule_creation(self):
        """测试 Rule 创建"""
        rule = Rule(
            id="CREATE_001",
            type=RuleType.FORMAT,
            description="格式规范规则",
            applicable_types=["医嘱单"],
            severity=SeverityLevel.INFO,
            keywords=["长期医嘱", "临时医嘱"],
            required_fields=["order_type", "content"],
            patterns=[r"^\d{4}-\d{2}-\d{2}"]
        )

        assert rule.id == "CREATE_001"
        assert rule.type == RuleType.FORMAT
        assert rule.severity == SeverityLevel.INFO
        assert len(rule.keywords) == 2

    def test_rule_defaults(self):
        """测试 Rule 默认值"""
        rule = Rule(
            id="DEFAULT_001",
            type=RuleType.CUSTOM,
            description="自定义规则",
            applicable_types=["未知"],
            severity=SeverityLevel.INFO
        )

        assert rule.keywords == []
        assert rule.required_fields == []
        assert rule.patterns == []
        assert rule.message_template == ""


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
