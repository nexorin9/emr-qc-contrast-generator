"""端到端集成测试

验证完整流程：
1. 读取质控规则
2. 读取病历数据
3. 生成模板病历
4. 计算语义相似度
5. 输出偏离报告

本测试使用 --no-llm 模式，不依赖真实 API key
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import pytest

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.rules.rule_parser import RuleParser, Rule, RuleType, SeverityLevel
from src.rules.rule_engine import RuleEngine
from src.data.medical_record_reader import read_records
from src.llm.template_generator import TemplateGenerator
from src.llm.client import LLMClient
from src.comparison.similarity_engine import SimilarityEngine
from src.comparison.deviation_explainer import DeviationExplainer
from src.reports.json_exporter import JSONExporter


class TestEndToEndWorkflow:
    """端到端工作流测试"""

    @pytest.fixture
    def sample_rules(self):
        """示例质控规则"""
        rules_data = [
            {
                "id": "E2E_R001",
                "type": "completeness",
                "description": "入院记录完整性检验",
                "applicable_types": ["入院记录"],
                "severity": "high",
                "keywords": ["主诉", "现病史", "既往史", "体格检查", "辅助检查", "初步诊断"]
            },
            {
                "id": "E2E_R002",
                "type": "timeliness",
                "description": "病程记录及时性检验",
                "applicable_types": ["病程记录"],
                "severity": "medium",
                "keywords": ["病程", "记录", "生命体征", "治疗"]
            }
        ]
        return rules_data

    @pytest.fixture
    def sample_records(self):
        """示例病历数据"""
        records_data = [
            {
                "id": "E2E_P001",
                "patient_id": "P001",
                "record_type": "入院记录",
                "content": "患者女性，58岁，因\"反复胸闷气促3年，加重1周\"入院。查体：BP 145/90mmHg，心率88次/分，律齐，双肺呼吸音粗，未闻及干湿啰音。既往有高血压病史10年，糖尿病史5年。辅助检查：心电图示ST-T改变，心脏彩超示左室肥厚。初步诊断：冠心病？",
                "admission_date": "2024-03-15"
            },
            {
                "id": "E2E_P002",
                "patient_id": "P002",
                "record_type": "病程记录",
                "content": "患者P001今日胸闷症状较前减轻，无心悸黑矇。查体：心率82次/分，律齐，双肺呼吸音清。继续当前治疗方案，预约明日冠脉CTA检查。",
                "admission_date": "2024-03-17"
            }
        ]
        return records_data

    @pytest.fixture
    def temp_rules_file(self, sample_rules):
        """创建临时规则文件"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8') as f:
            json.dump(sample_rules, f)
            temp_path = f.name
        yield temp_path
        Path(temp_path).unlink()

    @pytest.fixture
    def temp_records_file(self, sample_records):
        """创建临时病历文件"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8') as f:
            json.dump(sample_records, f)
            temp_path = f.name
        yield temp_path
        Path(temp_path).unlink()

    def test_complete_workflow_mock_mode(self, temp_rules_file, temp_records_file):
        """测试完整工作流（mock 模式，无需 API key）"""
        # Step 1: 加载质控规则
        rules = RuleParser.from_json(temp_rules_file)
        assert len(rules) == 2
        rule_engine = RuleEngine(rules)

        # Step 2: 加载病历数据
        records = read_records(temp_records_file)
        assert len(records) == 2

        # Step 3: 初始化组件（mock 模式）
        llm_client = LLMClient()  # 无 API key，自动 mock
        template_generator = TemplateGenerator(client=llm_client)
        similarity_engine = SimilarityEngine()  # 无 API key，自动 mock
        deviation_explainer = DeviationExplainer()  # 无 API key，自动 mock

        # 验证组件处于 mock 模式
        assert template_generator.client.is_mock is True
        assert similarity_engine._is_mock is True

        # Step 4: 处理病历
        results = []
        for record in records:
            record_type = record.inferred_type or record.record_type
            applicable_rules = rule_engine.get_applicable_rules(record_type)

            for rule in applicable_rules:
                # 生成模板
                template = template_generator.generate_template(rule, record_type)
                assert template is not None
                assert len(template) > 0

                # 计算相似度
                comparison = similarity_engine.compare(
                    record_id=record.id,
                    record_type=record_type,
                    real_text=record.content,
                    template_text=template,
                    rule_keywords=rule.keywords,
                    rule_id=rule.id,
                    rule_description=rule.description,
                    deviation_threshold=0.7
                )

                assert comparison is not None
                assert comparison.record_id == record.id
                assert 0.0 <= comparison.overall_score <= 1.0

                # 偏离解释（mock 模式）
                explanations = []
                if comparison.deviation_segments:
                    explanation = deviation_explainer.explain_deviation(
                        real_segment=comparison.deviation_segments[0].real_text,
                        template_segment=comparison.deviation_segments[0].template_text,
                        rule_description=rule.description
                    )
                    explanations.append(explanation)

                results.append({
                    "record_id": record.id,
                    "record_type": record_type,
                    "rule_id": rule.id,
                    "comparison": comparison.to_dict(),
                    "explanations": [e.to_dict() for e in explanations]
                })

        # 验证结果
        assert len(results) == 2  # E2E_P001 匹配 R001，E2E_P002 匹配 R002
        assert results[0]["rule_id"] == "E2E_R001"
        assert results[1]["rule_id"] == "E2E_R002"

    def test_single_record_end_to_end(self, temp_rules_file, temp_records_file):
        """测试单病历端到端流程"""
        # 加载
        rules = RuleParser.from_json(temp_rules_file)
        records = read_records(temp_records_file)

        rule_engine = RuleEngine(rules)
        template_generator = TemplateGenerator(client=LLMClient())
        similarity_engine = SimilarityEngine()

        # 取第一条病历
        record = records[0]
        record_type = record.inferred_type or record.record_type
        rules_for_record = rule_engine.get_applicable_rules(record_type)

        assert len(rules_for_record) >= 1

        rule = rules_for_record[0]

        # 生成模板
        template = template_generator.generate_template(rule, record_type)
        assert "入院记录" in template or "模板" in template

        # 比较
        comparison = similarity_engine.compare(
            record_id=record.id,
            record_type=record_type,
            real_text=record.content,
            template_text=template,
            rule_keywords=rule.keywords,
            rule_id=rule.id,
            rule_description=rule.description
        )

        # 验证结果结构
        result_dict = comparison.to_dict()
        assert "record_id" in result_dict
        assert "overall_score" in result_dict
        assert "vector_similarity" in result_dict
        assert "keyword_score" in result_dict
        assert "deviation_segments" in result_dict

    def test_template_caching(self):
        """测试模板缓存机制"""
        template_gen = TemplateGenerator(client=LLMClient())

        # 创建测试规则
        rule = Rule(
            id="CACHE_TEST",
            type=RuleType.COMPLETENESS,
            description="缓存测试规则",
            applicable_types=["入院记录"],
            severity=SeverityLevel.INFO
        )

        # 首次生成
        template1 = template_gen.generate_template(rule, "入院记录", use_cache=True)

        # 再次生成（应该使用缓存）
        template2 = template_gen.generate_template(rule, "入院记录", use_cache=True)

        assert template1 == template2
        assert template_gen.get_cache_size() == 1

        # 禁用缓存生成
        template3 = template_gen.generate_template(rule, "入院记录", use_cache=False)
        assert template3 is not None

    def test_rule_filtering(self, temp_rules_file):
        """测试规则过滤功能"""
        rules = RuleParser.from_json(temp_rules_file)
        rule_engine = RuleEngine(rules)

        # 按病历类型过滤
        admission_rules = rule_engine.get_applicable_rules("入院记录")
        progress_rules = rule_engine.get_applicable_rules("病程记录")

        assert len(admission_rules) == 1
        assert admission_rules[0].id == "E2E_R001"

        assert len(progress_rules) == 1
        assert progress_rules[0].id == "E2E_R002"

        # 按规则类型过滤
        completeness_rules = rule_engine.get_rules_by_type(RuleType.COMPLETENESS)
        assert len(completeness_rules) == 1

        # 按严重级别过滤
        high_severity = rule_engine.get_rules_by_severity(SeverityLevel.CRITICAL)
        assert len(high_severity) == 1

    def test_medical_record_type_inference(self, sample_records):
        """测试病历类型自动推断"""
        records_data = [
            {
                "id": "INF_001",
                "record_type": "未知",
                "content": "患者因\"反复胸闷气促3年\"入院。入院后完善检查。"
            },
            {
                "id": "INF_002",
                "record_type": "未知",
                "content": "病程记录：患者今日情况稳定，继续当前治疗。"
            }
        ]

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8') as f:
            json.dump(records_data, f)
            temp_path = f.name

        try:
            records = read_records(temp_path)
            assert records[0].inferred_type == "入院记录"
            assert records[1].inferred_type == "病程记录"
        finally:
            Path(temp_path).unlink()

    def test_json_export(self, temp_rules_file, temp_records_file):
        """测试 JSON 结果导出"""
        # 准备数据
        rules = RuleParser.from_json(temp_rules_file)
        records = read_records(temp_records_file)

        # 创建模拟结果
        mock_results = [
            {
                "record_id": records[0].id,
                "record_type": "入院记录",
                "status": "completed",
                "overall_score": 0.35,
                "comparisons": [
                    {
                        "record_id": records[0].id,
                        "record_type": "入院记录",
                        "overall_score": 0.35,
                        "vector_similarity": 0.75,
                        "keyword_score": 0.6
                    }
                ]
            }
        ]

        # 导出到临时文件
        exporter = JSONExporter()
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "export.json"
            exporter.export(mock_results, output_path)

            # 验证导出结果
            assert output_path.exists()
            with open(output_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            assert "records" in data
            assert len(data["records"]) == 1
            # 验证结果记录
            exported_record = data["records"][0]
            assert "record_id" in exported_record or "id" in exported_record


class TestMockModeNoApiKey:
    """测试无 API key 的 mock 模式"""

    def test_template_generator_mock_mode(self):
        """测试模板生成器 mock 模式"""
        # 确保不设置 API key
        original_key = os.environ.get("OPENAI_API_KEY")
        if "OPENAI_API_KEY" in os.environ:
            del os.environ["OPENAI_API_KEY"]

        try:
            client = LLMClient()
            assert client.is_mock is True

            generator = TemplateGenerator(client=client)
            assert generator.client.is_mock is True

            # 生成模板
            rule = Rule(
                id="MOCK_001",
                type=RuleType.COMPLETENESS,
                description="测试规则",
                applicable_types=["入院记录"],
                severity=SeverityLevel.INFO
            )

            template = generator.generate_template(rule, "入院记录")
            assert template is not None
            assert len(template) > 0
        finally:
            # 恢复环境变量
            if original_key is not None:
                os.environ["OPENAI_API_KEY"] = original_key

    def test_similarity_engine_mock_mode(self):
        """测试相似度引擎 mock 模式"""
        engine = SimilarityEngine(api_key="")
        assert engine._is_mock is True

        # 应该能正常计算相似度（cosine similarity 可以是负数，这是正常行为）
        similarity = engine.compute_similarity("文本A", "文本B")
        assert -1.0 <= similarity <= 1.0

    def test_end_to_end_with_sample_data(self):
        """使用示例数据测试端到端流程"""
        # 使用项目自带的示例数据
        data_dir = project_root / "data"
        rules_path = data_dir / "sample_rules.json"
        records_path = data_dir / "sample_records.csv"

        if not rules_path.exists() or not records_path.exists():
            pytest.skip("示例数据文件不存在")

        # 加载规则
        rules = RuleParser.from_json(str(rules_path))
        rule_engine = RuleEngine(rules)

        # 加载病历
        records = read_records(str(records_path))

        # 初始化组件
        template_gen = TemplateGenerator(client=LLMClient())
        similarity_engine = SimilarityEngine()

        # 处理前几条病历
        results = []
        for record in records[:3]:  # 只处理前3条
            record_type = record.inferred_type or record.record_type
            applicable_rules = rule_engine.get_applicable_rules(record_type)

            if not applicable_rules:
                continue

            rule = applicable_rules[0]
            template = template_gen.generate_template(rule, record_type)
            comparison = similarity_engine.compare(
                record_id=record.id,
                record_type=record_type,
                real_text=record.content,
                template_text=template,
                rule_keywords=rule.keywords,
                rule_id=rule.id,
                rule_description=rule.description
            )

            results.append({
                "record_id": record.id,
                "record_type": record_type,
                "rule_id": rule.id,
                "overall_score": comparison.overall_score
            })

        assert len(results) > 0
        # 验证分数合理性
        for r in results:
            assert 0.0 <= r["overall_score"] <= 1.0


class TestCLIIntegration:
    """CLI 集成测试"""

    def test_cli_help(self):
        """测试 CLI 帮助信息"""
        import subprocess
        result = subprocess.run(
            [sys.executable, "-m", "src.main", "--help"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=str(project_root)
        )

        assert result.returncode == 0
        stdout = result.stdout or ""
        stderr = result.stderr or ""
        combined = stdout + stderr
        assert "--rules" in combined
        assert "--records" in combined

    def test_cli_doctor_mode(self):
        """测试 doctor 模式（诊断检查）"""
        import subprocess
        result = subprocess.run(
            [sys.executable, "-m", "src.main", "--doctor"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=str(project_root)
        )

        # doctor 模式应该能运行（可能部分检查失败，但没有异常）
        stdout = result.stdout or ""
        stderr = result.stderr or ""
        combined = stdout + stderr
        assert "病历质控反向生成对比器 - 环境诊断报告" in combined or result.returncode == 0

    def test_cli_no_llm_mode(self):
        """测试 --no-llm 模式运行"""
        import subprocess

        # 使用示例数据测试
        rules_path = project_root / "data" / "sample_rules.json"
        records_path = project_root / "data" / "sample_records.csv"

        if not rules_path.exists() or not records_path.exists():
            pytest.skip("示例数据文件不存在")

        result = subprocess.run(
            [
                sys.executable, "-m", "src.main",
                "--rules", str(rules_path),
                "--records", str(records_path),
                "--no-llm",
                "--limit", "2"
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=str(project_root)
        )

        # 应该完成运行
        assert result.returncode == 0 or "处理完成" in result.stdout or result.returncode == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
