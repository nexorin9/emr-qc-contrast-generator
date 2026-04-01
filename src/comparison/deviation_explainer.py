"""偏离原因解释器

在 similarity_engine 标记出偏离段落后，
用 LLM 解释偏离原因并给出具体改进建议。
"""

import json
import logging
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional

from ..llm.client import LLMClient

logger = logging.getLogger(__name__)


@dataclass
class DeviationExplanation:
    """偏离原因解释"""
    segment_start: int          # 段落起始位置
    segment_end: int            # 段落结束位置
    deviation_type: str         # 偏离类型：missing_info | inconsistent | incomplete | unclear
    reason: str                 # 偏离原因说明
    suggestion: str             # 改进建议
    severity: str = "medium"    # 严重程度：low / medium / high

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ExplanationResult:
    """解释结果"""
    record_id: str
    rule_id: Optional[str]
    rule_description: Optional[str]
    explanations: List[DeviationExplanation] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "record_id": self.record_id,
            "rule_id": self.rule_id,
            "rule_description": self.rule_description,
            "explanations": [e.to_dict() for e in self.explanations]
        }


_DEVIATION_TYPE_EXAMPLES = """偏离类型枚举（请选择最匹配的）:
- missing_info: 必需信息缺失（如缺少既往史、过敏史、家族史等）
- inconsistent: 信息矛盾（如前后描述不一致、与辅助检查矛盾）
- incomplete: 信息不完整（如缺少时间、部位、程度等关键修饰）
- unclear: 表述不清晰（语义模糊、可作多种理解）"""

_MOCK_EXPLANATIONS = [
    DeviationExplanation(
        segment_start=0,
        segment_end=100,
        deviation_type="missing_info",
        reason="模板要求明确说明「否认长期服药史」，但真实病历中未提及此信息。",
        suggestion="在既往史中增加「否认长期服药史」的标准表述。",
        severity="medium"
    ),
    DeviationExplanation(
        segment_start=100,
        segment_end=200,
        deviation_type="incomplete",
        reason="模板中对症状的描述包含「阵发性」、持续时间、诱发因素等完整要素，真实病历缺少部分修饰信息。",
        suggestion="补充症状的发作频率、持续时间、缓解方式等描述。",
        severity="low"
    ),
]


class DeviationExplainer:
    """偏离原因解释器"""

    def __init__(self, llm_client: Optional[LLMClient] = None):
        """初始化解释器

        Args:
            llm_client: LLM 客户端（默认新建）
        """
        self._llm = llm_client or LLMClient()
        self._explanation_cache: Dict[str, DeviationExplanation] = {}

    def explain_deviation(
        self,
        real_segment: str,
        template_segment: str,
        rule_description: Optional[str] = None,
        segment_start: int = 0,
        segment_end: int = 0
    ) -> DeviationExplanation:
        """解释单个偏离段落

        Args:
            real_segment: 真实病历片段
            template_segment: 模板参考片段
            rule_description: 关联的质控规则描述
            segment_start: 片段起始位置
            segment_end: 片段结束位置

        Returns:
            偏离原因解释
        """
        # 构建缓存键
        cache_key = f"{real_segment[:100]}|{template_segment[:100]}"
        if cache_key in self._explanation_cache:
            cached = self._explanation_cache[cache_key]
            # 更新位置信息（缓存中的位置可能不准确）
            cached.segment_start = segment_start
            cached.segment_end = segment_end
            return cached

        if self._llm.is_mock:
            result = self._mock_explain(real_segment, template_segment, segment_start, segment_end)
            self._explanation_cache[cache_key] = result
            return result

        prompt = self._build_explanation_prompt(real_segment, template_segment, rule_description)

        messages = [
            {"role": "system", "content": "你是一个专业的病历质控专家，负责分析真实病历与模板病历的差异，给出专业、客观的改进建议。回复必须为有效的 JSON 格式。"},
            {"role": "user", "content": prompt}
        ]

        try:
            response = self._llm.chat(messages, temperature=0.3)
            text = response.choices[0].message.content if hasattr(response, 'choices') else str(response)
            result = self._parse_explanation(text, segment_start, segment_end)
            self._explanation_cache[cache_key] = result
            return result
        except Exception as e:
            logger.warning(f"LLM 解释失败: {e}，使用 mock 模式")
            result = self._mock_explain(real_segment, template_segment, segment_start, segment_end)
            self._explanation_cache[cache_key] = result
            return result

    def batch_explain(
        self,
        comparisons: List[Dict[str, Any]],
        rule_descriptions: Optional[Dict[str, str]] = None
    ) -> List[ExplanationResult]:
        """批量解释偏离段落

        Args:
            comparisons: 比较结果列表，每个元素包含 record_id, deviation_segments, rule_id, rule_description
            rule_descriptions: 规则ID到规则描述的映射

        Returns:
            解释结果列表
        """
        results: List[ExplanationResult] = []
        rule_descriptions = rule_descriptions or {}

        for comp in comparisons:
            record_id = comp.get("record_id", "unknown")
            rule_id = comp.get("rule_id")
            rule_desc = rule_descriptions.get(rule_id) if rule_id else comp.get("rule_description")

            explanations: List[DeviationExplanation] = []
            for seg in comp.get("deviation_segments", []):
                exp = self.explain_deviation(
                    real_segment=seg.get("real_text", ""),
                    template_segment=seg.get("template_text", ""),
                    rule_description=rule_desc,
                    segment_start=seg.get("start_pos", 0),
                    segment_end=seg.get("end_pos", 0)
                )
                explanations.append(exp)

            results.append(ExplanationResult(
                record_id=record_id,
                rule_id=rule_id,
                rule_description=rule_desc,
                explanations=explanations
            ))

        return results

    def _build_explanation_prompt(
        self,
        real_segment: str,
        template_segment: str,
        rule_description: Optional[str] = None
    ) -> str:
        """构建解释 prompt

        Args:
            real_segment: 真实病历片段
            template_segment: 模板参考片段
            rule_description: 质控规则描述

        Returns:
            prompt 字符串
        """
        rule_context = f"\n质控规则要求：{rule_description}" if rule_description else ""

        prompt = f"""请分析以下真实病历片段与模板的偏离差异，给出专业解释和改进建议。

{_DEVIATION_TYPE_EXAMPLES}

真实病历片段：
---
{real_segment}
---

模板参考片段：
---
{template_segment}
---
{rule_context}

请以 JSON 格式返回分析结果：
{{
  "deviation_type": "偏离类型（从枚举中选择）",
  "reason": "偏离原因说明（1-2句话，简洁客观）",
  "suggestion": "改进建议（1-3条，具体可操作）",
  "severity": "low/medium/high（根据对诊疗的影响程度判断）"
}}

注意：
1. reason 应指出真实病历与模板的具体差异，而非泛泛而谈
2. suggestion 应给出符合临床病历书写规范的改进方向
3. severity 高表示可能影响诊断或治疗决策
4. 仅返回 JSON，不要有其他内容
"""
        return prompt

    def _parse_explanation(
        self,
        response_text: str,
        segment_start: int,
        segment_end: int
    ) -> DeviationExplanation:
        """解析 LLM 返回的 JSON 解释

        Args:
            response_text: LLM 响应文本
            segment_start: 片段起始位置
            segment_end: 片段结束位置

        Returns:
            偏离原因解释
        """
        # 尝试提取 JSON
        try:
            # 去除 markdown 代码块
            text = response_text.strip()
            if text.startswith("```"):
                lines = text.split("\n")
                text = "\n".join(lines[1:-1] if lines[-1] == "```" else lines[1:])

            data = json.loads(text)

            return DeviationExplanation(
                segment_start=segment_start,
                segment_end=segment_end,
                deviation_type=data.get("deviation_type", "unclear"),
                reason=data.get("reason", "未能明确归因"),
                suggestion=data.get("suggestion", "建议对照模板补充完整信息"),
                severity=data.get("severity", "medium")
            )
        except (json.JSONDecodeError, KeyError) as e:
            logger.warning(f"解析解释结果失败: {e}，使用默认解释")
            return DeviationExplanation(
                segment_start=segment_start,
                segment_end=segment_end,
                deviation_type="unclear",
                reason="解析失败，格式异常",
                suggestion="建议人工复核该段落",
                severity="medium"
            )

    def _mock_explain(
        self,
        real_segment: str,
        template_segment: str,
        segment_start: int,
        segment_end: int
    ) -> DeviationExplanation:
        """Mock 模式下的解释生成

        Args:
            real_segment: 真实病历片段
            template_segment: 模板参考片段
            segment_start: 片段起始位置
            segment_end: 片段结束位置

        Returns:
            基于规则的伪解释
        """
        real_len = len(real_segment)
        template_len = len(template_segment)

        # 简单启发式判断
        if real_len < template_len * 0.7:
            deviation_type = "missing_info"
            reason = f"真实病历片段长度（{real_len}字符）明显短于模板（{template_len}字符），可能存在信息缺失。"
            suggestion = "建议对照模板检查是否遗漏必要的病史信息或检查结果描述。"
            severity = "high"
        elif "否认" in template_segment and "否认" not in real_segment:
            deviation_type = "missing_info"
            reason = "模板要求明确说明的「否认」类表述（如否认高血压、糖尿病等）在真实病历中未找到。"
            suggestion = "请在既往史中补充否认类标准表述。"
            severity = "medium"
        elif any(kw in template_segment for kw in ["时间", "日期", "持续", "发作"]):
            if not any(kw in real_segment for kw in ["时间", "日期", "持续", "发作"]):
                deviation_type = "incomplete"
                reason = "模板中对症状有时间维度的描述，真实病历缺少时间相关的修饰信息。"
                suggestion = "建议补充症状发作的具体时间、持续时长、发作频率等时间要素。"
                severity = "medium"
        else:
            deviation_type = "unclear"
            reason = "真实病历与模板在表述上存在差异，但具体原因不明确。"
            suggestion = "建议人工核对真实病历与模板的对应段落。"
            severity = "low"

        return DeviationExplanation(
            segment_start=segment_start,
            segment_end=segment_end,
            deviation_type=deviation_type,
            reason=reason,
            suggestion=suggestion,
            severity=severity
        )
