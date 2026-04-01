"""模板病历生成器：根据质控规则生成符合规范的「完美模板病历」"""
import logging
from typing import Optional, Dict, List
from .client import LLMClient
from ..rules.rule_parser import Rule, RuleType, SeverityLevel

logger = logging.getLogger(__name__)


class TemplateGenerator:
    """模板病历生成器"""

    # 内置 mock 模板（当无 API key 时使用）
    MOCK_TEMPLATES: Dict[str, Dict[str, str]] = {
        ("入院记录", "completeness"): """入院记录

患者姓名：[患者姓名]
性别：[男/女]
年龄：[XX]岁
入院日期：[YYYY-MM-DD]
入院科室：[科室名称]
主诉：[患者自述的主要症状及持续时间]。

现病史：
[详细描述患者发病以来的症状起始、经过、变化情况，包括诱因、部位、性质、程度、持续时间、缓解因素、伴随症状等]。

既往史：
[详细记录患者既往健康状况，包括高血压、糖尿病、心脏病等慢性病史，以及肝炎、结核等传染病史，手术、外伤史，药物过敏史等]。

个人史：
[记录患者出生地、长期居住地、职业、工作环境、生活习惯（吸烟、饮酒情况），婚育史，女性患者应记录月经史]。

家族史：
[记录患者父母、兄弟姐妹的健康状况，家族中有无遗传性疾病、传染病、恶性肿瘤等病史]。

体格检查：
T [XX.X]℃，P [XX]次/分，R [XX]次/分，BP [XXX/XX]mmHg。
[依次记录全身各系统检查结果，包括神志、皮肤黏膜、浅表淋巴结、头部、颈部、胸部、腹部、脊柱四肢、神经反射等]。

辅助检查：
[记录入院后已完成的各项检查结果，如心电图、血常规、尿常规、肝肾功能、电解质、胸片等]。

入院诊断：
1. [主要诊断]
2. [次要诊断]

诊疗计划：
1. [检查计划]
2. [治疗方案]
3. [护理计划]
4. [健康教育]""",

        ("病程记录", "timeliness"): """病程记录

记录日期：[YYYY-MM-DD HH:MM]
记录医师：[医师姓名]

**日常病程记录**

患者今日[病情描述]，生命体征平稳。
T [XX.X]℃，P [XX]次/分，R [XX]次/分，BP [XXX/XX]mmHg。

[症状及体征变化情况]
[化验检查结果分析]
[治疗方案调整及理由]
[目前诊断及分析]
[注意事项及观察要点]

**上级医师查房记录**（如适用）
[记录上级医师查房意见、分析及指示]

**会诊记录**（如适用）
[记录会诊科室、会诊意见及执行情况]""",

        ("出院记录", "completeness"): """出院记录

患者姓名：[姓名]
性别：[男/女]
年龄：[XX]岁
入院日期：[YYYY-MM-DD]
出院日期：[YYYY-MM-DD]
住院天数：[XX]天
入院科室：[科室]
出院科室：[科室]

**入院情况**
[主要症状、体征、辅助检查结果、入院诊断]

**诊疗经过**
[住院期间的检查经过、治疗措施、手术情况（如有）、病情变化及转归]

**出院诊断**
1. [主要诊断]
2. [其他诊断]

**出院情况**
[患者出院时的状态、切口愈合情况、功能恢复情况]

**出院医嘱**
1. [药物名称、剂量、用法、疗程]
2. [饮食及活动建议]
3. [复诊时间及注意事项]
4. [联系方式及随访计划]""",

        ("手术记录", "format"): """手术记录

手术日期：[YYYY-MM-DD]
手术医师：[姓名]
助手：[姓名]
麻醉方式：[麻醉类型]
麻醉医师：[姓名]

**术前诊断**：[疾病名称]

**术后诊断**：[疾病名称]

**手术名称**：[手术具体名称]

**手术步骤**
1. [体位、消毒、铺巾]
2. [切口选择及切开]
3. [组织分离及显露]
4. [病灶处理/手术操作详细描述]
5. [止血、冲洗]
6. [切口缝合、敷料覆盖]

**术中情况**
[出血量、输液量、尿量、麻醉情况、特殊情况]

**术后处理**
[术后医嘱、注意事项、观察要点]"""
    }

    def __init__(self, client: Optional[LLMClient] = None):
        """初始化模板生成器

        Args:
            client: LLM 客户端（若为 None，则使用 mock 模式）
        """
        self.client = client or LLMClient()
        self._cache: Dict[str, str] = {}

    def _make_cache_key(self, rule: Rule, record_type: str) -> str:
        """生成缓存键

        Args:
            rule: 规则对象
            record_type: 病历类型

        Returns:
            缓存键字符串
        """
        return f"{rule.id}:{record_type}"

    def _get_mock_template(self, rule: Rule, record_type: str) -> str:
        """获取 mock 模板

        Args:
            rule: 规则对象
            record_type: 病历类型

        Returns:
            mock 模板文本
        """
        # 首先尝试精确匹配
        key = (record_type, rule.type.value)
        if key in self.MOCK_TEMPLATES:
            return self.MOCK_TEMPLATES[key]

        # 然后尝试按类型前缀匹配
        for (rt, rt_type), template in self.MOCK_TEMPLATES.items():
            if record_type == rt:
                return template

        # 返回通用模板
        return f"""【{record_type}】标准模板

本模板旨在展示符合质控规则的标准化病历格式。

**规则要求**：{rule.description}

**模板内容**：
[请根据具体规则生成符合要求的病历模板]

**注意**：
- 确保包含所有必填字段
- 遵循标准格式规范
- 满足时效性要求（如适用）"""

    def _build_prompt(self, rule: Rule, record_type: str) -> list:
        """构建生成模板的 prompt

        Args:
            rule: 规则对象
            record_type: 病历类型

        Returns:
            消息列表
        """
        system_prompt = """你是一位专业的医疗质控专家，擅长根据质控规则生成标准化的病历模板。

你的任务是：根据给定的质控规则，生成一个「完美符合该规则」的病历模板。

**要求**：
1. 模板应展示该规则要求下的标准病历格式
2. 使用方括号 [xxx] 表示需要填写的字段占位符
3. 在模板中展示符合规则的最佳实践
4. 如规则涉及特定关键词或必填字段，在模板中清晰体现
5. 模板应符合中国医院病历书写的标准规范

**输出格式**：
直接输出病历模板文本，不要有额外的解释说明。"""

        rule_info = f"""**质控规则信息**：
- 规则ID：{rule.id}
- 规则类型：{rule.type.value}
- 严重级别：{rule.severity.value}
- 规则描述：{rule.description}
- 适用病历类型：{', '.join(rule.applicable_types)}
"""

        if rule.keywords:
            rule_info += f"- 关键词：{', '.join(rule.keywords)}\n"

        if rule.required_fields:
            rule_info += f"- 必填字段：{', '.join(rule.required_fields)}\n"

        if rule.patterns:
            rule_info += f"- 格式要求：{', '.join(rule.patterns)}\n"

        user_prompt = f"""请为「{record_type}」生成符合以下质控规则的完美模板病历：

{rule_info}

请生成一个结构完整、格式规范的标准模板，用于对比分析真实病历与标准规范的偏离情况。"""

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]

    def generate_template(self, rule: Rule, record_type: str, use_cache: bool = True) -> str:
        """生成符合规则的模板病历

        Args:
            rule: 质控规则对象
            record_type: 病历类型（如"入院记录"、"病程记录"等）
            use_cache: 是否使用缓存

        Returns:
            模板病历文本
        """
        cache_key = self._make_cache_key(rule, record_type)

        # 检查缓存
        if use_cache and cache_key in self._cache:
            logger.info(f"使用缓存的模板: {cache_key}")
            return self._cache[cache_key]

        # Mock 模式
        if self.client.is_mock:
            logger.info(f"Mock 模式：生成模板 (rule={rule.id}, type={record_type})")
            template = self._get_mock_template(rule, record_type)
            if use_cache:
                self._cache[cache_key] = template
            return template

        # 真实 API 调用
        logger.info(f"调用 LLM 生成模板 (rule={rule.id}, type={record_type})")
        messages = self._build_prompt(rule, record_type)

        try:
            response = self.client.chat(messages, temperature=0.7)
            template = response.choices[0].message.content.strip()

            if use_cache:
                self._cache[cache_key] = template

            logger.info(f"成功生成模板: {cache_key}")
            return template

        except Exception as e:
            logger.error(f"生成模板失败: {e}，使用 mock 模板")
            template = self._get_mock_template(rule, record_type)
            if use_cache:
                self._cache[cache_key] = template
            return template

    def generate_template_stream(
        self, rule: Rule, record_type: str
    ) -> tuple[str, str]:
        """流式生成模板病历

        Args:
            rule: 质控规则对象
            record_type: 病历类型

        Returns:
            (完整模板文本, 流式输出迭代器)
        """
        cache_key = self._make_cache_key(rule, record_type)

        if cache_key in self._cache:
            return self._cache[cache_key], iter([])

        if self.client.is_mock:
            template = self._get_mock_template(rule, record_type)
            self._cache[cache_key] = template
            return template, iter([])

        messages = self._build_prompt(rule, record_type)
        full_content = []

        def stream_iter():
            for chunk in self.client.chat_stream(messages):
                full_content.append(chunk)
                yield chunk

        def get_full():
            return "".join(full_content)

        return get_full, stream_iter()

    def clear_cache(self):
        """清空模板缓存"""
        self._cache.clear()
        logger.info("模板缓存已清空")

    def get_cache_size(self) -> int:
        """获取缓存的模板数量"""
        return len(self._cache)