"""LLM API 封装：支持 OpenAI 兼容 API + .env 配置 + 重试逻辑 + 超时处理"""
import os
import time
import logging
from typing import Optional, Dict, Any, Iterator
from dotenv import load_dotenv

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

logger = logging.getLogger(__name__)

# 加载 .env 文件
load_dotenv()


class LLMClient:
    """LLM API 客户端封装"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        max_retries: int = 3,
        timeout: int = 60
    ):
        """初始化 LLM 客户端

        Args:
            api_key: API 密钥（默认从环境变量 OPENAI_API_KEY 读取）
            base_url: API 基础 URL（默认从环境变量 OPENAI_BASE_URL 读取）
            model: 模型名称（默认从环境变量 MODEL 读取）
            max_retries: 最大重试次数
            timeout: 请求超时时间（秒）
        """
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        self.model = model or os.getenv("MODEL", "gpt-4o-mini")
        self.max_retries = max_retries
        self.timeout = timeout

        self._client: Optional[OpenAI] = None
        self._is_mock = False

        if not self.api_key or self.api_key == "sk-your-key-here":
            logger.warning("OPENAI_API_KEY 未设置或为占位符，将使用 mock 模式")
            self._is_mock = True
        elif OpenAI is None:
            logger.warning("openai 包未安装，将使用 mock 模式")
            self._is_mock = True
        else:
            self._client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.timeout
            )

    @property
    def is_mock(self) -> bool:
        """是否处于 mock 模式"""
        return self._is_mock

    def _retry_with_backoff(self, func, *args, **kwargs) -> Any:
        """带指数退避的重试机制

        Args:
            func: 要执行的函数
            *args, **kwargs: 函数参数

        Returns:
            函数执行结果
        """
        last_exception = None
        for attempt in range(self.max_retries):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                last_exception = e
                if attempt < self.max_retries - 1:
                    wait_time = 2 ** attempt
                    logger.warning(f"API 调用失败 (尝试 {attempt + 1}/{self.max_retries}): {e}，{wait_time}秒后重试")
                    time.sleep(wait_time)
                else:
                    logger.error(f"API 调用最终失败: {e}")
        raise last_exception

    def chat(
        self,
        messages: list,
        model: Optional[str] = None,
        temperature: float = 0.7,
        stream: bool = False,
        **kwargs
    ) -> Any:
        """发送聊天请求

        Args:
            messages: 消息列表
            model: 模型名称（覆盖默认）
            temperature: 温度参数
            stream: 是否流式输出
            **kwargs: 其他参数

        Returns:
            LLM 响应
        """
        if self._is_mock:
            return self._mock_chat(messages, model or self.model)

        def _do_chat():
            return self._client.chat.completions.create(
                model=model or self.model,
                messages=messages,
                temperature=temperature,
                stream=stream,
                **kwargs
            )

        return self._retry_with_backoff(_do_chat)

    def chat_stream(self, messages: list, model: Optional[str] = None, **kwargs) -> Iterator[str]:
        """流式聊天请求

        Args:
            messages: 消息列表
            model: 模型名称

        Yields:
            生成的文本片段
        """
        if self._is_mock:
            response = self._mock_chat(messages, model or self.model)
            yield response
            return

        for attempt in range(self.max_retries):
            try:
                stream = self._client.chat.completions.create(
                    model=model or self.model,
                    messages=messages,
                    stream=True,
                    **kwargs
                )
                for chunk in stream:
                    if chunk.choices and chunk.choices[0].delta.content:
                        yield chunk.choices[0].delta.content
                return
            except Exception as e:
                if attempt < self.max_retries - 1:
                    wait_time = 2 ** attempt
                    logger.warning(f"流式 API 调用失败: {e}，{wait_time}秒后重试")
                    time.sleep(wait_time)
                else:
                    logger.error(f"流式 API 调用最终失败: {e}")
                    raise

    def _mock_chat(self, messages: list, model: str) -> str:
        """Mock 模式下的聊天响应

        Args:
            messages: 消息列表
            model: 模型名称

        Returns:
            模拟的响应文本
        """
        last_message = messages[-1]["content"] if messages else ""

        # 根据消息内容返回不同的 mock 模板
        if "规则" in last_message or "质控" in last_message:
            return self._get_mock_template_medical_record(last_message)
        elif "解释" in last_message or "原因" in last_message:
            return self._get_mock_explanation(last_message)
        elif "摘要" in last_message or "总结" in last_message:
            return self._get_mock_summary(last_message)
        else:
            return self._get_mock_template_medical_record(last_message)

    def _get_mock_template_medical_record(self, context: str) -> str:
        """获取 mock 模板病历

        Args:
            context: 上下文内容

        Returns:
            模拟的模板病历文本
        """
        return """入院记录

患者姓名：张三
性别：男
年龄：45岁
入院日期：2024-01-15
入院科室：心内科
主诉：反复胸闷、心悸1周，加重2天。

现病史：
患者1周前无明显诱因出现胸闷、心悸，呈阵发性，每次持续约10-30分钟，休息后可缓解，未予以重视。2天前上述症状加重，发作频率增加，伴轻度头晕，无胸痛、无呼吸困难、无恶心呕吐，无发热、咳嗽。为求进一步诊治来我院门诊，行心电图示：窦性心律，ST-T改变。门诊以"冠心病？"收入我科。病程中患者精神、食欲尚可，睡眠一般，二便正常。

既往史：
否认高血压、糖尿病病史。否认肝炎、结核等传染病史。否认手术、外伤史。否认药物过敏史。

个人史：
生于原籍，无长期外地居住史。吸烟20年，约20支/日。偶有饮酒。

家族史：
父亲健在，母亲有高血压病史。否认家族性遗传病病史。

体格检查：
T 36.5℃，P 78次/分，R 18次/分，BP 130/85mmHg。
神志清楚，精神可。口唇无紫绀，颈软，颈静脉无怒张。双肺呼吸音清，未闻及干湿性啰音。心界不大，心率78次/分，律齐，各瓣膜区未闻及病理性杂音。腹软，无压痛及反跳痛，肝脾肋下未触及。双下肢无水肿。

辅助检查：
心电图：窦性心律，ST-T改变。
心脏彩超：左室舒张功能减退。
血脂：TC 5.2mmol/L，TG 1.8mmol/L。

入院诊断：
1. 冠心病 心绞痛？
2. 高脂血症

诊疗计划：
1. 完善相关检查（心肌酶谱、血糖、血脂、肝肾功能、甲亢功能等）
2. 抗血小板聚集、调脂、稳定斑块治疗
3. 动态观察心电图变化
4. 根据检查结果调整治疗方案"""

    def _get_mock_explanation(self, context: str) -> str:
        """获取 mock 解释

        Args:
            context: 上下文内容

        Returns:
            模拟的解释文本
        """
        return """## 偏离原因分析

**偏离类型**：信息缺失

**原因说明**：
根据质控规则要求，入院记录应包含完整的"既往史"和"个人史"信息。该病历在既往史中未明确说明患者是否有长期服药史和手术史，虽然这些字段通常默认为"无"，但在规范表述中应明确写出"否认长期服药史"、"否认手术外伤史"等标准表述。

**改进建议**：
1. 在既往史中增加"否认长期服药史"和"否认手术、外伤史"的明确表述
2. 个人史中增加婚育史描述
3. 家族史中增加兄弟姐妹健康状况描述（如适用）"""

    def _get_mock_summary(self, context: str) -> str:
        """获取 mock 摘要

        Args:
            context: 上下文内容

        Returns:
            模拟的摘要文本
        """
        return """## 病历摘要

本次分析了1份入院记录，发现以下主要问题：

- 病史描述完整，但部分表述不够规范
- 体格检查项目齐全
- 辅助检查结果已记录

总体评价：该病历基本符合质控要求，但存在部分细节表述不够规范的问题，建议按照标准格式补充完善。"""