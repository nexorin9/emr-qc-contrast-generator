"""语义相似度比较引擎

使用 OpenAI Embedding API 计算病历文本与模板的语义相似度，
结合关键词匹配，综合输出偏离度分数和偏离段落位置。
"""

import os
import re
import json
import logging
import pickle
import hashlib
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict, Any
from pathlib import Path
from dotenv import load_dotenv

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

try:
    import diskcache
    DISKCACHE_AVAILABLE = True
except ImportError:
    DISKCACHE_AVAILABLE = False

logger = logging.getLogger(__name__)
load_dotenv()


@dataclass
class DeviationSegment:
    """偏离段落"""
    start_pos: int          # 起始位置
    end_pos: int            # 结束位置
    real_text: str          # 真实病历片段
    template_text: str      # 模板参考片段
    similarity: float       # 该片段相似度
    missing_keywords: List[str] = field(default_factory=list)  # 缺失的关键词


@dataclass
class ComparisonResult:
    """比较结果"""
    record_id: str
    record_type: str
    overall_score: float          # 综合偏离度分数 (0-1, 越高偏离越大)
    vector_similarity: float      # 向量相似度 (0-1)
    keyword_score: float          # 关键词匹配分数 (0-1)
    deviation_segments: List[DeviationSegment] = field(default_factory=list)
    missing_keywords: List[str] = field(default_factory=list)
    rule_id: Optional[str] = None
    rule_description: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "record_id": self.record_id,
            "record_type": self.record_type,
            "overall_score": round(self.overall_score, 4),
            "vector_similarity": round(self.vector_similarity, 4),
            "keyword_score": round(self.keyword_score, 4),
            "deviation_segments": [
                {
                    "start_pos": s.start_pos,
                    "end_pos": s.end_pos,
                    "real_text": s.real_text,
                    "template_text": s.template_text,
                    "similarity": round(s.similarity, 4),
                    "missing_keywords": s.missing_keywords
                }
                for s in self.deviation_segments
            ],
            "missing_keywords": self.missing_keywords,
            "rule_id": self.rule_id,
            "rule_description": self.rule_description
        }


class SimilarityEngine:
    """语义相似度比较引擎"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        embedding_model: Optional[str] = None,
        embedding_dim: int = 1536,
        cache_dir: Optional[str] = None
    ):
        """初始化相似度引擎

        Args:
            api_key: OpenAI API 密钥（默认从环境变量读取）
            base_url: API 基础 URL
            embedding_model: Embedding 模型名称
            embedding_dim: Embedding 维度
            cache_dir: 缓存目录路径（用于持久化 embedding）
        """
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        self.embedding_model = embedding_model or os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
        self.embedding_dim = embedding_dim
        self._is_mock = False
        self._client: Optional[OpenAI] = None

        # 缓存目录
        self._cache_dir = cache_dir
        self._disk_cache: Optional["diskcache.Cache"] = None
        self._pickle_cache_path: Optional[Path] = None

        if not self.api_key or self.api_key == "sk-your-key-here":
            logger.warning("OPENAI_API_KEY 未设置，使用 mock embedding 模式")
            self._is_mock = True
        elif OpenAI is None:
            logger.warning("openai 包未安装，使用 mock embedding 模式")
            self._is_mock = True
        else:
            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)

        # 内存缓存（用于快速查找）- 必须在 _init_persistent_cache() 之前初始化
        self._embedding_cache: Dict[str, List[float]] = {}

        # 初始化持久化缓存
        self._init_persistent_cache()

    def _init_persistent_cache(self) -> None:
        """初始化持久化缓存"""
        if self._cache_dir:
            cache_path = Path(self._cache_dir)
        else:
            # 默认使用项目根目录下的 .cache 目录
            project_root = Path(__file__).parent.parent.parent
            cache_path = project_root / ".cache"

        cache_path.mkdir(parents=True, exist_ok=True)

        if DISKCACHE_AVAILABLE:
            try:
                self._disk_cache = diskcache.Cache(str(cache_path / "embeddings"))
                logger.info(f"使用 diskcache 持久化缓存: {cache_path / 'embeddings'}")
            except Exception as e:
                logger.warning(f"diskcache 初始化失败: {e}，使用 pickle 备份")
                self._disk_cache = None
                self._pickle_cache_path = cache_path / "embeddings.pkl"
        else:
            # 使用 pickle 作为备份
            self._disk_cache = None
            self._pickle_cache_path = cache_path / "embeddings.pkl"
            logger.info(f"使用 pickle 持久化缓存: {self._pickle_cache_path}")

        # 尝试从持久化缓存加载到内存
        self._load_cache_from_disk()

    def _load_cache_from_disk(self) -> None:
        """从持久化缓存加载到内存"""
        loaded_count = 0

        if self._disk_cache:
            try:
                # diskcache 自动处理序列化
                for key in self._disk_cache.iterkeys():
                    value = self._disk_cache.get(key)
                    if value is not None:
                        self._embedding_cache[key] = value
                        loaded_count += 1
            except Exception as e:
                logger.warning(f"从 diskcache 加载缓存失败: {e}")

        elif self._pickle_cache_path and self._pickle_cache_path.exists():
            try:
                with open(self._pickle_cache_path, "rb") as f:
                    cached_data = pickle.load(f)
                    if isinstance(cached_data, dict):
                        self._embedding_cache.update(cached_data)
                        loaded_count = len(cached_data)
                logger.info(f"从 pickle 缓存加载了 {loaded_count} 条 embedding 记录")
            except Exception as e:
                logger.warning(f"从 pickle 加载缓存失败: {e}")

        if loaded_count > 0:
            logger.info(f"已从持久化缓存加载 {loaded_count} 条 embedding 记录")

    def _save_cache_to_disk(self) -> None:
        """将内存缓存保存到持久化存储"""
        if not self._embedding_cache:
            return

        saved_count = len(self._embedding_cache)

        if self._disk_cache:
            try:
                for key, value in self._embedding_cache.items():
                    self._disk_cache.set(key, value)
                logger.debug(f"已保存 {saved_count} 条 embedding 到 diskcache")
            except Exception as e:
                logger.warning(f"保存到 diskcache 失败: {e}")

        elif self._pickle_cache_path:
            try:
                # 合并现有缓存
                existing = {}
                if self._pickle_cache_path.exists():
                    with open(self._pickle_cache_path, "rb") as f:
                        existing = pickle.load(f)
                existing.update(self._embedding_cache)
                with open(self._pickle_cache_path, "wb") as f:
                    pickle.dump(existing, f)
                logger.debug(f"已保存 {saved_count} 条 embedding 到 pickle")
            except Exception as e:
                logger.warning(f"保存到 pickle 失败: {e}")

    def _get_cache_key(self, text: str) -> str:
        """生成缓存键

        Args:
            text: 文本内容

        Returns:
            缓存键（文本的 MD5 哈希）
        """
        # 使用 MD5 哈希作为缓存键，更可靠
        return hashlib.md5(text[:8000].encode('utf-8')).hexdigest()

    def clear_cache(self) -> None:
        """清空所有缓存"""
        self._embedding_cache.clear()

        if self._disk_cache:
            try:
                self._disk_cache.clear()
                logger.info("已清空 diskcache")
            except Exception as e:
                logger.warning(f"清空 diskcache 失败: {e}")

        if self._pickle_cache_path and self._pickle_cache_path.exists():
            try:
                self._pickle_cache_path.unlink()
                logger.info("已删除 pickle 缓存文件")
            except Exception as e:
                logger.warning(f"删除 pickle 缓存失败: {e}")

    def get_cache_stats(self) -> Dict[str, Any]:
        """获取缓存统计信息

        Returns:
            缓存统计字典
        """
        stats = {
            "memory_cache_size": len(self._embedding_cache),
            "disk_cache_type": "diskcache" if self._disk_cache else "pickle",
            "disk_cache_path": str(self._pickle_cache_path) if self._pickle_cache_path else None
        }

        if self._disk_cache:
            try:
                stats["disk_cache_size"] = len(self._disk_cache)
            except Exception:
                stats["disk_cache_size"] = "unknown"
        elif self._pickle_cache_path and self._pickle_cache_path.exists():
            try:
                stats["disk_cache_size"] = self._pickle_cache_path.stat().st_size
            except Exception:
                stats["disk_cache_size"] = "unknown"

        return stats

    def get_embedding(self, text: str) -> List[float]:
        """获取文本的 embedding 向量

        Args:
            text: 文本内容

        Returns:
            embedding 向量列表
        """
        if not text or not text.strip():
            return [0.0] * self.embedding_dim

        # 使用 MD5 哈希作为缓存键（更可靠）
        cache_key = self._get_cache_key(text)
        if cache_key in self._embedding_cache:
            return self._embedding_cache[cache_key]

        if self._is_mock:
            embedding = self._mock_embedding(text)
        else:
            embedding = self._real_embedding(text)

        self._embedding_cache[cache_key] = embedding
        return embedding

    def _real_embedding(self, text: str) -> List[float]:
        """调用 OpenAI API 获取真实 embedding

        Args:
            text: 文本内容

        Returns:
            embedding 向量
        """
        try:
            response = self._client.embeddings.create(
                model=self.embedding_model,
                input=text[:8000]  # OpenAI embedding 有 8000 token 限制
            )
            return response.data[0].embedding
        except Exception as e:
            logger.warning(f"Embedding API 调用失败: {e}，使用 mock 模式")
            self._is_mock = True
            return self._mock_embedding(text)

    @staticmethod
    def _mock_embedding(text: str) -> List[float]:
        """生成 mock embedding（基于文本特征的确定性伪随机向量）

        Args:
            text: 文本内容

        Returns:
            伪随机但确定的 embedding 向量
        """
        np.random.seed(hash(text) % (2**31))
        # 生成一个稀疏向量，模拟真实 embedding 的特性
        vec = np.random.randn(1536) * 0.02  # 小幅度随机
        # 添加基于文本内容的确定性信号
        words = re.findall(r'\w+', text.lower())
        for i, word in enumerate(words[:50]):  # 取前50个词
            seed = hash(word) % 1536
            vec[seed] += 0.1 * np.sin(i * np.pi / len(words)) if words else 0
        # L2 归一化
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec.tolist()

    def compute_similarity(self, real_text: str, template_text: str) -> float:
        """计算两个文本的余弦相似度

        Args:
            real_text: 真实病历文本
            template_text: 模板病历文本

        Returns:
            相似度分数 (0-1)
        """
        if not real_text or not template_text:
            return 0.0

        real_emb = np.array(self.get_embedding(real_text)).reshape(1, -1)
        template_emb = np.array(self.get_embedding(template_text)).reshape(1, -1)

        similarity = cosine_similarity(real_emb, template_emb)[0][0]
        return float(np.clip(similarity, -1.0, 1.0))

    def _split_into_segments(self, text: str, window_size: int = 200, overlap: int = 50) -> List[Tuple[int, str]]:
        """将文本分割成重叠的片段

        Args:
            text: 文本内容
            window_size: 窗口大小（字符数）
            overlap: 重叠大小

        Returns:
            List of (start_pos, segment_text)
        """
        if len(text) <= window_size:
            return [(0, text)]

        segments = []
        start = 0
        while start < len(text):
            end = min(start + window_size, len(text))
            # 尝试在句子边界（句号、换行）处分割
            if end < len(text):
                # 找最后一个标点或换行
                boundary = text.rfind('\n', start + window_size // 2, end)
                if boundary > start:
                    end = boundary + 1
            segments.append((start, text[start:end]))
            start = end - overlap if end < len(text) else end
            if start >= len(text):
                break

        return segments

    def find_deviation_segments(
        self,
        real_text: str,
        template_text: str,
        threshold: float = 0.7
    ) -> List[DeviationSegment]:
        """使用滑动窗口定位偏离段落

        Args:
            real_text: 真实病历文本
            template_text: 模板病历文本
            threshold: 偏离度阈值（低于此值的片段标记为偏离）

        Returns:
            偏离段落列表
        """
        if not real_text or not template_text:
            return []

        # 分割真实病历
        real_segments = self._split_into_segments(real_text)
        template_segments = self._split_into_segments(template_text)

        deviations = []
        for start_pos, real_seg in real_segments:
            if not real_seg.strip():
                continue

            # 找最相似的模板片段
            best_sim = 0.0
            best_template = template_text[:200]
            for _, template_seg in template_segments:
                sim = self.compute_similarity(real_seg, template_seg)
                if sim > best_sim:
                    best_sim = sim
                    best_template = template_seg

            if best_sim < threshold:
                # 提取缺失的关键词
                missing = self._find_missing_keywords(real_seg, best_template)
                deviations.append(DeviationSegment(
                    start_pos=start_pos,
                    end_pos=start_pos + len(real_seg),
                    real_text=real_seg,
                    template_text=best_template,
                    similarity=best_sim,
                    missing_keywords=missing
                ))

        # 合并相邻的偏离片段
        return self._merge_adjacent_deviations(deviations)

    def _find_missing_keywords(self, real_text: str, template_text: str) -> List[str]:
        """检测真实病历中缺失的模板关键词

        Args:
            real_text: 真实病历文本
            template_text: 模板病历文本

        Returns:
            缺失的关键词列表
        """
        # 从模板中提取有意义的词（长度>=2的词）
        template_words = set(
            w.lower() for w in re.findall(r'[\w]{2,}', template_text)
            if w not in {'的', '了', '在', '是', '和', '与', '或', '等', '及', '为', '有', '无', '未', '可', '能', '各'}
        )
        real_words = set(w.lower() for w in re.findall(r'[\w]{2,}', real_text))

        # 找出模板中有但真实病历中缺失的关键词
        missing = template_words - real_words

        # 只返回在模板中多次出现的重要词
        word_counts = {}
        for w in re.findall(r'[\w]{2,}', template_text.lower()):
            if w in missing and w not in {'的', '了', '在', '是', '和'}:
                word_counts[w] = word_counts.get(w, 0) + 1

        # 返回出现次数>=2的缺失词
        return sorted([w for w, c in word_counts.items() if c >= 2], key=lambda x: -word_counts[x])[:10]

    def _merge_adjacent_deviations(self, deviations: List[DeviationSegment], max_gap: int = 50) -> List[DeviationSegment]:
        """合并相邻的偏离片段

        Args:
            deviations: 偏离片段列表
            max_gap: 最大间距（超过此间距则不合并）

        Returns:
            合并后的偏离片段列表
        """
        if not deviations:
            return []

        # 按起始位置排序
        sorted_devs = sorted(deviations, key=lambda d: d.start_pos)
        merged = [sorted_devs[0]]

        for dev in sorted_devs[1:]:
            last = merged[-1]
            if dev.start_pos - last.end_pos <= max_gap:
                # 合并
                last.end_pos = max(last.end_pos, dev.end_pos)
                last.real_text = last.real_text + dev.real_text
                last.similarity = min(last.similarity, dev.similarity)
                last.missing_keywords = list(set(last.missing_keywords + dev.missing_keywords))
            else:
                merged.append(dev)

        return merged

    def compute_keyword_score(
        self,
        real_text: str,
        template_text: str,
        required_keywords: Optional[List[str]] = None
    ) -> Tuple[float, List[str]]:
        """计算关键词匹配分数

        Args:
            real_text: 真实病历文本
            template_text: 模板病历文本
            required_keywords: 必须包含的关键词列表

        Returns:
            (关键词分数, 缺失的关键词列表)
        """
        if required_keywords is None:
            # 从模板中自动提取关键词
            required_keywords = self._extract_keywords(template_text)

        if not required_keywords:
            return 1.0, []

        real_lower = real_text.lower()
        found = sum(1 for kw in required_keywords if kw.lower() in real_lower)
        missing = [kw for kw in required_keywords if kw.lower() not in real_lower]

        score = found / len(required_keywords) if required_keywords else 1.0
        return score, missing

    def _extract_keywords(self, text: str, max_keywords: int = 20) -> List[str]:
        """从文本中提取关键词

        Args:
            text: 文本内容
            max_keywords: 最大关键词数量

        Returns:
            关键词列表
        """
        # 停用词
        stopwords = {
            '的', '了', '在', '是', '和', '与', '或', '等', '及', '为', '有', '无',
            '未', '可', '能', '各', '将', '已', '仍', '又', '再', '对', '以', '于',
            '上', '下', '中', '内', '外', '后', '前', '本', '该', '此', '其', '所',
            '时', '日', '月', '年', '次', '例', '种', '类', '型', '者', '人', '名'
        }

        words = re.findall(r'[\w]{2,}', text.lower())
        word_freq = {}
        for w in words:
            if w not in stopwords and len(w) >= 2:
                word_freq[w] = word_freq.get(w, 0) + 1

        # 按频率排序
        sorted_words = sorted(word_freq.items(), key=lambda x: -x[1])
        return [w for w, _ in sorted_words[:max_keywords]]

    def compare(
        self,
        record_id: str,
        record_type: str,
        real_text: str,
        template_text: str,
        rule_keywords: Optional[List[str]] = None,
        rule_id: Optional[str] = None,
        rule_description: Optional[str] = None,
        vector_weight: float = 0.7,
        keyword_weight: float = 0.3,
        deviation_threshold: float = 0.7
    ) -> ComparisonResult:
        """完整比较流程

        Args:
            record_id: 病历ID
            record_type: 病历类型
            real_text: 真实病历文本
            template_text: 模板病历文本
            rule_keywords: 规则要求的关键词列表
            rule_id: 关联的规则ID
            rule_description: 关联的规则描述
            vector_weight: 向量相似度权重
            keyword_weight: 关键词匹配权重
            deviation_threshold: 偏离度阈值

        Returns:
            比较结果
        """
        # 计算向量相似度
        vector_sim = self.compute_similarity(real_text, template_text)

        # 计算关键词分数
        keyword_score, missing = self.compute_keyword_score(real_text, template_text, rule_keywords)

        # 找偏离段落
        deviation_segments = self.find_deviation_segments(real_text, template_text, deviation_threshold)

        # 综合偏离度分数（相似度转偏离度）
        vector_deviation = 1.0 - vector_sim
        keyword_deviation = 1.0 - keyword_score
        overall_deviation = vector_weight * vector_deviation + keyword_weight * keyword_deviation

        # 收集所有缺失关键词
        all_missing = list(set(missing + [kw for seg in deviation_segments for kw in seg.missing_keywords]))

        return ComparisonResult(
            record_id=record_id,
            record_type=record_type,
            overall_score=overall_deviation,
            vector_similarity=vector_sim,
            keyword_score=keyword_score,
            deviation_segments=deviation_segments,
            missing_keywords=all_missing[:20],  # 最多保留20个
            rule_id=rule_id,
            rule_description=rule_description
        )
