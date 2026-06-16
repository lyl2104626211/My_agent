import math
import re
import time
from http import HTTPStatus
from typing import List

import dashscope
import jieba

from config.memory_config import MemoryConfig
from memory.base import BaseMemory, MemoryItem


class WorkingMemory(BaseMemory):
    """工作记忆实现

    特点：
    - 容量有限（默认50条）+ TTL自动清理
    - 纯内存存储，访问速度极快
    - 混合检索：DashScope 语义向量 + 关键词匹配
    """

    def __init__(self, config: MemoryConfig) -> None:
        super().__init__(config)
        self.max_capacity: int = config.working_memory_capacity or 50
        self.max_age_seconds: int = config.working_memory_ttl or 3600
        self.memories: List[MemoryItem] = []

    # ============================================================
    # 内部工具方法
    # ============================================================

    def _tokenize(self, text: str) -> List[str]:
        """搜索分词：jieba 搜索模式处理中文，正则保留英文/数字关键词。"""
        text = text.lower()
        # jieba 的搜索引擎模式会切出更细的中文词，适合关键词召回。
        chinese_tokens = jieba.cut_for_search(text)
        ascii_tokens = re.findall(r"[a-z0-9]+", text)
        tokens = [token.strip() for token in [*chinese_tokens, *ascii_tokens]]
        result = sorted({token for token in tokens if len(token) >= 2})
        print(f"  [tokenize] \"{text[:40]}...\" → {result}")
        return result

    def _embed(self, text: str) -> List[float]:
        """调用 DashScope 千问嵌入模型，返回向量。"""
        print(f"  [embed] 请求 DashScope | model={self.config.embedding_model} dim={self.config.embedding_dim}")
        print(f"         输入: \"{text[:50]}{'...' if len(text) > 50 else ''}\"")

        resp = dashscope.TextEmbedding.call(
            model=self.config.embedding_model,
            input=text,
            dimension=self.config.embedding_dim,
            api_key=self.config.dashscope_api_key,
        )
        if resp.status_code != HTTPStatus.OK:
            raise RuntimeError(f"DashScope embedding 失败: {resp.code} {resp.message}")

        vec = resp.output["embeddings"][0]["embedding"]
        print(f"         返回: dim={len(vec)} 前5维={[round(v, 4) for v in vec[:5]]} tokens={resp.usage.get('total_tokens', '?')}")
        return vec

    def _cosine_similarity(self, a: List[float], b: List[float]) -> float:
        """两个向量的余弦相似度，范围 0~1。"""
        if not a or not b:
            return 0.0
        dot = sum(ai * bi for ai, bi in zip(a, b))
        norm_a = math.sqrt(sum(ai * ai for ai in a))
        norm_b = math.sqrt(sum(bi * bi for bi in b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    # ---- 过期清理 ----

    def _expire_old_memories(self) -> None:
        """清理超过 TTL 的记忆。"""
        now = time.time()
        expired = []
        survived = []
        for m in self.memories:
            if m.ttl is not None and (now - m.timestamp) > m.ttl:
                expired.append(m)
            else:
                survived.append(m)
        self.memories = survived
        if expired:
            print(f"\n{'='*60}")
            print(f"[过期清理] 移除 {len(expired)} 条:")
            for m in expired:
                age = now - m.timestamp
                print(f"  [X][{m.id[:8]}] age={age:.0f}s ttl={m.ttl}s \"{m.content[:40]}...\"")
            print(f"  剩余 {len(self.memories)} 条")
            print(f"{'='*60}\n")

    # ---- 优先级淘汰 ----

    def _remove_lowest_priority_memory(self) -> None:
        """移除综合评分最低的记忆。"""
        if not self.memories:
            return
        now = time.time()

        print(f"\n[容量淘汰] 当前 {len(self.memories)}/{self.max_capacity}，需要腾位...")

        lowest_idx = 0
        lowest_score = float("inf")
        for i, m in enumerate(self.memories):
            time_decay = 1.0 / (1.0 + (now - m.timestamp) / 3600)
            score = time_decay * (0.8 + m.importance * 0.4)
            print(f"  [{m.id[:8]}] time_decay={time_decay:.4f} imp_weight={0.8 + m.importance * 0.4:.4f} → score={score:.4f}")
            if score < lowest_score:
                lowest_score = score
                lowest_idx = i

        removed = self.memories.pop(lowest_idx)
        print(f"  [X]淘汰: [{removed.id[:8]}] \"{removed.content[:40]}...\" (score={lowest_score:.4f})")
        print(f"  剩余 {len(self.memories)} 条\n")

    # ---- 关键词匹配 ----

    def _calculate_keyword_score(self, query: str, content: str) -> float:
        """关键词命中率：query 分词后，有多少词能在 content 中命中。"""
        query_tokens = set(self._tokenize(query))
        if not query_tokens:
            return 0.0
        content_tokens = set(self._tokenize(content))
        content_lower = content.lower()

        hits = {
            token
            for token in query_tokens
            if token in content_tokens or token in content_lower
        }
        score = len(hits) / len(query_tokens)
        print(f"  [keyword] query_tokens={query_tokens}")
        print(f"            content_tokens={content_tokens}")
        print(f"            hits={hits} → score={score:.4f}")
        return score

    # ---- 时间衰减 ----

    def _calculate_time_decay(self, ts: float) -> float:
        """指数时间衰减：距今越近 → 越接近 1.0。"""
        age = time.time() - ts
        half_life = self.max_age_seconds / 4
        decay = math.exp(-math.log(2) * age / max(half_life, 1))
        print(f"  [time_decay] age={age:.1f}s half_life={half_life:.0f}s → decay={decay:.4f}")
        return decay

    # ============================================================
    # 公开接口
    # ============================================================

    def add(self, memory_item: MemoryItem) -> str:
        """添加一条工作记忆，返回 memory_id。

        自动调用 DashScope 生成语义向量并存入 memory_item.embedding。
        """
        print(f"\n{'='*60}")
        print("[add] 开始添加记忆...")
        print(f"  id={memory_item.id}")
        print(f"  content=\"{memory_item.content}\"")
        print(f"  importance={memory_item.importance} ttl={memory_item.ttl}")

        self._expire_old_memories()

        if len(self.memories) >= self.max_capacity:
            self._remove_lowest_priority_memory()

        # 嵌入
        memory_item.embedding = self._embed(memory_item.content)
        self.memories.append(memory_item)

        print(f"  [OK] 添加成功! 当前 {len(self.memories)}/{self.max_capacity} 条")
        print(f"{'='*60}\n")
        return memory_item.id

    def retrieve(self, query: str, limit: int = 5, **kwargs) -> List[MemoryItem]:
        """混合检索：DashScope 语义向量 + 关键词匹配 + 时间衰减 + 重要性加权。

        Args:
            query: 查询字符串。
            limit: 返回条数上限。
        """
        print(f"\n{'='*60}")
        print(f"[retrieve] 查询: \"{query}\" | limit={limit}")

        self._expire_old_memories()

        if not self.memories:
            print("  记忆为空，返回 []")
            print("=" * 60 + "\n")
            return []

        # 查询向量
        print("\n  >>> Step 1: 嵌入查询文本...")
        query_embedding = self._embed(query)

        print(f"\n  >>> Step 2: 逐条评分 (共 {len(self.memories)} 条)...")
        print(f"  {'记忆':<36s} {'vec':>6s} {'key':>6s} {'raw':>6s} {'decay':>6s} {'imp':>6s} {'FINAL':>7s}")
        print(f"  {'─'*36} {'─'*6} {'─'*6} {'─'*6} {'─'*6} {'─'*6} {'─'*7}")

        scored: List[tuple[float, MemoryItem]] = []
        for memory in self.memories:
            vector_score = self._cosine_similarity(query_embedding, memory.embedding or [])
            keyword_score = self._calculate_keyword_score(query, memory.content)

            base_relevance = vector_score * 0.7 + keyword_score * 0.3 if vector_score > 0 else keyword_score

            time_decay = self._calculate_time_decay(memory.timestamp)
            importance_weight = 0.8 + memory.importance * 0.4
            final_score = base_relevance * time_decay * importance_weight

            short = memory.content[:34]
            print(f"  {short:<36s} {vector_score:6.4f} {keyword_score:6.4f} {base_relevance:6.4f} {time_decay:6.4f} {importance_weight:6.4f} {final_score:7.4f}")

            if final_score > 0:
                scored.append((final_score, memory))

        scored.sort(key=lambda x: x[0], reverse=True)
        results = [memory for _, memory in scored[:limit]]

        print(f"\n  >>> Step 3: 排序结果 (top {len(results)}):")
        for i, m in enumerate(results):
            print(f"    #{i+1} [{m.id[:8]}] imp={m.importance:.1f} \"{m.content[:50]}\"")

        print(f"{'='*60}\n")
        return results
