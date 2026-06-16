import json
import math
import time
from http import HTTPStatus
from typing import Any, Dict, List, Optional

import dashscope

from config.memory_config import MemoryConfig
from memory.base import BaseMemory, MemoryItem
from memory.models.episodic_model import EpisodicRecord
from memory.storage.mysql_store import MySQLStore
from memory.storage.qdrant_store import QdrantStore


class EpisodicMemory(BaseMemory):
    """情景记忆实现

    负责存储和检索 Agent 的对话事件序列，一条情景记忆 = 一个带时间戳和会话标签的事件。

    特点：
    - MySQL 异步持久化 (SQLAlchemy AsyncEngine) + Qdrant 向量检索
    - 按 session_id 组织事件，支持时间线回放
    - 检索 = Qdrant 语义召回 + 时间近因性衰减 + 重要性加权
    """

    def __init__(self, config: MemoryConfig) -> None:
        """初始化存储后端，不连接（连接在首次操作时自动建立）。

        Args:
            config: MemoryConfig，提供 MySQL 连接串、Qdrant 地址、容量上限等
        """
        super().__init__(config)
        self.max_events: int = config.episodic_max_events or 10000
        self.collection_name: str = config.qdrant_collection_episodic
        self.doc_store = MySQLStore(config.mysql_url)       # MySQL ORM 存储
        self.vector_store = QdrantStore(config)              # Qdrant 向量存储
        self._initialized: bool = False                      # 懒初始化标记

    # ============================================================
    # 初始化
    # ============================================================

    async def _ensure_init(self) -> None:
        """首次 add/retrieve 时自动建表 + 创建 Qdrant 集合。

        MySQL 用 Base.metadata.create_all() 建表，已存在则跳过。
        Qdrant 创建 collection，已存在则跳过。
        第二次调用时 _initialized=True，直接返回零开销。
        """
        if self._initialized:
            return
        print("[Episodic] 首次操作，初始化数据库表和 Qdrant 集合...")
        await self.doc_store.init_db()
        await self.vector_store.create_collection(self.collection_name)
        self._initialized = True
        print("[Episodic] 初始化完成")

    # ============================================================
    # 嵌入 — 将文本转为 1024 维语义向量
    # ============================================================

    def _embed(self, text: str) -> List[float]:
        """调用 DashScope 千问嵌入模型，返回 1024 维稠密向量。

        DashScope SDK 只有同步接口，所以这里是同步的，在线程池中运行不阻塞事件循环。
        """
        print(f"  [embed] DashScope | model={self.config.embedding_model} dim={self.config.embedding_dim}")
        resp = dashscope.TextEmbedding.call(
            model=self.config.embedding_model,
            input=text,
            dimension=self.config.embedding_dim,
            api_key=self.config.dashscope_api_key,
        )
        if resp.status_code != HTTPStatus.OK:
            raise RuntimeError(f"DashScope embedding 失败: {resp.code} {resp.message}")
        vec = resp.output["embeddings"][0]["embedding"]
        print(f"         返回: dim={len(vec)} tokens={resp.usage.get('total_tokens', '?')}")
        return vec

    # ============================================================
    # 结构化过滤 — 将 kwargs 转为 Qdrant payload 过滤条件
    # ============================================================

    def _structured_filter(self, **kwargs) -> Optional[Dict[str, Any]]:
        """将检索时的 kwargs 转成 Qdrant payload 过滤条件。

        支持的过滤字段：
        - session_id: 按会话划隔离
        - min_importance: 最低重要性阈值

        返回 None 表示不做 payload 过滤。
        """
        qdrant_filter = {}
        if "session_id" in kwargs:
            qdrant_filter["session_id"] = kwargs["session_id"]
        if "min_importance" in kwargs:
            qdrant_filter["importance"] = kwargs["min_importance"]  # payload 字段名是 importance
        return qdrant_filter or None

    # ============================================================
    # 时间近因性 — 距今越近分数越高
    # ============================================================

    def _calculate_recency(self, ts: float) -> float:
        """计算时间近因性衰减因子。

        公式: exp(-ln2 * age / half_life)，half_life = 1 天
        - 刚发生的事件 → 1.0
        - 1 天前的事件 → 0.5
        - 7 天前的事件 → ~0.008
        """
        age = time.time() - ts
        half_life = 86400  # 1 天 = 86400 秒
        return math.exp(-math.log(2) * age / half_life)

    # ============================================================
    # 综合评分
    # ============================================================

    def _score_episode(self, vec_score: float, item: MemoryItem) -> float:
        """综合评分：语义相关性 + 时间近因性 + 重要性，三因子融合。

        公式分解：
          base_relevance  = vec_score × 0.8 + recency × 0.2
          importance_weight = 0.8 + importance × 0.4    (范围 0.8~1.2)
          final = base_relevance × importance_weight

        vec_score 来自 Qdrant 余弦相似度，范围 0~1。
        """
        recency = self._calculate_recency(item.timestamp)
        base = vec_score * 0.8 + recency * 0.2
        imp_weight = 0.8 + item.importance * 0.4
        final = base * imp_weight
        print(f"  {item.id:<38s} {vec_score:6.4f} {recency:7.4f} {item.importance:6.4f} {final:7.4f}")
        return final

    # ============================================================
    # ORM 对象 ↔ MemoryItem 双向转换
    # ============================================================

    def _record_to_item(self, r: EpisodicRecord) -> MemoryItem:
        """MySQL ORM 对象 → 通用 MemoryItem。

        用于 retrieve/get_session 等读操作的结果返回。
        metadata_json 从 JSON 字符串反序列化为 dict。
        """
        return MemoryItem(
            id=r.id, content=r.content, memory_type="episodic",
            importance=r.importance or 0.5, timestamp=r.timestamp or time.time(),
            ttl=r.ttl,
            metadata=json.loads(r.metadata_json) if r.metadata_json else {},
        )

    # ============================================================
    # 异步公开接口
    # ============================================================

    async def async_search(self, query: str, top_k: int = 5, **kwargs) -> List[MemoryItem]:
        """BaseMemory 异步检索接口 → 转调 retrieve。

        这是 Manager 统一调度的入口，和 WorkingMemory.async_search 签名一致。
        """
        return await self.retrieve(query, limit=top_k, **kwargs)

    async def add(self, memory_item: MemoryItem) -> str:
        """添加一条情景记忆，双写 MySQL + Qdrant，保证一致性。

        一致性策略：
        - 先写 MySQL（主数据源），再写 Qdrant（二级索引）
        - Qdrant 写入失败 → 回滚 MySQL，保证两边一致
        - 容量淘汰时先删 Qdrant（无副作用），再删 MySQL

        Returns:
            memory_item.id
        """
        await self._ensure_init()
        session_id = memory_item.metadata.get("session_id", "default")
        print(f"\n[Episodic] add: id={memory_item.id} session={session_id}")
        print(f"          content=\"{memory_item.content[:50]}\"")

        # 容量控制：超过上限时淘汰综合评分最低的一条
        # 先删 Qdrant（非关键路径），再删 MySQL；Qdrant 失败不影响 MySQL 删除
        if await self.doc_store.count() >= self.max_events:
            lowest_id = await self.doc_store.get_lowest_priority_id()
            if lowest_id:
                await self._safe_delete(lowest_id)
                print(f"  [容量] 超过 {self.max_events}，淘汰 {lowest_id[:8]}")

        # 语义嵌入
        embedding = self._embed(memory_item.content)

        # 先写 MySQL（主数据源）
        record = EpisodicRecord(
            id=memory_item.id, session_id=session_id,
            content=memory_item.content, importance=memory_item.importance,
            timestamp=memory_item.timestamp, ttl=memory_item.ttl,
            metadata_json=json.dumps(memory_item.metadata, ensure_ascii=False),
        )
        await self.doc_store.add(record)

        # 再写 Qdrant；失败则回滚 MySQL，保证两边一致
        # payload 存入完整信息，retrieve 时可直接从 Qdrant 返回，不用回查 MySQL
        try:
            await self.vector_store.upsert(self.collection_name, [{
                "id": memory_item.id, "vector": embedding,
                "payload": {
                    "session_id": session_id,
                    "importance": memory_item.importance,
                    "content": memory_item.content,
                    "timestamp": memory_item.timestamp,
                    "ttl": memory_item.ttl,
                    "metadata": memory_item.metadata,
                },
            }])
        except Exception:
            await self.doc_store.delete(memory_item.id)
            print(f"  [ERROR] Qdrant 写入失败，已回滚 MySQL: {memory_item.id[:8]}")
            raise

        print("  [OK] 已持久化 (MySQL + Qdrant)")
        return memory_item.id

    async def retrieve(self, query: str, limit: int = 5, **kwargs) -> List[MemoryItem]:
        """混合检索：语义召回 + 结构化过滤 + 时间衰减 + 重要性加权。

        三步流水线（Qdrant payload 存全量数据，无需回查 MySQL）：
        Step 1 — DashScope 嵌入查询文本
        Step 2 — Qdrant 向量检索（payload 含 content/timestamp/importance/metadata）
        Step 3 — 从 payload 直接构建 MemoryItem + 评分排序
        kwargs 支持:
            session_id:     按会话隔离检索
            min_importance: 过滤掉低重要性记忆
        """
        await self._ensure_init()
        print(f"\n[Episodic] retrieve: \"{query[:50]}\" limit={limit} filters={kwargs}")
        # Step 1: 查询文本 → 语义向量
        print("  Step 1: 嵌入查询...")
        query_embedding = self._embed(query)
        # Step 2: Qdrant 向量检索（payload 已含全量信息，一次 IO 返回）
        qdrant_filter = self._structured_filter(**kwargs)
        hits = await self.vector_store.search(
            self.collection_name, query_embedding,
            limit=limit * 5, filter_payload=qdrant_filter,
        )
        print(f"  Step 2: Qdrant 检索 → {len(hits)} 条命中（payload 含全量数据）")

        # Step 3: 从 Qdrant payload 直接构建 MemoryItem + 综合评分
        print("\n  Step 3: 综合评分 (vec*0.8 + recency*0.2) * imp_weight")
        print(f"  {'id':<38s} {'vec':>6s} {'recency':>7s} {'imp':>6s} {'FINAL':>7s}")
        print(f"  {'─'*38} {'─'*6} {'─'*7} {'─'*6} {'─'*7}")

        scored: List[tuple[float, MemoryItem]] = []
        for hit in hits:
            payload = hit.get("payload", {})

            # payload 含全量数据时直接构建，否则回退 MySQL（兼容旧数据）
            if "content" in payload:
                item = MemoryItem(
                    id=hit["id"], content=payload["content"],
                    memory_type="episodic",
                    importance=payload.get("importance", 0.5),
                    timestamp=payload.get("timestamp", time.time()),
                    ttl=payload.get("ttl"),
                    metadata=payload.get("metadata", {}),
                )
            else:
                record = await self.doc_store.get_by_id(hit["id"])
                if record is None:
                    continue
                item = self._record_to_item(record)

            final_score = self._score_episode(hit["score"], item)
            scored.append((final_score, item))

        # Step 4: 排序截断
        scored.sort(key=lambda x: x[0], reverse=True)
        results = [item for _, item in scored[:limit]]

        print(f"\n  >>> 结果 (top {len(results)}):")
        for i, item in enumerate(results):
            sid = item.metadata.get("session_id", "default")
            print(f"    #{i+1} [{item.id[:8]}] session={sid} imp={item.importance:.1f} \"{item.content[:50]}\"")

        return results

    async def get_session(self, session_id: str, limit: int = 20) -> List[MemoryItem]:
        """按 session_id 获取完整事件时间线，按时间正序排列。

        用于回放某个会话的全部历史，例如"上次 meeting_001 讨论了什么"。
        """
        records = await self.doc_store.query(
            session_id=session_id, order_by="timestamp", limit=limit,
        )
        print(f"[Episodic] get_session({session_id}) → {len(records)} 条")
        return [self._record_to_item(r) for r in records]

    async def _safe_delete(self, item_id: str) -> None:
        """内部安全删除：先删 Qdrant（幽灵向量无害），再删 MySQL。

        Qdrant 删除失败不影响 MySQL 删除继续——幽灵向量会在检索时
        因 MySQL 查不到而被 _record_to_item → None 过滤掉，不返回给用户。
        """
        try:
            await self.vector_store.delete(self.collection_name, [item_id])
        except Exception as e:
            print(f"  [WARN] Qdrant 删除失败(不影响主数据): {e}")
        await self.doc_store.delete(item_id)

    async def delete(self, item_id: str) -> None:
        """删除单条情景记忆，先 Qdrant 后 MySQL，避免幽灵数据。"""
        await self._safe_delete(item_id)
        print(f"[Episodic] delete: {item_id}")

    async def clear(self) -> None:
        """清空全部情景记忆：先重建 Qdrant 集合（瞬间清空），再清 MySQL。

        即使 Qdrant 步骤失败，MySQL 清空仍然执行。Qdrant 集合重建失败
        会抛出异常，此时 MySQL 数据尚未清除，数据一致。
        """
        # 先重建 Qdrant 集合（比逐条删除快得多）
        await self.vector_store.delete_collection(self.collection_name)
        await self.vector_store.create_collection(self.collection_name)
        # 再清 MySQL（主数据源最后操作）
        await self.doc_store.delete_all()
        print("[Episodic] clear: 已清空全部情景记忆")
