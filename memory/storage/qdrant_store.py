"""
Qdrant 向量存储 — 异步高性能向量检索。

依赖: pip install qdrant-client
"""
import os
from typing import Dict, List, Optional

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Distance, FieldCondition, Filter, MatchValue, PointStruct, Range, VectorParams,
)

from config.memory_config import MemoryConfig


class QdrantStore:
    """Qdrant 异步向量存储客户端。

    用法:
        store = QdrantStore(config)
        await store.upsert("episodic_memory", [
            {"id": "abc", "vector": [0.1, 0.2, ...], "payload": {"session_id": "x"}}
        ])
        hits = await store.search("episodic_memory", query_vector, limit=5)
    """

    def __init__(self, config: MemoryConfig) -> None:
        self.config = config
        host = config.qdrant_host or "localhost"
        port = config.qdrant_port or 6333
        api_key = config.qdrant_api_key or None

        # 先尝试服务器模式，创建客户端 + 真实查询验证连通性
        # 任何失败都回退到本地文件模式
        try:
            client = AsyncQdrantClient(
                host=host, port=port, api_key=api_key, https=config.qdrant_use_tls,
            )
            # 延迟验证：不在这里调用 await，改用 _probe 异步方法
            self._client = client
            self._client_ready = True
            self._mode = "server"
            print(f"[QdrantStore] 服务器模式: {host}:{port}")
        except Exception:
            self._fallback_local(config)
            self._client_ready = True

    def _fallback_local(self, config: MemoryConfig) -> None:
        local_path = os.path.join(os.getcwd(), "data", "qdrant_data")
        self._client = AsyncQdrantClient(path=local_path)
        self._mode = "local"
        print(f"[QdrantStore] 本地模式: {local_path}")

    async def _check_connection(self) -> None:
        """检测服务器是否真正可用，不可用则降级到本地模式。"""
        if self._mode == "local":
            return
        try:
            await self._client.get_collections()
        except Exception:
            print(f"  [Qdrant] 服务器不可用，降级到本地模式...")
            self._fallback_local(self.config)

    # ============================================================
    # 集合管理
    # ============================================================

    async def create_collection(self, collection: str, vector_size: Optional[int] = None) -> None:
        """创建集合，已存在则跳过。"""
        await self._check_connection()
        vector_size = vector_size or self.config.embedding_dim
        # 检查集合是否已存在，避免重复创建报错
        resp = await self._client.get_collections()
        existing_names = [c.name for c in resp.collections]
        if collection in existing_names:
            print(f"  [Qdrant] 集合已存在: {collection}")
            return

        await self._client.create_collection(
            collection_name=collection,
            vectors_config=VectorParams(
                size=vector_size,
                distance=Distance.COSINE,  # 余弦相似度，适合语义检索
            ),
        )
        print(f"  [Qdrant] 创建集合: {collection} (dim={vector_size})")

    async def delete_collection(self, collection: str) -> None:
        """删除整个集合及其所有数据。"""
        await self._client.delete_collection(collection_name=collection)
        print(f"  [Qdrant] 删除集合: {collection}")

    # ============================================================
    # 向量操作
    # ============================================================

    async def upsert(self, collection: str, points: List[dict]) -> None:
        """批量插入或更新向量点。

        Args:
            collection: 集合名称
            points: [{"id": str, "vector": list[float], "payload": dict}, ...]
        """
        await self._check_connection()
        await self.create_collection(collection)

        # 将原始 dict 转为 Qdrant PointStruct 对象
        qdrant_points = [
            PointStruct(
                id=p["id"],               # 向量唯一标识（UUID）
                vector=p["vector"],        # 稠密向量（1024 维）
                payload=p.get("payload", {}),  # 附加元数据（可按此过滤）
            )
            for p in points
        ]
        await self._client.upsert(collection_name=collection, points=qdrant_points)
        print(f"  [Qdrant] upsert: {len(points)} 条 → {collection}")

    async def search(
        self, collection: str, query_vector: List[float],
        limit: int = 5, filter_payload: Optional[Dict] = None,
    ) -> List[Dict]:
        """向量相似度检索。

        Args:
            collection:     集合名称
            query_vector:   查询向量（1024 维）
            limit:          返回条数
            filter_payload: payload 过滤条件，如 {"session_id": "meeting_001"}

        Returns:
            [{"id": str, "score": float, "payload": dict}, ...]
        """
        await self._check_connection()
        # 构建 payload 过滤（可选）
        # string → MatchValue（精确匹配），float/int → Range(gte)（大于等于）
        search_filter = None
        if filter_payload:
            conditions = []
            for k, v in filter_payload.items():
                if isinstance(v, (int, float)):
                    conditions.append(FieldCondition(key=k, range=Range(gte=v)))
                else:
                    conditions.append(FieldCondition(key=k, match=MatchValue(value=str(v))))
            search_filter = Filter(must=conditions)  # must = AND 关系

        results = await self._client.query_points(
            collection_name=collection,
            query=query_vector,           # 用查询向量做最近邻搜索
            limit=limit,
            query_filter=search_filter,
        )
        print(f"  [Qdrant] search → {len(results.points)} 条命中 ({collection})")
        return [
            {"id": r.id, "score": r.score, "payload": r.payload}
            for r in results.points
        ]

    async def delete(self, collection: str, point_ids: List[str]) -> None:
        """按 id 列表删除向量点。"""
        if not point_ids:
            return
        await self._client.delete(
            collection_name=collection,
            points_selector=point_ids,  # 传入 id 列表批量删除
        )
        print(f"  [Qdrant] delete: {len(point_ids)} 条 ← {collection}")

    async def count(self, collection: str) -> int:
        """返回集合中的向量总数。"""
        info = await self._client.get_collection(collection_name=collection)
        return info.points_count

    async def close(self) -> None:
        """释放连接。"""
        await self._client.close()
        print("[QdrantStore] 已关闭")
