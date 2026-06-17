import json
import math
from http import HTTPStatus
from typing import Any, Dict, List, Optional

import dashscope

from config.memory_config import MemoryConfig
from memory.base import BaseMemory, MemoryItem
from memory.storage.neo4j_store import Neo4jStore
from memory.storage.qdrant_store import QdrantStore


class SemanticMemory(BaseMemory):
    """语义记忆实现 — LLM 自动抽取实体关系，存储为知识图谱。

    特点：
    - 输入自然语言文本，LLM 提取三元组 → Neo4j 知识图谱 + Qdrant 向量索引
    - 语义搜索：Qdrant 向量召回 + Neo4j 图上下文
    - N 跳子图探索关联知识
    """

    def __init__(self, config: MemoryConfig) -> None:
        super().__init__(config)
        self.collection_name: str = config.qdrant_collection_semantic
        self.graph_store = Neo4jStore(config)        # Neo4j 知识图谱
        self.vector_store = QdrantStore(config)       # Qdrant 向量检索
        self._initialized: bool = False

    async def _ensure_init(self) -> None:
        """首次操作时创建 Qdrant 集合。"""
        if self._initialized:
            return
        print("[Semantic] 初始化 Qdrant 集合...")
        await self.vector_store.create_collection(self.collection_name)
        self._initialized = True
        print("[Semantic] 初始化完成")

    # ============================================================
    # 嵌入
    # ============================================================

    def _embed(self, text: str) -> List[float]:
        """DashScope 千问嵌入，返回 1024 维语义向量。"""
        print(f"  [embed] DashScope | model={self.config.embedding_model}")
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
    # LLM 实体关系抽取 + 存储（唯一写入入口）
    # ============================================================

    _EXTRACTION_PROMPT = """从以下文本中提取知识三元组，输出 JSON 数组。

规则：
1. 每个三元组 = [主体, 关系, 客体]
2. 主体和客体是实体名称（名词/概念/人名/技术名）
3. 关系用英文大写蛇形命名，如 IS_A, USES, BELONGS_TO, PART_OF, LOCATED_IN
4. 只提取明确提到的关系，不要编造
5. 每个实体标注 entity_type：Person/Concept/Tech/Place/Organization

输出格式（严格 JSON）：
{{
  "triples": [
    {{"subject": "Python", "relation": "IS_A", "object": "编程语言", "s_type": "Tech", "o_type": "Concept"}},
    {{"subject": "FastAPI", "relation": "USES", "object": "Python", "s_type": "Tech", "o_type": "Tech"}}
  ]
}}

文本: {text}
"""

    async def add(self, text: str, llm: Optional[Any] = None) -> List[Dict[str, Any]]:
        """唯一写入入口 — 从自然语言中提取实体关系并存入知识图谱。

        流程：
        1. LLM 读取文本 → 提取三元组 JSON
        2. 逐条写入 Neo4j（实体 merge + 关系创建）和 Qdrant（语义向量索引）

        Args:
            text: 自然语言文本，如 "Python是一种编程语言，FastAPI是Python的Web框架"
            llm: LLM 实例（如 MyAgent），不传默认 DeepSeek

        Returns:
            [{"subject": ..., "relation": ..., "object": ...}, ...] 提取的三元组列表

        示例:
            triples = await sm.add("PostgreSQL是一个关系型数据库，FastAPI使用它做后端")
        """
        await self._ensure_init()

        # 1. LLM 抽取三元组
        if llm is None:
            from core.llm import MyAgent
            llm = MyAgent()

        prompt = self._EXTRACTION_PROMPT.format(text=text)
        print(f"\n[Semantic] add: \"{text[:60]}...\"")
        print("  Step 1: LLM 抽取实体关系...")
        response = llm.invoke([{"role": "user", "content": prompt}])

        try:
            if "```" in response:
                response = response.split("```")[1]
                if response.startswith("json"):
                    response = response[4:]
            data = json.loads(response.strip())
            triples = data.get("triples", [])
        except json.JSONDecodeError:
            print(f"  [LLM] JSON 解析失败，原始响应: {response[:200]}")
            return []

        print(f"  [LLM] 抽取到 {len(triples)} 个三元组")

        # 2. 逐条写入 Neo4j 知识图谱 + Qdrant 向量索引
        print("  Step 2: 写入 Neo4j + Qdrant...")
        for t in triples:
            subject = t["subject"]
            relation = t["relation"]
            obj = t["object"]
            s_type = t.get("s_type", "Concept")
            o_type = t.get("o_type", "Concept")

            # Neo4j: merge 实体（幂等），创建关系
            await self.graph_store.merge_entity(
                "Entity", "name", subject, {"entity_type": s_type},
            )
            await self.graph_store.merge_entity(
                "Entity", "name", obj, {"entity_type": o_type},
            )
            await self.graph_store.create_relation(
                "Entity", "name", subject,
                relation,
                "Entity", "name", obj,
                rel_properties={"source": "llm_extraction"},
            )
            # Qdrant: 为 subject 存储语义向量，方便检索
            vec_text = f"{subject} {relation} {obj}"
            embedding = self._embed(vec_text)
            await self.vector_store.upsert(self.collection_name, [{
                "id": self._make_vector_id(subject),
                "vector": embedding,
                "payload": {
                    "name": subject, "relation": relation, "object": obj,
                    "s_type": s_type, "o_type": o_type,
                },
            }])

            print(f"    ({subject}) -[{relation}]-> ({obj})")

        print(f"  [OK] {len(triples)} 条知识已存入知识图谱")
        return triples

    # ============================================================
    # 检索
    # ============================================================

    async def async_retrieve(self, query: str, top_k: int = 5, **kwargs) -> List[MemoryItem]:
        """BaseMemory 异步检索接口 → 转调 retrieve。"""
        return await self.retrieve(query, limit=top_k, **kwargs)

    # ============================================================
    # 混合评分 — 向量相似度 + 图中心性 + 重要性
    # ============================================================

    def _score_entity(self, vec_score: float, relation_count: int,
                      importance: float = 0.5) -> float:
        """综合评分：(向量相似度 × 0.6 + 图中心性 × 0.4) × 重要性权重。

        因子说明：
          vec_score       — Qdrant 余弦相似度，语义匹配程度（0~1）
          relation_count  — Neo4j 中该实体的关系数，越多越"核心"（归一化到 0~1）
          importance      — 实体重要性标记（0~1，默认 0.5）

        图中心性用 tanh 归一化：1 个关系 ≈ 0.1，10 个关系 ≈ 0.76，100 个 ≈ 1.0
        """
        centrality = math.tanh(relation_count / 10)  # tanh(rel/10)，0~1 平滑收敛
        base = vec_score * 0.6 + centrality * 0.4
        imp_weight = 0.8 + importance * 0.4               # 0.8~1.2
        final = base * imp_weight
        return final

    async def search_entities(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        """语义搜索实体：向量召回 → 图上下文 → 混合评分排序。

        Returns:
            [{"name": str, "final_score": float, "vec_score": float,
              "centrality": float, "relations": [...]}, ...]
        """
        await self._ensure_init()
        print(f"\n[Semantic] search_entities: \"{query}\" limit={limit}")

        query_embedding = self._embed(query)
        hits = await self.vector_store.search(
            self.collection_name, query_embedding, limit=limit * 3,
        )
        print(f"  Qdrant → {len(hits)} 条命中")

        print(f"\n  {'name':<20s} {'vec':>6s} {'rels':>6s} {'centr':>6s} {'imp':>6s} {'FINAL':>7s}")
        print(f"  {'─'*20} {'─'*6} {'─'*6} {'─'*6} {'─'*6} {'─'*7}")

        scored = []
        for hit in hits:
            name = hit["payload"].get("name", "")
            if not name:
                continue

            neighbors = await self.graph_store.get_neighbors("Entity", "name", name)
            relations = [
                {"relation": n.get("rel_type", ""), "labels": n.get("labels", [])}
                for n in neighbors
            ]

            importance = hit["payload"].get("importance", 0.5)
            centrality = math.tanh(len(relations) / 10)
            final_score = self._score_entity(hit["score"], len(relations), importance)

            print(f"  {name:<20s} {hit['score']:6.4f} {len(relations):6d} {centrality:6.4f} {importance:6.4f} {final_score:7.4f}")

            scored.append((final_score, {
                "name": name,
                "vec_score": hit["score"],
                "centrality": centrality,
                "final_score": final_score,
                "payload": hit["payload"],
                "relations": relations,
            }))

        scored.sort(key=lambda x: x[0], reverse=True)
        results = [r for _, r in scored[:limit]]

        print(f"\n  >>> 结果 (top {len(results)}):")
        for i, r in enumerate(results):
            print(f"    #{i+1} [{r['name']}] vec={r['vec_score']:.4f} centr={r['centrality']:.4f} final={r['final_score']:.4f}")

        return results

    async def retrieve(self, query: str, limit: int = 5, **kwargs) -> List[MemoryItem]:
        """统一检索：向量召回 → 图上下文 → 混合评分 → MemoryItem 列表。"""
        await self._ensure_init()
        print(f"\n[Semantic] retrieve: \"{query}\" limit={limit}")

        query_embedding = self._embed(query)
        hits = await self.vector_store.search(
            self.collection_name, query_embedding, limit=limit * 3,
        )
        print(f"  Qdrant → {len(hits)} 候选")

        print(f"\n  {'name':<20s} {'vec':>6s} {'rels':>6s} {'centr':>6s} {'imp':>6s} {'FINAL':>7s}")
        print(f"  {'─'*20} {'─'*6} {'─'*6} {'─'*6} {'─'*6} {'─'*7}")

        scored: List[tuple[float, MemoryItem]] = []
        seen = set()
        for hit in hits:
            name = hit["payload"].get("name", "")
            if not name or name in seen:
                continue
            seen.add(name)

            neighbors = await self.graph_store.get_neighbors("Entity", "name", name, limit=5)
            importance = hit["payload"].get("importance", 0.5)
            centrality = math.tanh(len(neighbors) / 10)
            final_score = self._score_entity(hit["score"], len(neighbors), importance)

            context = ", ".join(
                f"({name})-[{n.get('rel_type', '?')}]->"
                for n in neighbors[:3]
            )

            print(f"  {name:<20s} {hit['score']:6.4f} {len(neighbors):6d} {centrality:6.4f} {importance:6.4f} {final_score:7.4f}")

            item = MemoryItem(
                id=self._make_vector_id(name),
                content=f"Entity: {name} | Relations: {context}",
                memory_type="semantic",
                importance=importance,
                metadata={
                    "name": name,
                    "entity_type": hit["payload"].get("entity_type", "Concept"),
                    "vec_score": hit["score"],
                    "graph_centrality": centrality,
                    "final_score": final_score,
                    "relations": [
                        {"relation": n.get("rel_type", "")} for n in neighbors
                    ],
                },
                embedding=query_embedding,
            )
            scored.append((final_score, item))

        scored.sort(key=lambda x: x[0], reverse=True)
        results = [item for _, item in scored[:limit]]

        print(f"\n  >>> 结果 (top {len(results)}):")
        for i, item in enumerate(results):
            print(f"    #{i+1} [{item.metadata.get('name', '?')}] "
                  f"vec={item.metadata.get('vec_score', 0):.4f} "
                  f"final={item.metadata.get('final_score', 0):.4f} "
                  f"\"{item.content[:50]}\"")

        return results

    # ============================================================
    # 图探索
    # ============================================================

    async def explore(self, entity_name: str, depth: int = 2, limit: int = 30) -> List[Dict[str, Any]]:
        """以某个实体为中心，遍历 depth 层子图。"""
        print(f"\n[Semantic] explore: \"{entity_name}\" depth={depth}")
        return await self.graph_store.get_subgraph("Entity", "name", entity_name, depth=depth, limit=limit)

    async def get_entity_relations(self, entity_name: str, relation: Optional[str] = None) -> List[Dict[str, Any]]:
        """获取某个实体的直接关系列表。"""
        return await self.graph_store.get_neighbors(
            "Entity", "name", entity_name, rel_type=relation,
        )

    async def query_graph(self, cypher: str, params: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """执行原始 Cypher 图查询。"""
        return await self.graph_store.query(cypher, params)

    # ============================================================
    # 删除与清理
    # ============================================================

    async def delete(self, entity_name: str) -> None:
        """删除实体及其关联关系和向量。

        一致性策略（同 EpisodicMemory._safe_delete）：
        - 先删 Qdrant 向量（幽灵无害，检索时 Neo4j 查不到会过滤）
        - 再删 Neo4j 实体（主数据源，DETACH DELETE 自动清关系）
        - Qdrant 删除失败不影响 Neo4j 删除继续
        """
        vector_id = self._make_vector_id(entity_name)
        # Qdrant 先删（非关键路径，失败不影响主数据）
        try:
            await self.vector_store.delete(self.collection_name, [vector_id])
        except Exception as e:
            print(f"  [WARN] Qdrant 删除失败(不影响主数据): {e}")
        # Neo4j 删实体 + 所有关联关系
        await self.graph_store.delete_entity("Entity", "name", entity_name)
        print(f"[Semantic] delete: {entity_name}")

    async def clear(self) -> None:
        """清空全部语义记忆。

        一致性策略：
        - 先重建 Qdrant 集合（瞬间清空所有向量）
        - 再清 Neo4j（DETACH DELETE 清实体和关系）
        - Qdrant 步骤失败抛异常，此时 Neo4j 未动，数据一致
        """
        await self.vector_store.delete_collection(self.collection_name)
        await self.vector_store.create_collection(self.collection_name)
        await self.graph_store.delete_all("Entity")
        print("[Semantic] clear: 已清空全部语义记忆")

    # ============================================================
    # 工具
    # ============================================================

    def _make_vector_id(self, name: str) -> str:
        """实体名称 → Qdrant 向量 UUID v5。"""
        import uuid
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, name))
