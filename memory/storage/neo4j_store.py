"""
Neo4j 图存储 — 知识图谱管理，语义记忆的底层存储。

依赖: pip install neo4j
"""
from typing import Any, Dict, List, Optional

from neo4j import AsyncGraphDatabase
from neo4j.graph import Node, Relationship

from config.memory_config import MemoryConfig


class Neo4jStore:
    """Neo4j 异步图存储客户端。

    用于存储实体、关系和知识三元组，支持 Cypher 查询。

    用法:
        store = Neo4jStore(config)
        await store.create_entity("Person", {"name": "Alice", "role": "engineer"})
        await store.create_relation("Alice", "KNOWS", "Bob")
        nodes = await store.query("MATCH (n) RETURN n LIMIT 10")
    """

    def __init__(self, config: MemoryConfig) -> None:
        self.config = config
        self.database = config.neo4j_database or "neo4j"
        self._driver = AsyncGraphDatabase.driver(
            config.neo4j_uri,
            auth=(config.neo4j_username, config.neo4j_password),
        )
        print(f"[Neo4jStore] 异步连接: {config.neo4j_uri} | database={self.database}")

    async def verify_connectivity(self) -> bool:
        """测试连接是否正常。"""
        try:
            await self._driver.verify_connectivity()
            print(f"  [Neo4j] 连接验证成功")
            return True
        except Exception as e:
            print(f"  [Neo4j] 连接失败: {e}")
            return False

    # ============================================================
    # 实体操作
    # ============================================================

    async def create_entity(self, label: str, properties: Dict[str, Any]) -> str:
        """创建一个实体节点，返回节点 id。

        Args:
            label: 实体标签，如 "Person", "Concept", "Topic"
            properties: 属性字典，如 {"name": "Python", "description": "编程语言"}

        示例:
            await store.create_entity("Concept", {"name": "FastAPI", "category": "framework"})
        """
        async with self._driver.session(database=self.database) as session:
            result = await session.run(
                f"CREATE (n:{label} $props) RETURN n, elementId(n) as id",
                props=properties,
            )
            record = await result.single()
            node_id = record["id"] if record else ""
            print(f"  [Neo4j] CREATE (:{label} { {k: str(v)[:20] for k, v in properties.items()} }) → id={node_id[:12]}...")
            return node_id

    async def merge_entity(self, label: str, match_key: str, match_value: Any,
                           properties: Dict[str, Any]) -> str:
        """合并实体：按 match_key 查找，存在则更新属性，不存在则创建。

        适合幂等写入场景，不会产生重复节点。

        Args:
            label: 实体标签
            match_key: 用于匹配的属性名，如 "name"
            match_value: 匹配值
            properties: 要设置的属性
        """
        async with self._driver.session(database=self.database) as session:
            result = await session.run(
                f"MERGE (n:{label} {{{match_key}: $match_value}}) "
                f"SET n += $props RETURN n, elementId(n) as id",
                match_value=match_value, props=properties,
            )
            record = await result.single()
            node_id = record["id"] if record else ""
            print(f"  [Neo4j] MERGE (:{label} {{{match_key}: {match_value}}}) → id={node_id[:12]}...")
            return node_id

    async def delete_entity(self, label: str, match_key: str, match_value: Any) -> int:
        """删除匹配的实体节点（需先断开所有关系）。"""
        async with self._driver.session(database=self.database) as session:
            result = await session.run(
                f"MATCH (n:{label} {{{match_key}: $value}}) "
                f"DETACH DELETE n RETURN count(n) as deleted",
                value=match_value,
            )
            record = await result.single()
            count = record["deleted"] if record else 0
            print(f"  [Neo4j] DELETE (:{label} {{{match_key}: {match_value}}}) → {count} 条")
            return count

    # ============================================================
    # 关系操作
    # ============================================================

    async def create_relation(
        self,
        from_label: str, from_key: str, from_value: Any,
        rel_type: str,
        to_label: str, to_key: str, to_value: Any,
        rel_properties: Optional[Dict[str, Any]] = None,
    ) -> None:
        """在两个节点之间创建关系，节点不存在则自动创建。

        Args:
            from_label / from_key / from_value: 起始节点匹配条件
            rel_type: 关系类型，如 "KNOWS", "BELONGS_TO", "HAS_TOPIC"
            to_label / to_key / to_value: 目标节点匹配条件
            rel_properties: 关系属性，如 {"weight": 0.8, "source": "extraction"}

        示例:
            await store.create_relation(
                "Person", "name", "Alice", "KNOWS",
                "Person", "name", "Bob",
                rel_properties={"since": "2024"}
            )
        """
        async with self._driver.session(database=self.database) as session:
            props = rel_properties or {}
            await session.run(
                f"MERGE (a:{from_label} {{{from_key}: $from_val}}) "
                f"MERGE (b:{to_label} {{{to_key}: $to_val}}) "
                f"MERGE (a)-[r:{rel_type}]->(b) "
                f"SET r += $props",
                from_val=from_value, to_val=to_value, props=props,
            )
            print(f"  [Neo4j] CREATE (:{from_label} {{{from_key}: {from_value}}})-[:{rel_type}]->"
                  f"( :{to_label} {{{to_key}: {to_value}}})")

    async def delete_relation(
        self,
        from_label: str, from_key: str, from_value: Any,
        rel_type: str,
        to_label: str, to_key: str, to_value: Any,
    ) -> int:
        """删除匹配的关系。"""
        async with self._driver.session(database=self.database) as session:
            result = await session.run(
                f"MATCH (a:{from_label} {{{from_key}: $from_val}})"
                f"-[r:{rel_type}]->"
                f"(b:{to_label} {{{to_key}: $to_val}}) "
                f"DELETE r RETURN count(r) as deleted",
                from_val=from_value, to_val=to_value,
            )
            record = await result.single()
            count = record["deleted"] if record else 0
            print(f"  [Neo4j] DELETE relation [:{rel_type}] → {count} 条")
            return count

    # ============================================================
    # 查询
    # ============================================================

    async def query(self, cypher: str, params: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """执行原始 Cypher 查询，返回字典列表。

        Args:
            cypher: Cypher 查询语句
            params: 查询参数，使用 $param 占位符防注入

        示例:
            await store.query("MATCH (n:Concept {category: $cat}) RETURN n.name", {"cat": "framework"})
        """
        async with self._driver.session(database=self.database) as session:
            result = await session.run(cypher, params or {})
            records = await result.data()
            print(f"  [Neo4j] QUERY: {cypher[:60]}... → {len(records)} 条")
            return records

    async def get_neighbors(
        self, label: str, match_key: str, match_value: Any,
        rel_type: Optional[str] = None, direction: str = "both", limit: int = 50,
    ) -> List[Dict[str, Any]]:
        """查询一个节点的邻居（关系 + 目标节点）。

        Args:
            label / match_key / match_value: 起始节点
            rel_type: 关系类型过滤，None 表示所有类型
            direction: "out" | "in" | "both"
            limit: 数量上限
        """
        dir_pattern = {
            "out": "-[r]->",
            "in": "<-[r]-",
            "both": "-[r]-",
        }[direction]

        rel_filter = f":{rel_type}" if rel_type else ""

        async with self._driver.session(database=self.database) as session:
            result = await session.run(
                f"MATCH (n:{label} {{{match_key}: $value}}){dir_pattern}{rel_filter}(m) "
                f"RETURN n, type(r) as rel_type, r, m, labels(m) as labels "
                f"LIMIT $limit",
                value=match_value, limit=limit,
            )
            records = await result.data()
            print(f"  [Neo4j] NEIGHBORS: (:{label} {{{match_key}: {match_value}}}) → {len(records)} 条")
            return records

    async def get_subgraph(
        self, label: str, match_key: str, match_value: Any, depth: int = 2, limit: int = 50,
    ) -> List[Dict[str, Any]]:
        """获取以某个节点为中心的子图，depth 层深。

        用于了解一个概念关联的所有实体和关系。
        """
        async with self._driver.session(database=self.database) as session:
            result = await session.run(
                f"MATCH path = (n:{label} {{{match_key}: $value}})-[*1..{depth}]-(m) "
                f"RETURN path LIMIT $limit",
                value=match_value, limit=limit,
            )
            records = await result.data()
            print(f"  [Neo4j] SUBGRAPH: (:{label} {{{match_key}: {match_value}}}) depth={depth} → {len(records)} 条")
            return records

    # ============================================================
    # 生命周期
    # ============================================================

    async def delete_all(self, label: Optional[str] = None) -> int:
        """删除所有节点和关系（危险操作）。指定 label 则只删该类型。"""
        if label:
            cypher = f"MATCH (n:{label}) DETACH DELETE n RETURN count(n) as deleted"
        else:
            cypher = "MATCH (n) DETACH DELETE n RETURN count(n) as deleted"

        async with self._driver.session(database=self.database) as session:
            result = await session.run(cypher)
            record = await result.single()
            count = record["deleted"] if record else 0
            print(f"  [Neo4j] DELETE ALL{' :' + label if label else ''} → {count} 条")
            return count

    async def close(self) -> None:
        await self._driver.close()
        print("[Neo4jStore] 连接已关闭")
