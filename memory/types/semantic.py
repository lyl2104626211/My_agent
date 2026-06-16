from config.memory_config import MemoryConfig
from memory.base import BaseMemory


class SemanticMemory(BaseMemory):
    """语义记忆 — 知识图谱，Qdrant + Neo4j 持久化。"""

    def __init__(self, config: MemoryConfig) -> None:
        super().__init__(config)
