from config.memory_config import MemoryConfig
from memory.base import BaseMemory


class PerceptualMemory(BaseMemory):
    """感知记忆 — 多模态，SQLite + Qdrant 持久化。"""

    def __init__(self, config: MemoryConfig) -> None:
        super().__init__(config)
