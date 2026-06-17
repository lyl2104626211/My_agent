import inspect
from typing import List, Optional

from config.memory_config import MemoryConfig
from memory.base import BaseMemory, MemoryItem


class MemoryManager:
    """记忆管理器 — 统一协调调度四种记忆类型。"""

    def __init__(
        self,
        config: MemoryConfig,
        user_id: str = "default_user",
        enable_working: bool = True,
        enable_episodic: bool = True,
        enable_semantic: bool = True,
        enable_perceptual: bool = False,
    ) -> None:
        self.config = config
        self.user_id = user_id

        self._working: Optional[BaseMemory] = None
        self._episodic: Optional[BaseMemory] = None
        self._semantic: Optional[BaseMemory] = None
        self._perceptual: Optional[BaseMemory] = None

        if enable_working:
            self._working = self._init_working()
        if enable_episodic:
            self._episodic = self._init_episodic()
        if enable_semantic:
            self._semantic = self._init_semantic()
        if enable_perceptual:
            self._perceptual = self._init_perceptual()

    # ---- 初始化 ----

    def _init_working(self) -> BaseMemory:
        from memory.types.working import WorkingMemory
        return WorkingMemory(self.config)

    def _init_episodic(self) -> BaseMemory:
        from memory.types.episodic import EpisodicMemory
        return EpisodicMemory(self.config)

    def _init_semantic(self) -> BaseMemory:
        from memory.types.semantic import SemanticMemory
        return SemanticMemory(self.config)

    def _init_perceptual(self) -> BaseMemory:
        from memory.types.perceptual import PerceptualMemory
        return PerceptualMemory(self.config)

    def _get_store(self, memory_type: str) -> BaseMemory:
        store = getattr(self, f"_{memory_type}", None)
        if store is None:
            raise ValueError(f"记忆类型 '{memory_type}' 未启用或不存在。")
        return store

    # ---- 同步接口 ----

    def add(self, content: str, memory_type: str = "working", **kwargs) -> str:
        store = self._get_store(memory_type)
        item = MemoryItem(content=content, memory_type=memory_type, metadata=kwargs)
        return store.add(item)

    def retrieve(self, query: str, memory_type: str = "semantic", top_k: int = 5, **kwargs) -> List[MemoryItem]:
        store = self._get_store(memory_type)
        return store.retrieve(query, top_k=top_k, **kwargs)

    async def async_add(self, content: str, memory_type: str = "working", **kwargs) -> str:
        store = self._get_store(memory_type)
        item = MemoryItem(content=content, memory_type=memory_type, metadata=kwargs)
        return await store.async_add(item)

    async def async_retrieve(self, query: str, memory_type: str = "semantic", top_k: int = 5, **kwargs) -> List[MemoryItem]:
        store = self._get_store(memory_type)
        return await store.async_retrieve(query, top_k=top_k, **kwargs)

    # ---- 数据库初始化 ----

    async def init_async_stores(self) -> None:
        """初始化所有异步存储（如 MySQL 建表）。"""
        for attr in ("_episodic", "_semantic", "_perceptual"):
            store = getattr(self, attr, None)
            if store is not None and hasattr(store, "_ensure_init"):
                await store._ensure_init()
