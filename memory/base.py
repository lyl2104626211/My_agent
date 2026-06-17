import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from config.memory_config import MemoryConfig  # noqa: F401  # 被 BaseMemory 子类使用


# ============================================================
# 1. MemoryItem — 记忆单元
# ============================================================

@dataclass
class MemoryItem:
    """一条记忆的通用数据结构，所有记忆类型共用。"""

    content: str
    memory_type: str  # working / episodic / semantic / perceptual
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    importance: float = 0.5  # 重要性 0~1，默认中等
    metadata: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[list[float]] = None
    timestamp: float = field(default_factory=time.time)
    ttl: Optional[int] = None  # 过期时间(秒)，None 表示永不过期


# ============================================================
# 2. BaseMemory — 记忆类型基类
# ============================================================

class BaseMemory:
    """所有记忆类型的抽象基类。

    子类可选择实现同步版或异步版：
    - 纯内存实现（如 WorkingMemory）覆盖同步方法
    - 远程/IO 密集型实现（如 EpisodicMemory）覆盖异步方法
    """

    def __init__(self, config: MemoryConfig) -> None:
        self.config = config

    def add(self, item: MemoryItem) -> str:
        raise NotImplementedError

    async def async_add(self, item: MemoryItem) -> str:
        """异步添加（默认走同步版本，IO 密集子类应覆盖此方法）。"""
        return self.add(item)

    def retrieve(self, query: str, top_k: int = 5, **kwargs) -> list[MemoryItem]:
        raise NotImplementedError

    async def async_retrieve(self, query: str, top_k: int = 5, **kwargs) -> list[MemoryItem]:
        """异步检索（默认走同步版本）。"""
        return self.retrieve(query, top_k=top_k, **kwargs)

    def delete(self, item_id: str) -> None:
        raise NotImplementedError

    async def async_delete(self, item_id: str) -> None:
        return self.delete(item_id)

    def clear(self) -> None:
        raise NotImplementedError

    async def async_clear(self) -> None:
        return self.clear()
