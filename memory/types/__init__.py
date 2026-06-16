from memory.base import BaseMemory, MemoryConfig


class WorkingMemory(BaseMemory):
    """工作记忆 — TTL 管理，纯内存存储，适用于当前会话上下文。"""

    def __init__(self, config: MemoryConfig) -> None:
        super().__init__(config)
