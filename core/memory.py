from typing import Any, Dict, List, Optional


class Memory:
    """简单的短期记忆模块，用于存储执行和反思记录。"""

    def __init__(self):
        self.records: List[Dict[str, Any]] = []

    def add_record(self, record_type: str, content: str):
        record = {"type": record_type, "content": content}
        self.records.append(record)
        print(f"记忆已更新，新增一条 '{record_type}' 记录。")

    def get_trajectory(self) -> str:
        trajectory_parts = []
        for record in self.records:
            if record["type"] == "execution":
                trajectory_parts.append(
                    f"--- 上一轮尝试（代码） ---\n{record['content']}"
                )
            elif record["type"] == "reflection":
                trajectory_parts.append(f"--- 评审反馈 ---\n{record['content']}")

        return "\n\n".join(trajectory_parts)

    def get_last_execution(self) -> Optional[str]:
        for record in reversed(self.records):
            if record["type"] == "execution":
                return record["content"]
        return None

    def clear(self):
        self.records.clear()
        print("记忆已清空。")
