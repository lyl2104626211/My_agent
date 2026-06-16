from typing import Optional

from sqlalchemy import Float, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class EpisodicRecord(Base):
    """情景记忆 ORM 模型"""

    __tablename__ = "episodic_memory"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    session_id: Mapped[str] = mapped_column(
        String(128), default="default", index=True,
    )
    content: Mapped[str] = mapped_column(Text)
    importance: Mapped[float] = mapped_column(Float, default=0.5)
    timestamp: Mapped[float] = mapped_column(Float)
    ttl: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    metadata_json: Mapped[str] = mapped_column(Text, default="{}")

    def __repr__(self) -> str:
        return f"<EpisodicRecord(id={self.id[:8]}..., session={self.session_id})>"
