from typing import List, Optional

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from memory.models.episodic_model import Base, EpisodicRecord


class MySQLStore:
    """MySQL 异步文档存储 — SQLAlchemy AsyncEngine + aiomysql。

    用法:
        store = MySQLStore("mysql+aiomysql://root:pass@localhost:3306/hello_agents")
        await store.add(record)
        records = await store.query(session_id="meeting_001", limit=10)
    """

    def __init__(self, url: str, echo: bool = False) -> None:
        # echo=True 打印每条 SQL，调试用；pool_pre_ping 检查连接是否存活
        self.engine = create_async_engine(url, echo=echo, pool_pre_ping=True)
        # expire_on_commit=False：commit 后不刷新对象，避免异步上下文中二次加载
        self._sessionmaker = async_sessionmaker(bind=self.engine, expire_on_commit=False)
        print(f"[MySQLStore] 异步连接: {url.split('@')[-1] if '@' in url else url}")

    async def init_db(self) -> None:
        """首次启动时建表，已存在的表跳过。需要异步上下文调用。"""
        print("[MySQLStore] 初始化数据库表...")
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        print("[MySQLStore] 建表完成")

    # ============================================================
    # 增删
    # ============================================================

    async def add(self, record: EpisodicRecord) -> str:
        """插入或更新一条记录。merge = 已存在则更新，不存在则插入。"""
        async with self._sessionmaker() as s:
            await s.merge(record)       # merge 自动检测 id 是否存在
            await s.commit()             # 提交事务
        print(f"  [MySQL] INSERT/UPDATE: id={record.id[:8]}... session={record.session_id}")
        return record.id

    async def delete(self, item_id: str) -> None:
        """按 id 删除一条记录。"""
        print(f"  [MySQL] DELETE: id={item_id[:8]}...")
        async with self._sessionmaker() as s:
            # select + delete：先查后删，避免直接 delete() 需要 merge 的问题
            stmt = select(EpisodicRecord).where(EpisodicRecord.id == item_id)
            result = await s.execute(stmt)
            record = result.scalar_one_or_none()
            if record is None:
                print(f"  [MySQL] DELETE: id={item_id[:8]}... 不存在，跳过")
                return
            await s.delete(record)       # 删除 ORM 对象（触发级联等生命周期）
            await s.commit()
        print(f"  [MySQL] DELETE: id={item_id[:8]}... 已删除")

    # ============================================================
    # 查询
    # ============================================================

    async def get_by_id(self, item_id: str) -> Optional[EpisodicRecord]:
        """按主键查单条，最快。"""
        async with self._sessionmaker() as s:
            record = await s.get(EpisodicRecord, item_id)
        if record is None:
            print(f"  [MySQL] GET: id={item_id[:8]}... 未找到")
        return record

    async def query(
        self,
        session_id: Optional[str] = None,
        min_importance: Optional[float] = None,
        after_ts: Optional[float] = None,
        before_ts: Optional[float] = None,
        order_by: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[EpisodicRecord]:
        """条件查询，所有参数可选，组合 AND 条件。

        Args:
            session_id:     按会话过滤
            min_importance: 最低重要性阈值
            after_ts:       起始时间戳
            before_ts:      截止时间戳
            order_by:       排序字段，默认升序；加 "-" 前缀降序，如 "-timestamp"
            limit:          返回条数上限
        """
        async with self._sessionmaker() as s:
            stmt = select(EpisodicRecord)

            # 逐个拼接 WHERE 条件
            if session_id:
                stmt = stmt.where(EpisodicRecord.session_id == session_id)
            if min_importance is not None:
                stmt = stmt.where(EpisodicRecord.importance >= min_importance)
            if after_ts is not None:
                stmt = stmt.where(EpisodicRecord.timestamp >= after_ts)
            if before_ts is not None:
                stmt = stmt.where(EpisodicRecord.timestamp <= before_ts)

            # 排序：lstrip("-") 去掉负号拿到字段名，判断是否降序
            if order_by:
                col = getattr(EpisodicRecord, order_by.lstrip("-"))
                stmt = stmt.order_by(col.desc() if order_by.startswith("-") else col.asc())

            if limit:
                stmt = stmt.limit(limit)

            result = await s.execute(stmt)
            rows = list(result.scalars().all())

        filters_used = {k: v for k, v in {
            "session_id": session_id, "min_importance": min_importance,
            "after_ts": after_ts, "before_ts": before_ts,
            "order_by": order_by, "limit": limit,
        }.items() if v is not None}
        print(f"  [MySQL] QUERY: {filters_used} → {len(rows)} 条")
        return rows

    async def count(self, session_id: Optional[str] = None) -> int:
        """统计记录数，可按 session 过滤。"""
        async with self._sessionmaker() as s:
            stmt = select(func.count(EpisodicRecord.id))  # COUNT(*) 聚合
            if session_id:
                stmt = stmt.where(EpisodicRecord.session_id == session_id)
            result = await s.execute(stmt)
            total = result.scalar() or 0
        print(f"  [MySQL] COUNT: session={session_id or 'ALL'} → {total} 条")
        return total

    async def get_lowest_priority_id(self) -> Optional[str]:
        """返回 importance 最低、timestamp 最旧的记录 id（容量淘汰用）。"""
        async with self._sessionmaker() as s:
            stmt = (
                select(EpisodicRecord.id)
                .order_by(
                    EpisodicRecord.importance.asc(),  # 重要性升序 → 最低排前面
                    EpisodicRecord.timestamp.asc(),   # 时间升序 → 最旧排前面
                )
                .limit(1)
            )
            result = await s.execute(stmt)
            row = result.scalar_one_or_none()           # 最多一行，没有则 None
        if row:
            print(f"  [MySQL] LOWEST: id={row[:8]}...")
        return row

    async def delete_all(self) -> None:
        """清空表所有记录。"""
        async with self._sessionmaker() as s:
            stmt = select(EpisodicRecord)
            result = await s.execute(stmt)
            count = 0
            for record in result.scalars():
                await s.delete(record)
                count += 1
            await s.commit()
        print(f"  [MySQL] DELETE ALL: {count} 条已清空")

    async def close(self) -> None:
        """释放连接池。"""
        await self.engine.dispose()
        print("[MySQLStore] 连接池已释放")
