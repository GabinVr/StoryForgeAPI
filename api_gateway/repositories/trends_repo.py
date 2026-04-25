from __future__ import annotations

import datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from api_gateway.db import Trend


def _current_week_monday() -> datetime.date:
    today = datetime.date.today()
    return today - datetime.timedelta(days=today.weekday())


async def upsert_trend(
    db: AsyncSession,
    *,
    track_key: str,
    week_of: datetime.date,
    source: str,
    rank: int,
) -> None:
    from sqlalchemy.dialects.sqlite import insert as sqlite_insert

    existing = await db.scalar(
        select(Trend).where(
            Trend.track_key == track_key,
            Trend.week_of == week_of,
            Trend.source == source,
        )
    )
    if existing is None:
        db.add(Trend(track_key=track_key, week_of=week_of, source=source, rank=rank))
    else:
        existing.rank = rank
    await db.commit()


async def get_current_week_keys(db: AsyncSession) -> set[str]:
    week = _current_week_monday()
    result = await db.execute(select(Trend.track_key).where(Trend.week_of == week))
    return {row for row in result.scalars().all()}
