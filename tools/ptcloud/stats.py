"""Workspace spend by Modal user email across ptcloud build, run, test, and other apps."""

import asyncio
import sys
from collections import defaultdict
from collections.abc import Awaitable, Callable
from datetime import date, datetime, timedelta, UTC
from decimal import Decimal
from typing import Any, TypeVar

import modal

from tools.ptcloud import build, run, test
from tools.ptcloud.common import _modal_name, count
from tools.ptcloud.logger import log


BILLING_MAX_DAYS = 31  # Modal's limit for daily workspace billing reports
WINDOW_MAX_DAYS = 7  # Modal's limit for sandbox stats and audit log queries
DEPLOY_LOOKBACK_DAYS = 90  # how far before the window to look for older app deploys
AUDIT_CONCURRENCY = 4
AUDIT_BURST = 6  # Modal's AuditLogPlan limit is burst 10, 1/s sustained
AUDIT_INTERVAL = 1.1
RETRY_DELAYS = (1, 2, 4, 8, 16)
RECONCILE_TOLERANCE = Decimal("0.01")  # ignore sub-cent billing vs sandbox stats drift
CATEGORIES = ("build", "run", "test", "other")
SANDBOX_APPS = {build.APP: "build", run.APP: "run"}

T = TypeVar("T")


def _chunks(
    start: datetime, end: datetime, days: int
) -> list[tuple[datetime, datetime]]:
    step = timedelta(days=days)
    out: list[tuple[datetime, datetime]] = []
    cur = start
    while cur < end:
        nxt = min(cur + step, end)
        out.append((cur, nxt))
        cur = nxt
    return out


async def _retry(call: Callable[[], Awaitable[T]]) -> T:
    for delay in RETRY_DELAYS:
        try:
            return await call()
        except modal.exception.ResourceExhaustedError:
            log.debug("Modal rate-limited stats query; retrying in %ds", delay)
            await asyncio.sleep(delay)
    return await call()


async def _billing_rows(ws: Any, start: datetime, end: datetime) -> list[Any]:
    rows: list[Any] = []
    chunks = _chunks(start, end, BILLING_MAX_DAYS)
    span = start.date(), (end - timedelta(days=1)).date()
    log.info(
        "fetching billing report for %s to %s (%s)",
        span[0],
        span[1],
        count(len(chunks), "window"),
    )
    # Sequential: concurrent workspace billing report RPCs trip Modal's rate limit
    n = len(chunks)
    for i, (a, b) in enumerate(chunks, 1):
        log.debug("billing window %d/%d: %s..%s", i, n, a.date(), b.date())
        part = await _retry(
            lambda a=a, b=b: ws.billing.report.aio(
                start=a, end=b, resolution="d", tag_names=["user"]
            )
        )
        rows.extend(part)
    apps = len({r.object_id for r in rows})
    log.info("found %s across %s", count(len(rows), "billing row"), count(apps, "app"))
    return rows


async def _sandbox_costs(
    app_id: str, start: datetime, end: datetime, now: datetime
) -> dict[str, Decimal]:
    app = await modal.App.lookup.aio(app_id)
    costs: dict[str, Decimal] = defaultdict(Decimal)
    for a, b in _chunks(start, end, WINDOW_MAX_DAYS):
        if a >= now:
            break
        until = None if b > now else b

        async def fetch(
            since: datetime = a, end_at: datetime | None = until
        ) -> list[Any]:
            return [
                g
                async for g in app.sandboxes.stats.aio(
                    since=since, until=end_at, group_by_tags=["user"]
                )
            ]

        for group in await _retry(fetch):
            user = group.tags.get("user") or ""
            costs[user] += group.cost
    return costs


def _record_email(mapping: dict[str, str | None], name: str, email: str) -> None:
    """Map raw and sanitized usernames to email, marking duplicate names ambiguous."""
    if not name or not email:
        return
    keys = {name}
    if safe := _modal_name(name):
        keys.add(safe)
    for key in keys:
        if key not in mapping:
            mapping[key] = email
        elif mapping[key] != email:
            mapping[key] = None


def _resolve_tag(tag_user: str, name_to_email: dict[str, str | None]) -> str:
    if not tag_user:
        return "unknown"
    safe = _modal_name(tag_user)
    if tag_user in name_to_email:
        return name_to_email[tag_user] or safe or tag_user
    if safe and safe in name_to_email:
        return name_to_email[safe] or safe
    return safe or tag_user


def _actor_key(actor: Any) -> str:
    if email := getattr(actor, "email", ""):
        return email
    name = _modal_name(actor.name) if getattr(actor, "name", "") else ""
    return name or getattr(actor, "id", "") or "unknown"


async def _member_emails(ws: Any) -> dict[str, str | None]:
    mapping: dict[str, str | None] = {}
    try:
        for member in await ws.members.list.aio():
            _record_email(mapping, member.name, member.email)
    except Exception as error:
        log.debug("could not list workspace members for email lookup: %r", error)
    return mapping


async def _app_owners(
    ws: Any,
    unmatched: set[str],
    deployable: set[str],
    name_to_email: dict[str, str | None],
    lo: datetime,
    hi: datetime,
    now: datetime,
) -> dict[str, str]:
    """Resolve app_id -> Modal user email via audit logs, deterministic by timestamp."""
    if not unmatched:
        return {}
    seen: dict[str, tuple[datetime, str]] = {}
    sem = asyncio.Semaphore(AUDIT_CONCURRENCY)
    pace_lock = asyncio.Lock()
    sent, next_at = 0, 0.0

    async def pace() -> None:
        nonlocal sent, next_at
        async with pace_lock:
            loop = asyncio.get_running_loop()
            now_t = loop.time()
            sent += 1
            if sent <= AUDIT_BURST:
                next_at = max(next_at, now_t)
                return
            wait = next_at + AUDIT_INTERVAL - now_t
            if wait > 0:
                await asyncio.sleep(wait)
            next_at = loop.time()

    async def one(query: str, a: datetime, b: datetime) -> None:
        async with sem:
            await pace()

            async def fetch() -> list[Any]:
                return [
                    ev async for ev in ws.audit_logs.fetch.aio(query, since=a, until=b)
                ]

            for ev in await _retry(fetch):
                if ev.status != "success":
                    continue
                _record_email(
                    name_to_email,
                    getattr(ev.actor, "name", ""),
                    getattr(ev.actor, "email", ""),
                )
                actor = _actor_key(ev.actor)
                for target in ev.targets:
                    if target.type != "app":
                        continue
                    prev = seen.get(target.id)
                    if prev is None or ev.timestamp > prev[0]:
                        seen[target.id] = (ev.timestamp, actor)

    try:
        upper = min(hi, now)
        if lo < upper:
            chunks = _chunks(lo, upper, WINDOW_MAX_DAYS)
            log.info(
                "resolving %s via audit logs (%s to %s, %s)",
                count(len(unmatched), "untagged app"),
                lo.date(),
                upper.date(),
                count(len(chunks), "window"),
            )
            await asyncio.gather(
                *(one("action:(app.run OR app.deploy)", a, b) for a, b in chunks)
            )
        # Deployed apps may have been deployed well before the requested date range
        still = deployable - seen.keys()
        if still:
            back = lo - timedelta(days=DEPLOY_LOOKBACK_DAYS)
            log.info(
                "looking back %d days of app deploys for %s",
                DEPLOY_LOOKBACK_DAYS,
                count(len(still), "remaining app"),
            )
            for a, b in reversed(_chunks(back, lo, WINDOW_MAX_DAYS)):
                if not (still - seen.keys()):
                    break
                await one("action:app.deploy", a, b)
        matched = len(unmatched & seen.keys())
        log.info(
            "matched %d of %s via audit logs",
            matched,
            count(len(unmatched), "untagged app"),
        )
    except Exception as error:
        log.warning(
            "could not read Modal audit logs (%s); untagged apps will appear under 'unknown'",
            error,
        )
    return {app_id: actor for app_id, (_, actor) in seen.items()}


async def _collect(start_date: date, end_date: date, now: datetime) -> dict[str, Any]:
    start_dt = datetime(start_date.year, start_date.month, start_date.day, tzinfo=UTC)
    end_excl = datetime(
        end_date.year, end_date.month, end_date.day, tzinfo=UTC
    ) + timedelta(days=1)
    by_user: dict[str, dict[str, Decimal]] = defaultdict(
        lambda: dict.fromkeys(CATEGORIES, Decimal(0))
    )
    if start_dt < now:
        ws = modal.Workspace.from_context()
        name_to_email = await _member_emails(ws)
        rows = await _billing_rows(ws, start_dt, end_excl)
        sandbox_apps: dict[tuple[str, str], list[Any]] = {}
        other_rows: list[Any] = []
        for row in rows:
            if kind := SANDBOX_APPS.get(row.description):
                entry = sandbox_apps.setdefault(
                    (kind, row.object_id),
                    [row.interval_start, row.interval_start, Decimal(0)],
                )
                entry[0] = min(entry[0], row.interval_start)
                entry[1] = max(entry[1], row.interval_start)
                entry[2] += row.cost
            else:
                other_rows.append(row)

        untagged = [r for r in other_rows if not r.tags.get("user")]
        owners: dict[str, str] = {}
        if untagged:
            lo = min(r.interval_start for r in untagged) - timedelta(
                days=WINDOW_MAX_DAYS
            )
            unmatched = {r.object_id for r in untagged}
            deployable = {r.object_id for r in untagged if r.description != test.APP}
            owners = await _app_owners(
                ws, unmatched, deployable, name_to_email, lo, end_excl, now
            )

        for row in other_rows:
            kind = "test" if row.description == test.APP else "other"
            tag_user = row.tags.get("user")
            if tag_user:
                user = _resolve_tag(tag_user, name_to_email)
            else:
                user = owners.get(row.object_id) or "unknown"
            by_user[user][kind] += row.cost

        for (kind, app_id), (first, last, billed) in sandbox_apps.items():
            sb_start = max(start_dt, first)
            sb_end = min(end_excl, last + timedelta(days=1))
            log.info(
                "fetching %s sandbox stats for %s (%s to %s)",
                kind,
                app_id,
                sb_start.date(),
                (sb_end - timedelta(days=1)).date(),
            )
            try:
                costs = await _sandbox_costs(app_id, sb_start, sb_end, now)
            except Exception as error:
                log.warning(
                    "could not read sandbox stats for %s (%s); attributing $%.2f to 'unknown'",
                    app_id,
                    error,
                    billed,
                )
                by_user["unknown"][kind] += billed
                continue
            stats_total = sum(costs.values(), Decimal(0))
            if not costs and billed > 0:
                log.warning(
                    "no sandbox stats for %s; attributing $%.2f to 'unknown'",
                    app_id,
                    billed,
                )
                by_user["unknown"][kind] += billed
                continue
            for tag_user, cost in costs.items():
                by_user[_resolve_tag(tag_user, name_to_email)][kind] += cost
            delta = billed - stats_total
            if delta >= RECONCILE_TOLERANCE:
                log.debug(
                    "unattributed %s spend on %s: billed $%.2f vs sandbox stats $%.2f",
                    kind,
                    app_id,
                    billed,
                    stats_total,
                )
                by_user["unknown"][kind] += delta
            elif delta <= -RECONCILE_TOLERANCE:
                log.warning(
                    "%s sandbox stats for %s ($%.2f) exceeded billed total ($%.2f)",
                    kind,
                    app_id,
                    stats_total,
                    billed,
                )

    ranked = sorted(
        by_user.items(),
        key=lambda item: (-sum(item[1].values()), item[0]),
    )
    users = {
        user: {
            "total_usd": float(round(sum(costs.values()), 2)),
            **{f"{cat}_usd": float(round(costs[cat], 2)) for cat in CATEGORIES},
        }
        for user, costs in ranked
    }
    total = sum((sum(costs.values()) for costs in by_user.values()), Decimal(0))
    return {
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "total_usd": float(round(total, 2)),
        "users": users,
    }


def report(
    start_date: date | None = None,
    end_date: date | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Return workspace spend by Modal user for [start_date, end_date] (UTC, inclusive)."""
    current = now or datetime.now(UTC)
    start = start_date or date(current.year, 1, 1)
    end = end_date or current.date()
    if start > end:
        log.error("--start-date (%s) must not be after --end-date (%s)", start, end)
        sys.exit(1)
    return asyncio.run(_collect(start, end, current))
