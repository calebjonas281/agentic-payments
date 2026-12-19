"""Async SQLite database layer for payment tracking."""

import asyncio

import aiosqlite

from backend.config import DATA_DIR, DB_PATH

_db: aiosqlite.Connection | None = None
_db_lock = asyncio.Lock()


async def get_db() -> aiosqlite.Connection:
    global _db
    if _db is not None:
        return _db
    async with _db_lock:
        # Double-check after acquiring the lock
        if _db is not None:
            return _db
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        conn = await aiosqlite.connect(DB_PATH)
        conn.row_factory = aiosqlite.Row
        await conn.execute("PRAGMA journal_mode=WAL")
        await _init_schema(conn)
        _db = conn
    return _db


async def close_db() -> None:
    global _db
    if _db is not None:
        await _db.close()
        _db = None


async def _init_schema(db: aiosqlite.Connection) -> None:
    await db.execute("""
        CREATE TABLE IF NOT EXISTS transactions (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at    TEXT    NOT NULL DEFAULT (datetime('now')),
            vendor        TEXT    NOT NULL,
            url           TEXT    NOT NULL,
            amount_sats   INTEGER NOT NULL,
            payment_hash  TEXT    NOT NULL UNIQUE,
            status        TEXT    NOT NULL DEFAULT 'pending'
                CHECK (status IN ('pending', 'completed', 'failed', 'reserved')),
            description   TEXT    NOT NULL DEFAULT ''
        )
    """)
    await db.execute("""
        CREATE TABLE IF NOT EXISTS settings (
            key   TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
    """)
    await db.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT    NOT NULL,
            role       TEXT    NOT NULL CHECK (role IN ('user', 'assistant')),
            content    TEXT    NOT NULL,
            created_at TEXT    NOT NULL DEFAULT (datetime('now'))
        )
    """)
    await db.execute("""
        CREATE INDEX IF NOT EXISTS idx_messages_session
        ON messages (session_id, id)
    """)
    await db.execute("""
        CREATE TABLE IF NOT EXISTS stripe_topups (
            id               INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at       TEXT    NOT NULL DEFAULT (datetime('now')),
            session_id       TEXT    NOT NULL UNIQUE,
            amount_usd_cents INTEGER NOT NULL,
            tax_usd_cents    INTEGER NOT NULL DEFAULT 0,
            sats_credited    INTEGER NOT NULL
        )
    """)
    await db.execute("""
        CREATE TABLE IF NOT EXISTS stripe_subscriptions (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at      TEXT    NOT NULL DEFAULT (datetime('now')),
            subscription_id TEXT    NOT NULL UNIQUE,
            customer_id     TEXT    NOT NULL,
            sats_per_cycle  INTEGER NOT NULL,
            interval        TEXT    NOT NULL,
            status          TEXT    NOT NULL DEFAULT 'active'
                CHECK (status IN ('active', 'canceled'))
        )
    """)
    await db.execute("""
        CREATE TABLE IF NOT EXISTS stripe_subscription_credits (
            id               INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at       TEXT    NOT NULL DEFAULT (datetime('now')),
            invoice_id       TEXT    NOT NULL UNIQUE,
            subscription_id  TEXT    NOT NULL,
            amount_usd_cents INTEGER NOT NULL,
            tax_usd_cents    INTEGER NOT NULL DEFAULT 0,
            sats_credited    INTEGER NOT NULL
        )
    """)
    await db.commit()


async def get_setting(key: str, default: str = "") -> str:
    db = await get_db()
    rows = await db.execute_fetchall(
        "SELECT value FROM settings WHERE key = ?", (key,)
    )
    return rows[0][0] if rows else default


async def set_setting(key: str, value: str) -> None:
    db = await get_db()
    await db.execute(
        "INSERT INTO settings (key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, value),
    )
    await db.commit()


async def record_transaction(
    *,
    vendor: str,
    url: str,
    amount_sats: int,
    payment_hash: str,
    status: str = "pending",
    description: str = "",
) -> int:
    db = await get_db()
    cursor = await db.execute(
        """
        INSERT INTO transactions (vendor, url, amount_sats, payment_hash, status, description)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (vendor, url, amount_sats, payment_hash, status, description),
    )
    await db.commit()
    return cursor.lastrowid  # type: ignore[return-value]


async def update_transaction_status(payment_hash: str, status: str) -> None:
    db = await get_db()
    await db.execute(
        "UPDATE transactions SET status = ? WHERE payment_hash = ?",
        (status, payment_hash),
    )
    await db.commit()


async def payment_hash_exists(payment_hash: str) -> bool:
    """Check if a payment hash has already been attempted (dedup guard)."""
    db = await get_db()
    row = await db.execute_fetchall(
        "SELECT 1 FROM transactions WHERE payment_hash = ?",
        (payment_hash,),
    )
    return len(row) > 0


async def sum_spending_today() -> int:
    """Sum sats spent today (pending + completed + reserved — not failed)."""
    db = await get_db()
    rows = await db.execute_fetchall(
        """
        SELECT COALESCE(SUM(amount_sats), 0) AS total
        FROM transactions
        WHERE date(created_at) = date('now')
          AND status IN ('pending', 'completed', 'reserved')
        """,
    )
    return rows[0][0]


async def check_budget_and_reserve(
    *,
    daily_limit: int,
    vendor: str,
    url: str,
    amount_sats: int,
    payment_hash: str,
    description: str = "",
) -> int:
    """Atomically check the daily budget and reserve the payment.

    Uses BEGIN IMMEDIATE to prevent concurrent requests from both passing
    the budget check in the gap between SELECT and INSERT (TOCTOU).

    Returns remaining budget after this reservation.
    Raises ValueError if the payment would exceed the daily limit.
    Raises aiosqlite.IntegrityError if payment_hash already exists (dedup).
    """
    db = await get_db()
    # BEGIN IMMEDIATE acquires a write lock before executing, preventing
    # another connection from interleaving a write between our SELECT and INSERT.
    await db.execute("BEGIN IMMEDIATE")
    try:
        rows = await db.execute_fetchall(
            """
            SELECT COALESCE(SUM(amount_sats), 0) AS total
            FROM transactions
            WHERE date(created_at) = date('now')
              AND status IN ('pending', 'completed', 'reserved')
            """,
        )
        spent = rows[0][0]

        if spent + amount_sats > daily_limit:
            await db.execute("ROLLBACK")
            remaining = max(0, daily_limit - spent)
            raise ValueError(
                f"Budget exceeded: requested {amount_sats} sats, "
                f"already spent {spent}/{daily_limit} sats today "
                f"({remaining} sats remaining)"
            )

        await db.execute(
            """
            INSERT INTO transactions (vendor, url, amount_sats, payment_hash, status, description)
            VALUES (?, ?, ?, ?, 'reserved', ?)
            """,
            (vendor, url, amount_sats, payment_hash, description),
        )
        await db.execute("COMMIT")
    except Exception:
        # Ensure we don't leave an open transaction on unexpected errors
        try:
            await db.execute("ROLLBACK")
        except Exception:
            pass
        raise

    return daily_limit - spent - amount_sats


async def save_message(session_id: str, role: str, content: str) -> None:
    db = await get_db()
    await db.execute(
        "INSERT INTO messages (session_id, role, content) VALUES (?, ?, ?)",
        (session_id, role, content),
    )
    await db.commit()


async def get_session_messages(session_id: str, limit: int = 40) -> list[dict]:
    """Return the last N messages for a session, oldest first."""
    db = await get_db()
    rows = await db.execute_fetchall(
        """
        SELECT role, content FROM messages
        WHERE session_id = ?
        ORDER BY id DESC LIMIT ?
        """,
        (session_id, limit),
    )
    return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]


async def get_last_session_id() -> str | None:
    """Return the most recently active session ID."""
    db = await get_db()
    rows = await db.execute_fetchall(
        "SELECT session_id FROM messages ORDER BY id DESC LIMIT 1"
    )
    return rows[0]["session_id"] if rows else None


async def list_sessions(limit: int = 50) -> list[dict]:
    """Return all sessions ordered by most recent activity.

    Each entry has: session_id, title (first user message), updated_at.
    """
    db = await get_db()
    rows = await db.execute_fetchall(
        """
        SELECT
            session_id,
            MIN(CASE WHEN role = 'user' THEN content END) AS title,
            MAX(created_at) AS updated_at,
            COUNT(*) AS message_count
        FROM messages
        GROUP BY session_id
        ORDER BY updated_at DESC
        LIMIT ?
        """,
        (limit,),
    )
    return [dict(r) for r in rows]


async def credit_demo_funded_sats(amount_sats: int) -> None:
    """Raise the demo wallet's funded balance by amount_sats (see l402.get_wallet_balance)."""
    db = await get_db()
    await db.execute(
        "INSERT OR IGNORE INTO settings(key, value) VALUES(?, ?)",
        ("demo_funded_sats", "0"),
    )
    await db.execute(
        "UPDATE settings SET value = CAST(CAST(value AS INTEGER) + ? AS TEXT) WHERE key = ?",
        (amount_sats, "demo_funded_sats"),
    )
    await db.commit()


async def stripe_session_processed(session_id: str) -> bool:
    """Check if a Stripe Checkout Session has already been credited (webhook dedup guard)."""
    db = await get_db()
    rows = await db.execute_fetchall(
        "SELECT 1 FROM stripe_topups WHERE session_id = ?", (session_id,)
    )
    return len(rows) > 0


async def record_stripe_topup(
    *,
    session_id: str,
    amount_usd_cents: int,
    tax_usd_cents: int,
    sats_credited: int,
) -> bool:
    """Insert the per-session row. Returns False if the session was already recorded."""
    db = await get_db()
    cur = await db.execute(
        """
        INSERT INTO stripe_topups (session_id, amount_usd_cents, tax_usd_cents, sats_credited)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(session_id) DO NOTHING
        """,
        (session_id, amount_usd_cents, tax_usd_cents, sats_credited),
    )
    await db.commit()
    return cur.rowcount == 1


async def record_stripe_subscription(
    *,
    subscription_id: str,
    customer_id: str,
    sats_per_cycle: int,
    interval: str,
) -> None:
    db = await get_db()
    await db.execute(
        """
        INSERT INTO stripe_subscriptions
            (subscription_id, customer_id, sats_per_cycle, interval, status)
        VALUES (?, ?, ?, ?, 'active')
        ON CONFLICT(subscription_id) DO NOTHING
        """,
        (subscription_id, customer_id, sats_per_cycle, interval),
    )
    await db.commit()


async def get_stripe_subscription(subscription_id: str) -> dict | None:
    db = await get_db()
    rows = await db.execute_fetchall(
        "SELECT * FROM stripe_subscriptions WHERE subscription_id = ?",
        (subscription_id,),
    )
    return dict(rows[0]) if rows else None


async def get_active_stripe_subscription() -> dict | None:
    """Return the most recently created active subscription, if any.

    This app supports one active recurring top-up at a time.
    """
    db = await get_db()
    rows = await db.execute_fetchall(
        """
        SELECT * FROM stripe_subscriptions
        WHERE status = 'active'
        ORDER BY id DESC LIMIT 1
        """,
    )
    return dict(rows[0]) if rows else None


async def set_stripe_subscription_status(subscription_id: str, status: str) -> None:
    db = await get_db()
    await db.execute(
        "UPDATE stripe_subscriptions SET status = ? WHERE subscription_id = ?",
        (status, subscription_id),
    )
    await db.commit()


async def stripe_invoice_processed(invoice_id: str) -> bool:
    """Check if a subscription invoice has already been credited (webhook dedup guard)."""
    db = await get_db()
    rows = await db.execute_fetchall(
        "SELECT 1 FROM stripe_subscription_credits WHERE invoice_id = ?", (invoice_id,)
    )
    return len(rows) > 0


async def record_stripe_subscription_credit(
    *,
    invoice_id: str,
    subscription_id: str,
    amount_usd_cents: int,
    tax_usd_cents: int,
    sats_credited: int,
) -> bool:
    """Insert the per-invoice row. Returns False if the invoice was already recorded."""
    db = await get_db()
    cur = await db.execute(
        """
        INSERT INTO stripe_subscription_credits
            (invoice_id, subscription_id, amount_usd_cents, tax_usd_cents, sats_credited)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(invoice_id) DO NOTHING
        """,
        (invoice_id, subscription_id, amount_usd_cents, tax_usd_cents, sats_credited),
    )
    await db.commit()
    return cur.rowcount == 1


async def get_transactions(limit: int = 50) -> list[dict]:
    db = await get_db()
    rows = await db.execute_fetchall(
        "SELECT * FROM transactions ORDER BY created_at DESC LIMIT ?",
        (limit,),
    )
    return [dict(r) for r in rows]
