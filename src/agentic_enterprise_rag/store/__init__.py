from .base import SqlStore, acl_list, acl_text
from .sqlite import SqliteStore


def open_store(settings) -> SqlStore:
    """Postgres (Supabase) when ERAG_DATABASE_URL is set, otherwise a local SQLite file."""
    if settings.uses_postgres:
        from .postgres import PgStore

        return PgStore(settings.database_url, pool_max=settings.pg_pool_max, dim=settings.embedding_dim)
    return SqliteStore(settings.sqlite_path, dim=settings.embedding_dim)


__all__ = ["SqlStore", "SqliteStore", "open_store", "acl_text", "acl_list"]