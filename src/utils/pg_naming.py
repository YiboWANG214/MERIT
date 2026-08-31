import hashlib
import re

def safe_pg_db_name(prefix: str, tag: str, max_len: int = 63) -> str:
    """
    Postgres identifiers are limited to 63 bytes.
    Make a stable, safe, short name (prefix__<10-hex>).
    """
    prefix = re.sub(r"[^a-zA-Z0-9_]+", "_", prefix)
    tag    = re.sub(r"[^a-zA-Z0-9_]+", "_", tag)
    h = hashlib.sha1(f"{prefix}|{tag}".encode("utf-8")).hexdigest()[:10]
    base = prefix[: max(1, max_len - (2 + 10))]
    return f"{base}__{h}"
