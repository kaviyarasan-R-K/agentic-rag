import secrets

from ..models import Blocked, Principal
from ..util import sha256_hex

KEY_PREFIX = "rk_"
MIN_BOOTSTRAP_KEY_CHARS = 32


def generate_key():
    """(plain_key, display_prefix, key_hash). Show plain_key once, store the other two."""
    plain = KEY_PREFIX + secrets.token_urlsafe(32)
    return plain, plain[:10], sha256_hex(plain)


def hash_key(plain: str) -> str:
    return sha256_hex(plain)


def parse_bearer(header: str | None) -> str | None:
    if not header:
        return None
    parts = header.split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        return None
    return parts[1].strip()


def authenticate(store, header: str | None) -> Principal | None:
    token = parse_bearer(header)
    if token is None:
        return None
    row = store.find_api_key(hash_key(token))
    if row is None:
        return None
    return Principal(tenant_id=row["tenant_id"], key_id=row["id"], role=row["role"],
                     groups=tuple(row["groups"]), label=row.get("label") or "")


def require(principal: Principal, role: str) -> None:
    if not principal.can(role):
        raise Blocked("forbidden: this key's role is too low for that action", 403)


def bootstrap(store, admin_key: str, tenant_name: str = "default", groups=()) -> str | None:
    """Make sure a tenant and an admin key exist at start-up, so a fresh deployment works without a shell. Idempotent."""
    if not admin_key:
        return None
    if len(admin_key) < MIN_BOOTSTRAP_KEY_CHARS:
        raise ValueError(f"ERAG_BOOTSTRAP_ADMIN_KEY must be at least {MIN_BOOTSTRAP_KEY_CHARS} characters "
                         "(generate one: python -c \"import secrets;print('rk_'+secrets.token_urlsafe(32))\")")
    tid = store.create_tenant(tenant_name)
    digest = hash_key(admin_key)
    if store.find_api_key(digest) is None:
        store.add_api_key(tid, digest, admin_key[:10], "admin", list(groups), "bootstrap")
    return tid
