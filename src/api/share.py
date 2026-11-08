"""Shareable job archive links: signed, valid SHARE_DAYS days, only for one archive (videos / images / all).

`POST /api/jobs/{id}/zip/link?kind=` (signed-in owner or admin) → `{url, expires}`; the url
`/api/jobs/{id}/zip/shared?kind=&exp=&sig=` streams the same ZIP as `/api/jobs/{id}/zip` without a session —
for an editor, another computer or a download manager. The signature (HMAC-SHA256 over job id, kind and expiry)
uses AUTH_SECRET, else API_TOKEN, else the per-process secret (then links die with a restart). Caddy's
`forward_auth` lets such requests through (`shared_uri_ok` in /api/auth/verify); the endpoint checks the signature
itself either way.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import time
from datetime import datetime, timezone
from typing import Literal
from urllib.parse import parse_qs, urlencode, urlparse

from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

from src.api.auth import Caller
from src.api.routes import Queue, job_zip_response

SHARE_DAYS = 7
SHARED_PATH_RE = re.compile(r"^/api/jobs/([A-Za-z0-9_-]+)/zip/shared/?$")
Kind = Literal["video", "image", "all"]


def share_secret(app: FastAPI) -> str:
    settings = app.state.settings
    return settings.auth_secret or settings.api_token or app.state.oauth_secret


def share_sig(secret: str, job_id: str, kind: str | None, exp: int) -> str:
    msg = f"zip|{job_id}|{kind or 'all'}|{exp}".encode()
    return hmac.new(secret.encode(), msg, hashlib.sha256).hexdigest()[:40]


def share_valid(secret: str, job_id: str, kind: str | None, exp: object, sig: str | None) -> bool:
    try:
        when = int(str(exp))
    except ValueError:
        return False
    return when > time.time() and hmac.compare_digest(share_sig(secret, job_id, kind, when), sig or "")


def shared_uri_ok(app: FastAPI, uri: str) -> bool:
    """For `forward_auth`: the original request is a valid shared archive link."""
    u = urlparse(uri or "")
    m = SHARED_PATH_RE.match(u.path)
    if not m:
        return False
    q = {k: v[0] for k, v in parse_qs(u.query).items()}
    return share_valid(share_secret(app), m.group(1), q.get("kind") or None, q.get("exp"), q.get("sig"))


link_router = APIRouter(prefix="/api")  # included with auth
shared_router = APIRouter(prefix="/api")  # no auth: the signature is the key


@link_router.post("/jobs/{job_id}/zip/link")
async def job_zip_link(job_id: str, request: Request, queue: Queue, caller: Caller, kind: Kind | None = None) -> dict:
    """A link to this job's archive that works without signing in for SHARE_DAYS days."""
    await queue.record(job_id, user_id=None if caller.is_admin else caller.user_id)  # 404 if not the caller's job
    exp = int(time.time()) + SHARE_DAYS * 86400
    query = {**({"kind": kind} if kind else {}), "exp": exp, "sig": share_sig(share_secret(request.app), job_id, kind, exp)}
    return {"url": f"/api/jobs/{job_id}/zip/shared?{urlencode(query)}",
            "expires": datetime.fromtimestamp(exp, timezone.utc).isoformat(), "days": SHARE_DAYS}


@shared_router.get("/jobs/{job_id}/zip/shared")
async def job_zip_shared(job_id: str, request: Request, queue: Queue, exp: str = "", sig: str = "",
                         kind: Kind | None = None) -> StreamingResponse:
    if not share_valid(share_secret(request.app), job_id, kind, exp, sig):
        raise HTTPException(403, "Ссылка недействительна или истекла")
    return await job_zip_response(job_id, request, queue, None, kind)
