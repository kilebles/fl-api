"""Authentication, mandatory email verification (Resend), Google OAuth 2.0 (PKCE), and admin user endpoints."""

import secrets
import time
from datetime import datetime
from typing import Annotated, Any, Literal
from urllib.parse import parse_qs, urlencode, urlparse

import httpx
from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse, RedirectResponse
from loguru import logger
from pydantic import BaseModel, Field

from src.auth.mailer import ResendMailer
from src.auth.permissions import APP_TABS, parse_allowed_tabs, parse_tab_limits
from src.auth.service import (
    API_TOKEN_PREFIX,
    ApiTokenRecord,
    AuthError,
    AuthService,
    EmailNotVerifiedError,
    Principal,
    SessionRecord,
    UserRecord,
    build_pkce_pair,
    describe_user_agent,
    display_username,
    sign_oauth_state,
    verify_oauth_state,
)
from src.auth.usage import UsageTracker
from src.core.settings import Settings
from src.core.time import UtcDatetime
from src.referrals.service import DEFAULT_COMMISSION_PCT, ReferralService

GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_USERINFO_URL = "https://openidconnect.googleapis.com/v1/userinfo"
OAUTH_COOKIE = "fl_oauth_state"
GATEWAY_AUTH_HEADER = "X-Fl-Gateway-Auth"
UNSAFE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}

auth_router = APIRouter(prefix="/api/auth", tags=["auth"])
admin_router = APIRouter(prefix="/api/admin", tags=["admin"])


def get_auth(request: Request) -> AuthService:
    return request.app.state.auth


def get_usage(request: Request) -> UsageTracker:
    return request.app.state.usage


def get_referrals(request: Request) -> ReferralService:
    return request.app.state.referrals


def get_mailer(request: Request) -> ResendMailer:
    return request.app.state.mailer


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings


def _is_https(request: Request) -> bool:
    proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
    return proto == "https" or request.url.scheme == "https"


def _client_ip(request: Request) -> str | None:
    forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    if forwarded:
        return forwarded
    real_ip = request.headers.get("x-real-ip", "").strip()
    if real_ip:
        return real_ip
    return request.client.host if request.client else None


def _origin_tuple(url: str) -> tuple[str, str, int | None] | None:
    try:
        parsed = urlparse(url)
    except ValueError:
        return None
    if not parsed.scheme or not parsed.hostname:
        return None
    return parsed.scheme.lower(), parsed.hostname.lower(), parsed.port


def _is_loopback(host: str) -> bool:
    return host in ("localhost", "127.0.0.1", "::1")


def _trusted_origins(request: Request, settings: Settings) -> set[tuple[str, str, int | None]]:
    trusted: set[tuple[str, str, int | None]] = set()
    for raw in (*settings.cors_origins, settings.frontend_url, settings.public_url):
        if raw:
            tup = _origin_tuple(raw)
            if tup:
                trusted.add(tup)
    host_header = (request.headers.get("x-forwarded-host") or request.headers.get("host") or "").split(",")[0].strip()
    if host_header:
        scheme = "https" if _is_https(request) else request.url.scheme
        tup = _origin_tuple(f"{scheme}://{host_header}")
        if tup:
            trusted.add(tup)
    return trusted


def _verify_csrf(request: Request, settings: Settings, method: str | None = None) -> None:
    """Verify Origin/Referer on unsafe cookie-authenticated requests (OWASP CSRF defense)."""
    if (method or request.method).upper() not in UNSAFE_METHODS:
        return
    source = request.headers.get("origin") or request.headers.get("referer")
    if not source:
        return
    origin = _origin_tuple(source)
    if origin is None:
        raise HTTPException(403, "Недопустимый источник запроса (Origin)")
    trusted = _trusted_origins(request, settings)
    if origin in trusted:
        return
    if _is_loopback(origin[1]) and any(_is_loopback(t[1]) and t[2] == origin[2] for t in trusted):
        return
    raise HTTPException(403, "Межсайтовый запрос отклонён (CSRF)")


def set_session_cookie(response: Response, request: Request, settings: Settings, raw_token: str) -> None:
    response.set_cookie(
        key=settings.auth_cookie_name,
        value=raw_token,
        max_age=max(settings.auth_session_days, 1) * 86400,
        httponly=True,
        secure=_is_https(request),
        samesite="lax",
        path="/",
    )


def clear_session_cookie(response: Response, request: Request, settings: Settings) -> None:
    response.delete_cookie(
        key=settings.auth_cookie_name,
        path="/",
        httponly=True,
        secure=_is_https(request),
        samesite="lax",
    )


def is_team(user: UserRecord) -> bool:
    """Команда: админ или пользователь без ограничения вкладок. Модули по `team` в `X-Fl-Gateway-Auth` решают, показывать ли
    записи других пользователей (клиент видит только свои ролики, монтажи, ниши, профили)."""
    return user.role == "admin" or user.allowed_tabs_json is None


async def _record_direct_usage_once(request: Request, user: UserRecord) -> None:
    if getattr(request.state, "_usage_checked", False):
        return
    request.state._usage_checked = True
    usage: UsageTracker | None = getattr(request.app.state, "usage", None)
    if usage is not None:
        await usage.check_and_record(user, request.method, request.url.path)


async def get_principal(request: Request) -> Principal:
    """Authenticate via signed gateway header, service `API_TOKEN`, or user `fl_session` cookie."""
    settings: Settings = request.app.state.settings
    auth: AuthService = request.app.state.auth

    gw_token = request.headers.get(GATEWAY_AUTH_HEADER, "")
    if gw_token and settings.auth_secret:
        gw_data = verify_oauth_state(gw_token, settings.auth_secret, max_age_seconds=60)
        if gw_data is not None:
            if gw_data.get("svc") is True:
                return Principal(user=None, session=None, is_service=True)
            uid = str(gw_data.get("uid") or "")
            email = str(gw_data.get("email") or "")
            if uid and email:
                user = await auth.ensure_gateway_user(
                    user_id=uid,
                    email=email,
                    username=str(gw_data.get("username") or gw_data.get("name") or ""),
                    role=str(gw_data.get("role") or "user"),
                )
                return Principal(user=user, session=None, is_service=False)

    header = request.headers.get("authorization", "")
    bearer = header.removeprefix("Bearer ").strip() if header.startswith("Bearer ") else ""
    token_param = request.query_params.get("token", "")
    candidate_token = bearer or token_param

    if settings.api_token and candidate_token and secrets.compare_digest(candidate_token, settings.api_token):
        return Principal(user=None, session=None, is_service=True)

    if candidate_token.startswith(API_TOKEN_PREFIX):
        resolved_key = await auth.authenticate_api_token(candidate_token)
        if resolved_key is None:
            raise HTTPException(401, "Недействительный или отозванный ключ MCP")
        user, _ = resolved_key
        await _record_direct_usage_once(request, user)
        return Principal(user=user, session=None, is_service=False)

    raw_cookie = request.cookies.get(settings.auth_cookie_name) or (
        candidate_token if candidate_token and candidate_token != settings.api_token else ""
    )
    if raw_cookie:
        if request.cookies.get(settings.auth_cookie_name):
            _verify_csrf(request, settings)
        resolved = await auth.authenticate_session(raw_cookie)
        if resolved is not None:
            user, sess, renewed = resolved
            await _record_direct_usage_once(request, user)
            if renewed and request.cookies.get(settings.auth_cookie_name):
                request.state.renew_session_token = raw_cookie
            return Principal(user=user, session=sess, is_service=False)
        if request.cookies.get(settings.auth_cookie_name):
            request.state.clear_auth_cookie = True

    if not settings.auth_required and not settings.api_token:
        return Principal(user=None, session=None, is_service=True)

    raise HTTPException(401, "Требуется авторизация")


async def require_user(principal: Annotated[Principal, Depends(get_principal)]) -> Principal:
    if principal.user is None:
        raise HTTPException(401, "Войдите в аккаунт")
    return principal


async def require_admin(principal: Annotated[Principal, Depends(get_principal)]) -> Principal:
    if not principal.is_admin:
        raise HTTPException(403, "Доступ только для администратора")
    return principal


Caller = Annotated[Principal, Depends(get_principal)]
LoggedUser = Annotated[Principal, Depends(require_user)]
AdminCaller = Annotated[Principal, Depends(require_admin)]
Auth = Annotated[AuthService, Depends(get_auth)]
Usage = Annotated[UsageTracker, Depends(get_usage)]
Referrals = Annotated[ReferralService, Depends(get_referrals)]
Mailer = Annotated[ResendMailer, Depends(get_mailer)]


class ProvidersOut(BaseModel):
    email: bool = True
    google: bool
    password_reset: bool = False


class UserOut(BaseModel):
    id: str
    username: str
    email: str
    name: str
    avatar_url: str | None
    avatar_key: str | None = None
    role: Literal["user", "admin"]
    email_verified: bool = True
    has_password: bool
    has_google: bool
    allowed_tabs: list[str] | None = None
    tab_limits: dict[str, int] = Field(default_factory=dict)
    credits_balance: float = 0.0
    created_at: datetime
    current_session_id: str | None = None


class RegisterIn(BaseModel):
    username: str = Field(min_length=3, max_length=32)
    email: str = Field(max_length=320)
    password: str = Field(min_length=8, max_length=128)
    ref_code: str | None = Field(default=None, max_length=64)


class RegisterPendingOut(BaseModel):
    verification_required: Literal[True] = True
    email: str
    username: str


class LoginIn(BaseModel):
    login: str = Field(default="", max_length=320)
    email: str = Field(default="", max_length=320)
    password: str = Field(min_length=1, max_length=256)


class ProfilePatch(BaseModel):
    username: str | None = Field(default=None, max_length=32)
    avatar_key: str | None = Field(default=None, max_length=300)
    clear_avatar: bool = False


class EmailChangeRequestIn(BaseModel):
    new_email: str = Field(max_length=320)
    current_password: str | None = Field(default=None, max_length=256)


class EmailChangeConfirmIn(BaseModel):
    code: str = Field(min_length=4, max_length=16)


class PasswordChangeIn(BaseModel):
    current_password: str | None = Field(default=None, max_length=256)
    new_password: str = Field(min_length=8, max_length=128)
    revoke_other_sessions: bool = True


class PasswordChangedOut(BaseModel):
    ok: bool = True
    revoked_sessions: int


class SessionOut(BaseModel):
    id: str
    device: str
    ip_address: str | None
    user_agent: str | None
    created_at: datetime
    last_seen_at: datetime
    expires_at: datetime
    is_current: bool


class ApiTokenCreateIn(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    expires_in_days: int | None = Field(default=None, ge=1, le=3650)


class ApiTokenOut(BaseModel):
    id: str
    name: str
    token_prefix: str
    created_at: datetime
    last_used_at: datetime | None
    expires_at: datetime | None


class ApiTokenCreatedOut(ApiTokenOut):
    token: str


class AdminUserOut(BaseModel):
    id: str
    username: str
    email: str
    name: str
    avatar_url: str | None
    role: Literal["user", "admin"]
    is_active: bool
    email_verified: bool = False
    has_password: bool
    has_google: bool
    active_sessions: int
    allowed_tabs: list[str] | None = None
    tab_limits: dict[str, int] = Field(default_factory=dict)
    credits_balance: float = 0.0
    referred_by_user_id: str | None = None
    last_active_at: UtcDatetime | None = None
    launches_today: int = 0
    launches_7d: int = 0
    created_at: datetime


class EmailRequestIn(BaseModel):
    email: str = Field(max_length=320)


class PasswordResetConfirmIn(BaseModel):
    token: str = Field(min_length=16, max_length=256)
    new_password: str = Field(min_length=8, max_length=128)


class EmailVerifyConfirmIn(BaseModel):
    token: str | None = Field(default=None, max_length=256)
    email: str | None = Field(default=None, max_length=320)
    code: str | None = Field(default=None, max_length=16)


class AdminUserPatch(BaseModel):
    role: Literal["user", "admin"] | None = None
    is_active: bool | None = None
    allowed_tabs: list[str] | None = None
    tab_limits: dict[str, int] | None = None


class TabDefOut(BaseModel):
    id: str
    label: str
    group: Literal["top", "tools", "bottom"]
    routes: list[str]
    color: str
    dev: bool = False


class AdminUsageTotalsOut(BaseModel):
    active_users: int
    total_users: int
    launches: int
    launches_today: int
    mutations: int
    requests: int
    limit_hits: int


class AdminTabUsageOut(BaseModel):
    tab: str
    label: str
    color: str
    launches: int
    launches_today: int
    mutations: int
    requests: int
    limit_hits: int
    unique_users: int


class AdminDailyUsageOut(BaseModel):
    day: str
    launches: int
    mutations: int
    requests: int
    limit_hits: int
    active_users: int


class AdminUserTabUsageOut(BaseModel):
    tab: str
    label: str
    color: str
    launches: int
    launches_today: int
    requests: int
    limit: int | None = None


class AdminUserUsageOut(BaseModel):
    user_id: str
    username: str
    email: str
    avatar_url: str | None
    role: Literal["user", "admin"]
    is_active: bool
    allowed_tabs: list[str] | None = None
    tab_limits: dict[str, int] = Field(default_factory=dict)
    active_sessions: int
    last_active_at: UtcDatetime | None = None
    launches: int
    launches_today: int
    mutations: int
    requests: int
    limit_hits: int
    by_tab: list[AdminUserTabUsageOut]


class AdminActivityEventOut(BaseModel):
    id: int
    user_id: str
    username: str
    tab: str
    tab_label: str
    tab_color: str
    kind: Literal["launch", "mutation", "limit_hit"]
    action: str
    method: str
    path: str
    created_at: UtcDatetime


class AdminUsageOut(BaseModel):
    days: int
    today: str
    tz: str
    tabs: list[TabDefOut]
    totals: AdminUsageTotalsOut
    by_tab: list[AdminTabUsageOut]
    daily: list[AdminDailyUsageOut]
    users: list[AdminUserUsageOut]
    recent: list[AdminActivityEventOut]


def _resolve_avatar(raw: str | None, request: Request) -> tuple[str | None, str | None]:
    if not raw:
        return None, None
    if raw.startswith("inputs/"):
        return request.app.state.objects.url(raw), raw
    return raw, None


def _user_out(user: UserRecord, request: Request, session_id: str | None = None) -> UserOut:
    avatar_url, avatar_key = _resolve_avatar(user.avatar_url, request)
    uname = display_username(user)
    is_admin = user.role == "admin"
    return UserOut(
        id=user.id,
        username=uname,
        email=user.email,
        name=uname,
        avatar_url=avatar_url,
        avatar_key=avatar_key,
        role="admin" if is_admin else "user",
        email_verified=bool(user.email_verified_at),
        has_password=bool(user.password_hash),
        has_google=bool(user.google_sub),
        allowed_tabs=None if is_admin else parse_allowed_tabs(user.allowed_tabs_json),
        tab_limits={} if is_admin else parse_tab_limits(user.tab_limits_json),
        credits_balance=round(float(user.credits_balance or 0.0), 2),
        created_at=user.created_at,
        current_session_id=session_id,
    )


def _session_out(sess: SessionRecord, current_id: str | None) -> SessionOut:
    return SessionOut(
        id=sess.id,
        device=describe_user_agent(sess.user_agent),
        ip_address=sess.ip_address,
        user_agent=sess.user_agent,
        created_at=sess.created_at,
        last_seen_at=sess.last_seen_at,
        expires_at=sess.expires_at,
        is_current=sess.id == current_id,
    )


def _api_token_out(record: ApiTokenRecord) -> ApiTokenOut:
    return ApiTokenOut(
        id=record.id,
        name=record.name,
        token_prefix=record.token_prefix,
        created_at=record.created_at,
        last_used_at=record.last_used_at,
        expires_at=record.expires_at,
    )


def _safe_next_path(raw: str | None, default: str = "/") -> str:
    if not raw:
        return default
    cleaned = raw.strip()
    if not cleaned.startswith("/") or cleaned.startswith("//") or cleaned.startswith("/\\"):
        return default
    return cleaned


def _frontend_base(request: Request, settings: Settings) -> str:
    referer = request.headers.get("origin") or request.headers.get("referer")
    if referer:
        tup = _origin_tuple(referer)
        trusted = _trusted_origins(request, settings)
        if tup and (
            tup in trusted or (_is_loopback(tup[1]) and any(_is_loopback(t[1]) and t[2] == tup[2] for t in trusted))
        ):
            port_part = f":{tup[2]}" if tup[2] else ""
            return f"{tup[0]}://{tup[1]}{port_part}"
    return settings.frontend_url.rstrip("/")


def _oauth_callback_url(request: Request) -> str:
    proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip() or request.url.scheme
    host = (request.headers.get("x-forwarded-host") or request.headers.get("host") or "").split(",")[0].strip()
    if host:
        return f"{proto}://{host}/api/auth/google/callback"
    return str(request.url_for("google_callback"))


async def exchange_google_code(
    code: str,
    code_verifier: str,
    redirect_uri: str,
    settings: Settings,
) -> dict[str, Any]:
    """Exchange Google authorization code + PKCE verifier and fetch OpenID userinfo."""
    async with httpx.AsyncClient(timeout=15.0) as client:
        token_res = await client.post(
            GOOGLE_TOKEN_URL,
            data={
                "client_id": settings.google_client_id,
                "client_secret": settings.google_client_secret,
                "code": code,
                "code_verifier": code_verifier,
                "grant_type": "authorization_code",
                "redirect_uri": redirect_uri,
            },
        )
        if token_res.status_code != 200:
            raise AuthError("Не удалось подтвердить вход через Google")
        access_token = token_res.json().get("access_token")
        if not access_token:
            raise AuthError("Google не вернул токен доступа")
        info_res = await client.get(
            GOOGLE_USERINFO_URL,
            headers={"Authorization": f"Bearer {access_token}"},
        )
        if info_res.status_code != 200:
            raise AuthError("Не удалось получить профиль Google")
        return info_res.json()


class SessionCheckOut(BaseModel):
    user: UserOut | None


@auth_router.get("/providers")
async def auth_providers(
    settings: Annotated[Settings, Depends(get_settings_dep)],
    mailer: Mailer,
) -> ProvidersOut:
    return ProvidersOut(
        email=True,
        google=bool(settings.google_client_id and settings.google_client_secret),
        password_reset=mailer.enabled,
    )


@auth_router.get("/verify")
async def verify_gateway_auth(
    request: Request,
    response: Response,
    auth: Auth,
    usage: Usage,
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> dict[str, bool]:
    """Caddy `forward_auth` endpoint: validates session/token, checks tab ACL + daily limits, and emits signed `X-Fl-Gateway-Auth`."""
    orig_method = (request.headers.get("x-forwarded-method") or request.method).upper()
    if orig_method == "OPTIONS":
        return {"ok": True}
    from src.api.share import shared_uri_ok  # a signed archive link: no session, the endpoint checks it too

    if orig_method in ("GET", "HEAD") and shared_uri_ok(request.app, request.headers.get("x-forwarded-uri", "")):
        return {"ok": True}

    secret = settings.auth_secret or request.app.state.oauth_secret
    header = request.headers.get("authorization", "")
    bearer = header.removeprefix("Bearer ").strip() if header.startswith("Bearer ") else ""
    orig_uri = request.headers.get("x-forwarded-uri", "")
    orig_path = orig_uri.split("?", 1)[0]
    fwd_token = parse_qs(urlparse(orig_uri).query).get("token", [""])[0] if "?" in orig_uri else ""
    candidate_token = bearer or request.query_params.get("token", "") or fwd_token

    if (
        (orig_method in ("GET", "HEAD") and orig_path in ("/api/v1/remake/docs", "/api/v1/remake/openapi.json", "/api/v1/remake/health"))
        or (orig_method in ("GET", "HEAD") and orig_path.startswith("/api/remake/public/"))
        or (orig_method == "POST" and orig_path == "/api/webhooks/loki")
    ):
        return {"ok": True}

    if orig_path == "/api/v1/remake" or orig_path.startswith("/api/v1/remake/"):
        if candidate_token.startswith("rk_"):
            remake_svc = getattr(request.app.state, "remake", None)
            if remake_svc is not None and await remake_svc.authenticate_api_key(candidate_token):
                return {"ok": True}
            raise HTTPException(401, "Недействительный или отозванный API-ключ")

    if settings.api_token and candidate_token and secrets.compare_digest(candidate_token, settings.api_token):
        response.headers[GATEWAY_AUTH_HEADER] = sign_oauth_state({"svc": True, "iat": int(time.time())}, secret)
        return {"ok": True}

    if candidate_token.startswith(API_TOKEN_PREFIX):
        resolved_key = await auth.authenticate_api_token(candidate_token)
        if resolved_key is None:
            raise HTTPException(401, "Недействительный или отозванный ключ MCP")
        user, _ = resolved_key
        await usage.check_and_record(user, orig_method, orig_uri)
        response.headers[GATEWAY_AUTH_HEADER] = sign_oauth_state(
            {
                "uid": user.id,
                "email": user.email,
                "username": display_username(user),
                "role": user.role,
                "team": is_team(user),
                "iat": int(time.time()),
            },
            secret,
        )
        return {"ok": True}

    raw_cookie = request.cookies.get(settings.auth_cookie_name) or (
        candidate_token if candidate_token and candidate_token != settings.api_token else ""
    )
    if raw_cookie:
        if request.cookies.get(settings.auth_cookie_name):
            _verify_csrf(request, settings, method=orig_method)
        resolved = await auth.authenticate_session(raw_cookie)
        if resolved is not None:
            user, _, renewed = resolved
            await usage.check_and_record(user, orig_method, orig_uri)
            if renewed and request.cookies.get(settings.auth_cookie_name):
                set_session_cookie(response, request, settings, raw_cookie)
            response.headers[GATEWAY_AUTH_HEADER] = sign_oauth_state(
                {
                    "uid": user.id,
                    "email": user.email,
                    "username": display_username(user),
                    "role": user.role,
                    "team": is_team(user),
                    "iat": int(time.time()),
                },
                secret,
            )
            return {"ok": True}
        if request.cookies.get(settings.auth_cookie_name):
            request.state.clear_auth_cookie = True

    raise HTTPException(401, "Требуется авторизация")


@auth_router.get("/session")
async def current_session(
    request: Request,
    response: Response,
    auth: Auth,
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> SessionCheckOut:
    """Non-throwing session probe for SPA bootstrap (`user: null` when signed out)."""
    raw_cookie = request.cookies.get(settings.auth_cookie_name, "")
    if not raw_cookie:
        return SessionCheckOut(user=None)
    resolved = await auth.authenticate_session(raw_cookie)
    if resolved is None:
        clear_session_cookie(response, request, settings)
        return SessionCheckOut(user=None)
    user, sess, renewed = resolved
    if renewed:
        set_session_cookie(response, request, settings, raw_cookie)
    return SessionCheckOut(user=_user_out(user, request, sess.id))


@auth_router.post("/register", status_code=202)
async def register(
    body: RegisterIn,
    request: Request,
    auth: Auth,
    referrals: Referrals,
    mailer: Mailer,
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> RegisterPendingOut:
    _verify_csrf(request, settings)
    if not mailer.enabled:
        raise HTTPException(503, "Отправка писем не настроена на сервере (RESEND_API_KEY)")

    user, verify_token, code = await auth.register(
        email=body.email,
        username=body.username,
        password=body.password,
        ip_address=_client_ip(request),
    )
    if body.ref_code:
        await referrals.apply_ref_on_signup(user.id, body.ref_code)
    frontend = _frontend_base(request, settings)
    verify_url = f"{frontend}/verify-email?{urlencode({'token': verify_token})}"
    await mailer.send_email_verification(user.email, verify_url, code)
    return RegisterPendingOut(email=user.email, username=display_username(user))


@auth_router.post("/login", response_model=UserOut)
async def login(
    body: LoginIn,
    request: Request,
    response: Response,
    auth: Auth,
    mailer: Mailer,
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> UserOut | JSONResponse:
    _verify_csrf(request, settings)
    identifier = (body.login or body.email).strip()
    if not identifier:
        raise HTTPException(422, "Введите логин или почту")

    try:
        user, sess, raw_token = await auth.login(
            identifier=identifier,
            password=body.password,
            ip_address=_client_ip(request),
            user_agent=request.headers.get("user-agent"),
        )
    except EmailNotVerifiedError as exc:
        if mailer.enabled:
            try:
                issued = await auth.issue_unverified_email_challenge(
                    exc.email,
                    ip_address=_client_ip(request),
                    enforce_cooldown=False,
                )
                if issued is not None:
                    _, verify_token, code = issued
                    frontend = _frontend_base(request, settings)
                    verify_url = f"{frontend}/verify-email?{urlencode({'token': verify_token})}"
                    await mailer.send_email_verification(exc.email, verify_url, code)
            except Exception as mail_err:
                logger.warning(f"[auth] could not resend verification on login for {exc.email}: {mail_err}")
        return JSONResponse(
            status_code=403,
            content={"detail": str(exc), "code": "email_not_verified", "email": exc.email},
        )

    set_session_cookie(response, request, settings, raw_token)
    return _user_out(user, request, sess.id)


@auth_router.post("/email/verify/resend")
async def resend_email_verification(
    body: EmailRequestIn,
    request: Request,
    auth: Auth,
    mailer: Mailer,
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> dict[str, bool]:
    _verify_csrf(request, settings)
    if not mailer.enabled:
        raise HTTPException(503, "Отправка писем не настроена на сервере (RESEND_API_KEY)")

    issued = await auth.issue_unverified_email_challenge(
        body.email,
        ip_address=_client_ip(request),
        enforce_cooldown=True,
    )
    if issued is not None:
        user, verify_token, code = issued
        frontend = _frontend_base(request, settings)
        verify_url = f"{frontend}/verify-email?{urlencode({'token': verify_token})}"
        await mailer.send_email_verification(user.email, verify_url, code)
    return {"ok": True}


@auth_router.post("/email/verify/confirm")
async def confirm_email_verification(
    body: EmailVerifyConfirmIn,
    request: Request,
    response: Response,
    auth: Auth,
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> UserOut:
    _verify_csrf(request, settings)
    user, sess, raw_session = await auth.confirm_email_verification(
        token=body.token,
        email=body.email,
        code=body.code,
        ip_address=_client_ip(request),
        user_agent=request.headers.get("user-agent"),
    )
    set_session_cookie(response, request, settings, raw_session)
    return _user_out(user, request, sess.id)


@auth_router.post("/logout", status_code=204)
async def logout(
    request: Request,
    response: Response,
    auth: Auth,
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> None:
    _verify_csrf(request, settings)
    raw_token = request.cookies.get(settings.auth_cookie_name)
    await auth.logout(raw_token)
    clear_session_cookie(response, request, settings)


@auth_router.get("/me")
async def me(principal: LoggedUser, request: Request) -> UserOut:
    assert principal.user is not None
    return _user_out(principal.user, request, principal.session.id if principal.session else None)


@auth_router.patch("/me")
async def patch_me(
    body: ProfilePatch,
    principal: LoggedUser,
    request: Request,
    auth: Auth,
) -> UserOut:
    assert principal.user is not None
    avatar_key = body.avatar_key
    if avatar_key is not None:
        expected_prefix = f"inputs/{principal.user.id}/"
        if not avatar_key.startswith(expected_prefix) or ".." in avatar_key:
            raise HTTPException(422, "Некорректный файл аватара")
        if not await request.app.state.objects.exists(avatar_key):
            raise HTTPException(422, "Загруженный файл не найден")

    user = await auth.update_profile(
        user_id=principal.user.id,
        username=body.username,
        avatar_url=avatar_key,
        clear_avatar=body.clear_avatar,
    )
    return _user_out(user, request, principal.session.id if principal.session else None)


@auth_router.post("/email/change/request")
async def request_email_change(
    body: EmailChangeRequestIn,
    principal: LoggedUser,
    request: Request,
    auth: Auth,
    mailer: Mailer,
) -> dict[str, Any]:
    assert principal.user is not None
    if not mailer.enabled:
        raise HTTPException(503, "Отправка писем не настроена на сервере (RESEND_API_KEY)")
    target_email, code = await auth.request_email_change(
        user_id=principal.user.id,
        new_email=body.new_email,
        current_password=body.current_password,
        ip_address=_client_ip(request),
    )
    await mailer.send_email_change_code(target_email, code)
    return {"ok": True, "email": target_email}


@auth_router.post("/email/change/confirm")
async def confirm_email_change(
    body: EmailChangeConfirmIn,
    principal: LoggedUser,
    request: Request,
    auth: Auth,
) -> UserOut:
    assert principal.user is not None
    user = await auth.confirm_email_change(principal.user.id, body.code)
    return _user_out(user, request, principal.session.id if principal.session else None)


@auth_router.post("/password/forgot")
async def forgot_password(
    body: EmailRequestIn,
    request: Request,
    auth: Auth,
    mailer: Mailer,
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> dict[str, bool]:
    _verify_csrf(request, settings)
    if not mailer.enabled:
        raise HTTPException(503, "Восстановление пароля по почте не настроено на сервере (RESEND_API_KEY)")
    issued = await auth.issue_password_reset(body.email, ip_address=_client_ip(request))
    if issued is not None:
        user, reset_token = issued
        frontend = _frontend_base(request, settings)
        reset_url = f"{frontend}/reset-password?{urlencode({'token': reset_token})}"
        await mailer.send_password_reset(user.email, reset_url)
    return {"ok": True}


@auth_router.post("/password/reset")
async def reset_password(
    body: PasswordResetConfirmIn,
    request: Request,
    response: Response,
    auth: Auth,
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> UserOut:
    _verify_csrf(request, settings)
    user, sess, raw_token = await auth.reset_password_with_token(
        raw_token=body.token,
        new_password=body.new_password,
        ip_address=_client_ip(request),
        user_agent=request.headers.get("user-agent"),
    )
    set_session_cookie(response, request, settings, raw_token)
    return _user_out(user, request, sess.id)


@auth_router.post("/password")
async def change_password(body: PasswordChangeIn, principal: LoggedUser, auth: Auth) -> PasswordChangedOut:
    assert principal.user is not None
    revoked = await auth.change_password(
        user_id=principal.user.id,
        new_password=body.new_password,
        current_password=body.current_password,
        keep_session_id=principal.session.id if principal.session else None,
        revoke_others=body.revoke_other_sessions,
    )
    return PasswordChangedOut(ok=True, revoked_sessions=revoked)


@auth_router.get("/sessions")
async def list_sessions(principal: LoggedUser, auth: Auth) -> list[SessionOut]:
    assert principal.user is not None
    current_id = principal.session.id if principal.session else None
    sessions = await auth.list_sessions(principal.user.id)
    sessions.sort(key=lambda s: (0 if s.id == current_id else 1, -s.last_seen_at.timestamp()))
    return [_session_out(s, current_id) for s in sessions]


@auth_router.delete("/sessions/{session_id}", status_code=204)
async def delete_session(
    session_id: str,
    principal: LoggedUser,
    request: Request,
    response: Response,
    auth: Auth,
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> None:
    assert principal.user is not None
    await auth.revoke_session(principal.user.id, session_id)
    if principal.session and principal.session.id == session_id:
        clear_session_cookie(response, request, settings)


@auth_router.post("/sessions/revoke-others")
async def revoke_others(principal: LoggedUser, auth: Auth) -> dict[str, int]:
    assert principal.user is not None
    revoked = await auth.revoke_other_sessions(
        principal.user.id,
        principal.session.id if principal.session else None,
    )
    return {"revoked": revoked}


@auth_router.get("/tokens")
async def list_api_tokens(principal: LoggedUser, auth: Auth) -> list[ApiTokenOut]:
    assert principal.user is not None
    records = await auth.list_api_tokens(principal.user.id)
    return [_api_token_out(r) for r in records]


@auth_router.post("/tokens", status_code=201)
async def create_api_token(
    body: ApiTokenCreateIn,
    principal: LoggedUser,
    auth: Auth,
) -> ApiTokenCreatedOut:
    assert principal.user is not None
    record, raw_token = await auth.create_api_token(
        user_id=principal.user.id,
        name=body.name,
        expires_in_days=body.expires_in_days,
    )
    return ApiTokenCreatedOut(
        **_api_token_out(record).model_dump(),
        token=raw_token,
    )


@auth_router.delete("/tokens/{token_id}", status_code=204)
async def delete_api_token(
    token_id: str,
    principal: LoggedUser,
    auth: Auth,
) -> None:
    assert principal.user is not None
    await auth.revoke_api_token(principal.user.id, token_id)


@auth_router.get("/google/start")
async def google_start(
    request: Request,
    auth: Auth,
    settings: Annotated[Settings, Depends(get_settings_dep)],
    next: str = "/",
    intent: Literal["login", "link"] = "login",
    ref: str | None = None,
) -> RedirectResponse:
    host_hdr = (request.headers.get("x-forwarded-host") or request.headers.get("host") or "").split(",")[0].strip()
    qs = f"?{request.url.query}" if request.url.query else ""
    if host_hdr == "127.0.0.1" or host_hdr.startswith("127.0.0.1:"):
        localhost_hdr = host_hdr.replace("127.0.0.1", "localhost", 1)
        return RedirectResponse(f"{request.url.scheme}://{localhost_hdr}{request.url.path}{qs}", status_code=302)

    canonical = _origin_tuple(settings.frontend_url)
    req_origin = _origin_tuple(f"{'https' if _is_https(request) else request.url.scheme}://{host_hdr}") if host_hdr else None
    if (
        canonical
        and canonical[0] == "https"
        and not _is_loopback(canonical[1])
        and req_origin
        and not _is_loopback(req_origin[1])
        and req_origin[1] != "testserver"
        and (req_origin[0] != "https" or req_origin[1] != canonical[1])
    ):
        return RedirectResponse(f"{settings.frontend_url.rstrip('/')}{request.url.path}{qs}", status_code=302)

    frontend = _frontend_base(request, settings).replace("://127.0.0.1", "://localhost")
    safe_next = _safe_next_path(next, "/account" if intent == "link" else "/")
    fallback_page = "/account" if intent == "link" else "/login"

    if not settings.google_client_id or not settings.google_client_secret:
        err = urlencode({"auth_error": "Вход через Google ещё не настроен на сервере (GOOGLE_CLIENT_ID)"})
        return RedirectResponse(f"{frontend}{fallback_page}?{err}", status_code=302)

    link_user_id: str | None = None
    if intent == "link":
        raw_cookie = request.cookies.get(settings.auth_cookie_name, "")
        resolved = await auth.authenticate_session(raw_cookie) if raw_cookie else None
        if resolved is None:
            return RedirectResponse(f"{frontend}/login?{urlencode({'next': '/account'})}", status_code=302)
        link_user_id = resolved[0].id

    verifier, challenge = build_pkce_pair()
    nonce = secrets.token_urlsafe(24)
    state_cookie = sign_oauth_state(
        {
            "nonce": nonce,
            "verifier": verifier,
            "next": safe_next,
            "frontend": frontend,
            "link_user_id": link_user_id,
            "ref": (ref or "").strip()[:64] or None,
            "iat": int(time.time()),
        },
        request.app.state.oauth_secret,
    )
    params = {
        "client_id": settings.google_client_id,
        "redirect_uri": _oauth_callback_url(request),
        "response_type": "code",
        "scope": "openid email profile",
        "state": nonce,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
        "prompt": "select_account",
    }
    redirect = RedirectResponse(f"{GOOGLE_AUTH_URL}?{urlencode(params)}", status_code=302)
    redirect.set_cookie(
        key=OAUTH_COOKIE,
        value=state_cookie,
        max_age=600,
        httponly=True,
        secure=_is_https(request),
        samesite="lax",
        path="/api/auth/google",
    )
    return redirect


@auth_router.get("/google/callback", name="google_callback")
async def google_callback(
    request: Request,
    auth: Auth,
    referrals: Referrals,
    settings: Annotated[Settings, Depends(get_settings_dep)],
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
) -> RedirectResponse:
    raw_state = request.cookies.get(OAUTH_COOKIE, "")
    stored = verify_oauth_state(raw_state, request.app.state.oauth_secret) if raw_state else None
    frontend = (stored.get("frontend") if stored else None) or settings.frontend_url.rstrip("/")
    link_user_id: str | None = stored.get("link_user_id") if stored else None
    safe_next = _safe_next_path(stored.get("next") if stored else None, "/account" if link_user_id else "/")
    error_path = "/account" if link_user_id else "/login"

    def _fail(message: str) -> RedirectResponse:
        sep = "&" if "?" in error_path else "?"
        resp = RedirectResponse(f"{frontend}{error_path}{sep}{urlencode({'auth_error': message})}", status_code=302)
        resp.delete_cookie(OAUTH_COOKIE, path="/api/auth/google")
        return resp

    if error:
        return _fail("Вход через Google отменён")
    if not stored or not state or not code or not secrets.compare_digest(str(stored.get("nonce", "")), state):
        return _fail("Сессия входа истекла — попробуйте снова")

    exchanger = getattr(request.app.state, "google_exchanger", exchange_google_code)
    try:
        profile = await exchanger(code, str(stored["verifier"]), _oauth_callback_url(request), settings)
        sub = str(profile.get("sub") or "")
        email = str(profile.get("email") or "")
        verified = bool(profile.get("email_verified"))
        name = profile.get("name")
        picture = profile.get("picture")

        if link_user_id:
            await auth.link_google(link_user_id, sub, picture)
            resp = RedirectResponse(f"{frontend}{safe_next}", status_code=302)
            resp.delete_cookie(OAUTH_COOKIE, path="/api/auth/google")
            return resp

        user, _, raw_token = await auth.login_or_register_google(
            google_sub=sub,
            email=email,
            email_verified=verified,
            name=name,
            picture=picture,
            ip_address=_client_ip(request),
            user_agent=request.headers.get("user-agent"),
        )
        if stored.get("ref"):
            await referrals.apply_ref_on_signup(user.id, str(stored["ref"]), only_if_recent=True)
    except AuthError as e:
        return _fail(str(e))
    except Exception:
        return _fail("Ошибка авторизации через Google")

    resp = RedirectResponse(f"{frontend}{safe_next}", status_code=302)
    resp.delete_cookie(OAUTH_COOKIE, path="/api/auth/google")
    set_session_cookie(resp, request, settings, raw_token)
    return resp


@auth_router.delete("/google")
async def unlink_google(principal: LoggedUser, request: Request, auth: Auth) -> UserOut:
    assert principal.user is not None
    user = await auth.unlink_google(principal.user.id)
    return _user_out(user, request, principal.session.id if principal.session else None)


def _admin_user_out(
    u: UserRecord,
    active_sessions: int,
    summary: dict[str, Any] | None,
    request: Request,
) -> AdminUserOut:
    avatar_url, _ = _resolve_avatar(u.avatar_url, request)
    uname = display_username(u)
    is_admin = u.role == "admin"
    info = summary or {}
    return AdminUserOut(
        id=u.id,
        username=uname,
        email=u.email,
        name=uname,
        avatar_url=avatar_url,
        role="admin" if is_admin else "user",
        is_active=u.is_active,
        email_verified=bool(u.email_verified_at),
        has_password=bool(u.password_hash),
        has_google=bool(u.google_sub),
        active_sessions=active_sessions,
        allowed_tabs=None if is_admin else parse_allowed_tabs(u.allowed_tabs_json),
        tab_limits={} if is_admin else parse_tab_limits(u.tab_limits_json),
        credits_balance=round(float(u.credits_balance or 0.0), 2),
        referred_by_user_id=u.referred_by_user_id,
        last_active_at=info.get("last_active_at"),
        launches_today=int(info.get("launches_today", 0)),
        launches_7d=int(info.get("launches_7d", 0)),
        created_at=u.created_at,
    )


@admin_router.get("/tabs")
async def admin_list_tabs(_admin: AdminCaller) -> list[TabDefOut]:
    return [
        TabDefOut(
            id=t.id,
            label=t.label,
            group=t.group,
            routes=list(t.routes),
            color=t.color,
            dev=t.dev,
        )
        for t in APP_TABS
    ]


@admin_router.get("/usage")
async def admin_usage(
    _admin: AdminCaller,
    request: Request,
    usage: Usage,
    days: int = Query(7, ge=1, le=90),
    user_id: str | None = Query(None, max_length=64),
    tab: str | None = Query(None, max_length=32),
    limit: int = Query(100, ge=1, le=500),
) -> AdminUsageOut:
    report = await usage.admin_usage_report(days=days, user_id=user_id, tab=tab, limit=limit)
    users_out = []
    for item in report["users"]:
        raw_avatar = item.pop("raw_avatar_url", None)
        avatar_url, _ = _resolve_avatar(raw_avatar, request)
        users_out.append(AdminUserUsageOut(**item, avatar_url=avatar_url))
    return AdminUsageOut(
        days=report["days"],
        today=report["today"],
        tz=report["tz"],
        tabs=[TabDefOut(**t) for t in report["tabs"]],
        totals=AdminUsageTotalsOut(**report["totals"]),
        by_tab=[AdminTabUsageOut(**item) for item in report["by_tab"]],
        daily=[AdminDailyUsageOut(**item) for item in report["daily"]],
        users=users_out,
        recent=[AdminActivityEventOut(**item) for item in report["recent"]],
    )


@admin_router.get("/users")
async def admin_list_users(_admin: AdminCaller, request: Request, auth: Auth, usage: Usage) -> list[AdminUserOut]:
    rows = await auth.list_users()
    summaries = await usage.user_activity_summaries()
    return [_admin_user_out(item["user"], item["active_sessions"], summaries.get(item["user"].id), request) for item in rows]


@admin_router.patch("/users/{user_id}")
async def admin_patch_user(
    user_id: str,
    body: AdminUserPatch,
    admin: AdminCaller,
    request: Request,
    auth: Auth,
    usage: Usage,
) -> AdminUserOut:
    fields = body.model_fields_set
    user = await auth.admin_update_user(
        actor_id=admin.user_id,
        target_id=user_id,
        role=body.role,
        is_active=body.is_active,
        allowed_tabs=body.allowed_tabs,
        update_allowed_tabs="allowed_tabs" in fields,
        tab_limits=body.tab_limits,
        update_tab_limits="tab_limits" in fields,
    )
    rows = await auth.list_users()
    active_sessions = next((r["active_sessions"] for r in rows if r["user"].id == user.id), 0)
    summaries = await usage.user_activity_summaries()
    return _admin_user_out(user, active_sessions, summaries.get(user.id), request)


# ---------------------------------------------------------------------------
# Referrals, invite links, and token balance
# ---------------------------------------------------------------------------


class ReferralEarningOut(BaseModel):
    id: str
    link_id: str | None = None
    referrer_id: str
    referrer_username: str
    referred_id: str
    referred_username: str
    base_amount: float
    commission_pct: int
    tokens_awarded: float
    reason: str = ""
    created_at: UtcDatetime


class MyReferralOut(BaseModel):
    code: str
    url: str
    commission_pct: int = DEFAULT_COMMISSION_PCT
    signup_bonus: float = 0.0
    enabled: bool = True
    invited_count: int = 0
    total_earned: float = 0.0
    credits_balance: float = 0.0
    earnings: list[ReferralEarningOut] = Field(default_factory=list)


class ReferralLinkOut(BaseModel):
    id: str
    code: str
    url: str
    label: str
    owner_user_id: str | None = None
    owner_username: str | None = None
    owner_email: str | None = None
    commission_pct: int = DEFAULT_COMMISSION_PCT
    signup_bonus: float = 0.0
    allowed_tabs: list[str] | None = None
    max_uses: int | None = None
    uses_count: int = 0
    total_earned: float = 0.0
    enabled: bool = True
    created_at: UtcDatetime


class AdminReferralsStatsOut(BaseModel):
    total_links: int
    active_links: int
    total_invited: int
    total_tokens_awarded: float
    default_commission_pct: int = DEFAULT_COMMISSION_PCT


class AdminReferralsOverviewOut(BaseModel):
    stats: AdminReferralsStatsOut
    links: list[ReferralLinkOut]
    earnings: list[ReferralEarningOut]


class AdminReferralCreateIn(BaseModel):
    label: str = Field(default="", max_length=120)
    code: str | None = Field(default=None, max_length=40)
    owner_user_id: str | None = Field(default=None, max_length=64)
    commission_pct: int = Field(default=DEFAULT_COMMISSION_PCT, ge=0, le=100)
    signup_bonus: float = Field(default=0.0, ge=0.0, le=1_000_000.0)
    allowed_tabs: list[str] | None = None
    max_uses: int | None = Field(default=None, ge=1, le=1_000_000)
    enabled: bool = True


class AdminReferralPatchIn(BaseModel):
    label: str | None = Field(default=None, max_length=120)
    owner_user_id: str | None = Field(default=None, max_length=64)
    commission_pct: int | None = Field(default=None, ge=0, le=100)
    signup_bonus: float | None = Field(default=None, ge=0.0, le=1_000_000.0)
    allowed_tabs: list[str] | None = None
    max_uses: int | None = Field(default=None, ge=1, le=1_000_000)
    enabled: bool | None = None


class AdminCreditGrantIn(BaseModel):
    amount: float = Field(ge=-1_000_000.0, le=1_000_000.0)
    reason: str = Field(default="", max_length=200)
    trigger_referral: bool = True


class ReferralAwardInfoOut(BaseModel):
    referrer_id: str
    referrer_username: str
    tokens_awarded: float
    commission_pct: int


class AdminCreditGrantOut(BaseModel):
    user_id: str
    credits_balance: float
    referral_awarded: ReferralAwardInfoOut | None = None


def _ref_url(frontend: str, code: str) -> str:
    return f"{frontend.rstrip('/')}/register?ref={code}"


@auth_router.get("/referral")
async def my_referral(
    principal: LoggedUser,
    request: Request,
    referrals: Referrals,
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> MyReferralOut:
    assert principal.user is not None
    summary = await referrals.get_my_summary(principal.user.id)
    frontend = _frontend_base(request, settings)
    return MyReferralOut(
        **summary,
        url=_ref_url(frontend, summary["code"]),
    )


@admin_router.get("/referrals")
async def admin_list_referrals(
    _admin: AdminCaller,
    request: Request,
    referrals: Referrals,
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> AdminReferralsOverviewOut:
    data = await referrals.admin_overview()
    frontend = _frontend_base(request, settings)
    return AdminReferralsOverviewOut(
        stats=AdminReferralsStatsOut(**data["stats"]),
        links=[ReferralLinkOut(**item, url=_ref_url(frontend, item["code"])) for item in data["links"]],
        earnings=[ReferralEarningOut(**item) for item in data["earnings"]],
    )


@admin_router.post("/referrals", status_code=201)
async def admin_create_referral(
    body: AdminReferralCreateIn,
    _admin: AdminCaller,
    request: Request,
    referrals: Referrals,
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> ReferralLinkOut:
    item = await referrals.create_link(
        label=body.label,
        code=body.code,
        owner_user_id=body.owner_user_id,
        commission_pct=body.commission_pct,
        signup_bonus=body.signup_bonus,
        allowed_tabs=body.allowed_tabs,
        max_uses=body.max_uses,
        enabled=body.enabled,
    )
    frontend = _frontend_base(request, settings)
    return ReferralLinkOut(**item, url=_ref_url(frontend, item["code"]))


@admin_router.patch("/referrals/{link_id}")
async def admin_patch_referral(
    link_id: str,
    body: AdminReferralPatchIn,
    _admin: AdminCaller,
    request: Request,
    referrals: Referrals,
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> ReferralLinkOut:
    fields = body.model_fields_set
    item = await referrals.update_link(
        link_id,
        label=body.label,
        owner_user_id=body.owner_user_id,
        update_owner="owner_user_id" in fields,
        commission_pct=body.commission_pct,
        signup_bonus=body.signup_bonus,
        allowed_tabs=body.allowed_tabs,
        update_allowed_tabs="allowed_tabs" in fields,
        max_uses=body.max_uses,
        update_max_uses="max_uses" in fields,
        enabled=body.enabled,
    )
    frontend = _frontend_base(request, settings)
    return ReferralLinkOut(**item, url=_ref_url(frontend, item["code"]))


@admin_router.delete("/referrals/{link_id}", status_code=204)
async def admin_delete_referral(
    link_id: str,
    _admin: AdminCaller,
    referrals: Referrals,
) -> None:
    await referrals.delete_link(link_id)


@admin_router.post("/users/{user_id}/credits")
async def admin_grant_user_credits(
    user_id: str,
    body: AdminCreditGrantIn,
    _admin: AdminCaller,
    referrals: Referrals,
) -> AdminCreditGrantOut:
    res = await referrals.credit_user(
        user_id=user_id,
        amount=body.amount,
        reason=body.reason,
        trigger_referral=body.trigger_referral,
    )
    return AdminCreditGrantOut(
        user_id=res["user_id"],
        credits_balance=res["credits_balance"],
        referral_awarded=ReferralAwardInfoOut(**res["referral_awarded"]) if res["referral_awarded"] else None,
    )
