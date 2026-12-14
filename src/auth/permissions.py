"""Canonical tab registry, per-user tab ACL enforcement, and request action classification."""

from __future__ import annotations

import json
import posixpath
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal
from urllib.parse import unquote, urlparse

if TYPE_CHECKING:
    from src.auth.service import UserRecord

ActionKind = Literal["launch", "mutation", "read", "ignore"]
TabGroup = Literal["top", "tools", "bottom"]


class TabAccessDeniedError(PermissionError):
    """Raised when a user tries to access a tab or API module disabled for their account."""


class TabLimitExceededError(RuntimeError):
    """Raised when a non-admin user exceeds their configured daily launch quota for a tab."""


@dataclass(frozen=True, slots=True)
class TabSpec:
    """Single sidebar section / capability in Motion Pr."""

    id: str
    label: str
    group: TabGroup
    routes: tuple[str, ...]
    color: str
    dev: bool = False


APP_TABS: tuple[TabSpec, ...] = (
    TabSpec("videos", "Ролики", "top", ("/videos",), "#e8804a"),
    TabSpec("analytics", "Аналитика", "tools", ("/analytics",), "#60a5fa"),
    TabSpec("script", "Сценарий", "tools", ("/script",), "#c9a04f"),
    TabSpec("prompts", "Промпты", "tools", ("/prompts",), "#8b7cf0"),
    TabSpec("voice", "Озвучка", "tools", ("/voice",), "#d9658f"),
    TabSpec("generations", "Генерации", "tools", ("/", "/batch", "/jobs"), "#7c8aa0"),
    TabSpec("avatars", "Аватар", "tools", ("/avatars",), "#a78bfa"),
    TabSpec("footage", "Поиск видео", "tools", ("/footage",), "#4fb3a9"),
    TabSpec("graphics", "Карточки", "tools", ("/graphics",), "#38bdf8"),
    TabSpec("music", "Музыка", "tools", ("/music",), "#f472b6", dev=True),
    TabSpec("edit", "Монтаж", "tools", ("/edit",), "#4a9be8"),
    TabSpec("remake", "Ремейк", "tools", ("/remake",), "#f97316"),
    TabSpec("docs", "Документация", "bottom", ("/docs",), "#94a3b8"),
    TabSpec("library", "Библиотека", "bottom", ("/library",), "#9ca3af", dev=True),
    TabSpec("history", "История", "bottom", ("/history",), "#6e7581", dev=True),
)

TAB_BY_ID: dict[str, TabSpec] = {t.id: t for t in APP_TABS}
TAB_ORDER: dict[str, int] = {t.id: idx for idx, t in enumerate(APP_TABS)}
VALID_TAB_IDS: frozenset[str] = frozenset(TAB_BY_ID)
_MUTATING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


@dataclass(frozen=True, slots=True)
class RoutePolicy:
    """Authorization + usage-metering policy resolved for an HTTP method and URI path."""

    admin_only: bool = False
    required_any: tuple[str, ...] = ()
    tab: str | None = None
    kind: ActionKind = "ignore"
    action: str | None = None


def parse_allowed_tabs(raw: str | None) -> list[str] | None:
    """Decode `users.allowed_tabs_json`; `None` means unrestricted access to all standard tabs."""
    if raw is None:
        return None
    try:
        parsed = json.loads(raw)
    except Exception:
        return None
    if parsed is None:
        return None
    if not isinstance(parsed, list):
        return None
    seen: set[str] = set()
    cleaned = [t for t in parsed if isinstance(t, str) and t in VALID_TAB_IDS and not (t in seen or seen.add(t))]
    cleaned.sort(key=lambda t: TAB_ORDER[t])
    return cleaned


def serialize_allowed_tabs(tabs: list[str] | None) -> str | None:
    """Validate and encode an `allowed_tabs` payload; `None` restores full access."""
    if tabs is None:
        return None
    from src.auth.service import AuthError

    seen: set[str] = set()
    cleaned: list[str] = []
    for raw in tabs:
        tid = str(raw).strip()
        if tid not in VALID_TAB_IDS:
            raise AuthError(f"Неизвестный раздел: {tid}")
        if tid not in seen:
            seen.add(tid)
            cleaned.append(tid)
    cleaned.sort(key=lambda t: TAB_ORDER[t])
    return json.dumps(cleaned, separators=(",", ":"))


def parse_tab_limits(raw: str | None) -> dict[str, int]:
    """Decode `users.tab_limits_json` into `{tab_id: positive_daily_limit}`."""
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except Exception:
        return {}
    if not isinstance(parsed, dict):
        return {}
    out: dict[str, int] = {}
    for k, v in parsed.items():
        if isinstance(k, str) and k in VALID_TAB_IDS and isinstance(v, (int, float)) and not isinstance(v, bool):
            ival = int(v)
            if ival > 0:
                out[k] = ival
    return out


def serialize_tab_limits(limits: dict[str, int] | None) -> str | None:
    """Validate and encode `{tab_id: daily_limit}`; removes zero/empty entries."""
    if not limits:
        return None
    from src.auth.service import AuthError

    cleaned: dict[str, int] = {}
    for k, v in limits.items():
        tid = str(k).strip()
        if tid not in VALID_TAB_IDS:
            raise AuthError(f"Неизвестный раздел в лимитах: {tid}")
        if isinstance(v, bool) or not isinstance(v, int):
            raise AuthError(f"Некорректный лимит для раздела {tid}")
        if v < 0 or v > 10000:
            raise AuthError("Дневной лимит должен быть от 0 до 10000")
        if v > 0:
            cleaned[tid] = v
    if not cleaned:
        return None
    return json.dumps(cleaned, separators=(",", ":"), sort_keys=True)


_ABSOLUTE_URL = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")


def _normalize_path(raw_uri: str) -> str:
    """The path the way the upstream routes it. Caddy matches a route by the decoded path and passes the raw one both
    to `forward_auth` (`X-Forwarded-Uri`) and to the module, where uvicorn percent-decodes it before routing: an
    encoded letter (`/api/%79outube/channels`) used to fall out of every rule here (policy «ignore» — no tab, no
    admin-only, no usage) and still reach the module (10.12). So: the request target split by hand (it is not a URL —
    `//api/jobs` must not lose its first segment as a host), decoded once like uvicorn, backslashes as slashes,
    doubled slashes and dot segments folded like Caddy's matcher does."""
    target = (raw_uri or "/").split("#", 1)[0].split("?", 1)[0]
    if _ABSOLUTE_URL.match(target):  # an absolute URL (direct calls pass `request.url.path`, proxies may not)
        target = urlparse(target).path
    path = unquote(target or "/").replace("\\", "/")
    if not path.startswith("/"):
        path = "/" + path
    if "//" in path or "/." in path:
        path = posixpath.normpath(path)
        if path.startswith("//"):  # normpath keeps exactly two leading slashes
            path = path[1:]
    if len(path) > 1:
        path = path.rstrip("/")
    return path or "/"


# «Озвучка», которая нужна вкладке «Ролики» (шаг «Озвучка» мастера): без задач озвучки и проектов
VOICE_FOR_REELS = ("/api/voice/profiles", "/api/voice/voices", "/api/voice/languages", "/api/voice/models")


def _under(path: str, prefixes: tuple[str, ...]) -> bool:
    return any(path == p or path.startswith(p + "/") for p in prefixes)


def _is_cancel_or_stop(path: str) -> bool:
    return path.endswith("/cancel") or path.endswith("/stop")


def _classify_mutation(
    method: str,
    path: str,
    *,
    tab: str,
    required_any: tuple[str, ...],
    launch: tuple[str, ...],
    mutation_label: str,
    launch_label: str,
    exact_launch_paths: tuple[str, ...] = (),
) -> RoutePolicy:
    if method not in _MUTATING_METHODS:
        return RoutePolicy(required_any=required_any, tab=tab, kind="read")
    if _is_cancel_or_stop(path):
        return RoutePolicy(required_any=required_any, tab=tab, kind="mutation", action=f"Отмена · {mutation_label}")
    if method == "POST" and (
        path in exact_launch_paths or any(path.endswith(suffix) for suffix in launch)
    ):
        return RoutePolicy(required_any=required_any, tab=tab, kind="launch", action=launch_label)
    return RoutePolicy(required_any=required_any, tab=tab, kind="mutation", action=mutation_label)


def classify_request(method: str, raw_uri: str) -> RoutePolicy:
    """Resolve ACL requirements and activity category for any gateway or direct API call."""
    m = (method or "GET").upper()
    path = _normalize_path(raw_uri)

    if (
        path == "/health"
        or path == "/api/auth"
        or path.startswith("/api/auth/")
        or path == "/files"
        or path.startswith("/files/")
        or path == "/api/shared"
        or path.startswith("/api/shared/")
        or path == "/api/webhooks/loki"
        or path.startswith("/api/remake/public/")
        or path == "/api/v1/remake"
        or path.startswith("/api/v1/remake/")
    ):
        return RoutePolicy(kind="ignore")

    if path == "/api/remake" or path.startswith("/api/remake/"):
        return RoutePolicy(admin_only=True, tab="remake", kind="ignore")

    if (
        path == "/api/admin"
        or path.startswith("/api/admin/")
        or path == "/api/limits"
        or path.startswith("/api/limits/")
        or path == "/api/accounts"
        or path.startswith("/api/accounts/")
    ):
        return RoutePolicy(admin_only=True, kind="ignore")

    if path == "/api/uploads" or path.startswith("/api/uploads/"):
        return RoutePolicy(kind="ignore")

    if path.startswith("/api/reels/queue/limits") and m in _MUTATING_METHODS:
        # сколько роликов сервер ведёт сразу — настройка сервера, не клиента
        return RoutePolicy(admin_only=True, tab="videos", kind="mutation", action="Очередь роликов")

    if path == "/api/reels" or path.startswith("/api/reels/"):
        if m == "POST" and path == "/api/reels":
            # дневной лимит «Видео с нуля» — число новых видео; «Продолжить», дорожки и названия его не тратят
            return RoutePolicy(required_any=("videos",), tab="videos", kind="launch", action="Новый ролик")
        return RoutePolicy(
            required_any=("videos",),
            tab="videos",
            kind="mutation" if m in _MUTATING_METHODS else "read",
            action="Управление роликами" if m in _MUTATING_METHODS else None,
        )

    if path == "/api/youtube" or path.startswith("/api/youtube/"):
        # выкладка — на каналы команды через профили Octo (с адресами прокси): только админам
        policy = _classify_mutation(
            m,
            path,
            tab="videos",
            required_any=("videos",),
            launch=("/retry", "/run", "/start"),
            exact_launch_paths=("/api/youtube/uploads",),
            launch_label="Выкладка YouTube",
            mutation_label="Настройка YouTube",
        )
        return RoutePolicy(admin_only=True, required_any=policy.required_any, tab=policy.tab, kind=policy.kind,
                           action=policy.action)

    if path == "/api/scenario/analytics" or path.startswith("/api/scenario/analytics/"):
        return _classify_mutation(
            m,
            path,
            tab="analytics",
            required_any=("analytics",),
            launch=("/retry", "/run", "/start"),
            exact_launch_paths=("/api/scenario/analytics",),
            launch_label="Аналитика канала",
            mutation_label="Аналитика",
        )

    if path == "/api/scenario/projects" or path.startswith("/api/scenario/projects/") or path.startswith("/api/scenario/files"):
        if m == "POST" and path.startswith("/api/scenario/projects") and not _is_cancel_or_stop(path):
            action = "Генерация сценария" if path == "/api/scenario/projects" else "Запуск шага сценария"
            return RoutePolicy(required_any=("script",), tab="script", kind="launch", action=action)
        return RoutePolicy(
            required_any=("script",),
            tab="script",
            kind="mutation" if m in _MUTATING_METHODS else "read",
            action="Сценарий" if m in _MUTATING_METHODS else None,
        )

    if path == "/api/scenario" or path.startswith("/api/scenario/"):
        # ниши и настройки «Сценария» нужны и мастеру «Нового ролика» (шаги «Ниша» и «Сценарий»)
        return RoutePolicy(
            required_any=("script", "analytics", "videos"),
            tab="script",
            kind="mutation" if m in _MUTATING_METHODS else "read",
            action="Ниши сценариев" if m in _MUTATING_METHODS else None,
        )

    if path == "/api/prompts" or path.startswith("/api/prompts/"):
        return _classify_mutation(
            m,
            path,
            tab="prompts",
            required_any=("prompts",),
            launch=("/run", "/retry", "/start", "/generate"),
            exact_launch_paths=("/api/prompts/projects", "/api/prompts/runs", "/api/prompts/generate"),
            launch_label="Генерация промптов",
            mutation_label="Промпты",
        )

    if _under(path, VOICE_FOR_REELS) and not (path.startswith("/api/voice/voices") and m in _MUTATING_METHODS):
        # шаг «Озвучка» мастера «Нового ролика»: профили (и их правка), голоса с образцами, языки, модели;
        # добавлять голоса в библиотеку и запускать озвучку — только с вкладкой «Озвучка»
        return _classify_mutation(
            m,
            path,
            tab="voice",
            required_any=("voice", "videos"),
            launch=(),
            launch_label="Озвучка",
            mutation_label="Профиль озвучки",
        )

    if path == "/api/voice" or path.startswith("/api/voice/"):
        return _classify_mutation(
            m,
            path,
            tab="voice",
            required_any=("voice",),
            launch=("/retry", "/run", "/start"),
            exact_launch_paths=("/api/voice/jobs",),
            launch_label="Озвучка",
            mutation_label="Настройка озвучки",
        )

    if path == "/api/footage/options" and m not in _MUTATING_METHODS:
        # «Видео и исторические кадры» мастера «Нового ролика» — «Оживление картинок» из настроек «Поиска видео»
        return RoutePolicy(required_any=("footage", "videos"), tab="footage", kind="read")

    if path == "/api/footage" or path.startswith("/api/footage/"):
        return _classify_mutation(
            m,
            path,
            tab="footage",
            required_any=("footage",),
            launch=("/retry", "/run", "/start", "/resume", "/search", "/render"),
            exact_launch_paths=("/api/footage/projects",),
            launch_label="Поиск видео",
            mutation_label="Футажи",
        )

    if (
        path == "/api/infographics"
        or path.startswith("/api/infographics/")
        or path == "/api/montage/infographics"
        or path.startswith("/api/montage/infographics/")
    ):
        # «Инфографика» fl-montage живёт рядом с «Монтажом своих файлов» — её открывает и «Монтаж», запуски и дневной
        # лимит — по вкладке «edit» (09.12, Данил: лимит «Монтажа» должен считать и инфографику); карточки fl-api
        # (вкладка «Карточки», до 09.12 «Графика») — только своя вкладка
        montage = path == "/api/montage/infographics" or path.startswith("/api/montage/infographics/")
        return _classify_mutation(
            m,
            path,
            tab="edit" if montage else "graphics",
            required_any=("graphics", "edit") if montage else ("graphics",),
            launch=("/retry", "/run", "/start", "/render"),
            exact_launch_paths=("/api/infographics/runs", "/api/montage/infographics"),
            launch_label="Инфографика" if montage else "Карточки",
            mutation_label="Инфографика" if montage else "Карточки",
        )

    if path == "/api/montage/edits" or path.startswith("/api/montage/edits/"):
        # куски загрузки частями (08.12: по 90 МиБ — 2 ГБ это 23 запроса), список и сообщения буфера на Linux — не
        # действия пользователя: в «Мониторинг» не идут; запуск — POST /api/montage/edits или …/relay/start
        if "/uploads" in path or path.endswith(("/relay/list", "/relay/report", "/relay/status")):
            return RoutePolicy(required_any=("edit",), tab="edit", kind="read")
        return _classify_mutation(
            m,
            path,
            tab="edit",
            required_any=("edit",),
            launch=("/retry", "/run", "/start", "/render", "/brush"),
            exact_launch_paths=("/api/montage/edits", "/api/montage/edits/brush"),
            launch_label="Монтаж видео",
            mutation_label="Монтаж",
        )

    if path == "/api/montage/options" and m not in _MUTATING_METHODS:
        # стили и палитры инфографики — шаги «Раскадровка» и «Монтаж» мастера «Нового ролика»
        return RoutePolicy(required_any=("edit", "graphics", "videos"), tab="edit", kind="read")

    if path == "/api/montage" or path.startswith("/api/montage/"):
        return RoutePolicy(
            required_any=("edit", "graphics"),
            tab="edit",
            kind="mutation" if m in _MUTATING_METHODS else "read",
            action="Монтаж" if m in _MUTATING_METHODS else None,
        )

    if path == "/api/jobs" or path.startswith("/api/jobs/") or path.startswith("/api/rows") or path == "/api/events":
        return _classify_mutation(
            m,
            path,
            tab="generations",
            required_any=("generations",),
            launch=("/retry",),
            exact_launch_paths=("/api/jobs",),
            launch_label="Генерация Flow",
            mutation_label="Управление генерацией",
        )

    if path == "/api/avatars" or path.startswith("/api/avatars/"):
        if m not in _MUTATING_METHODS:
            return RoutePolicy(
                required_any=("avatars", "generations", "prompts", "videos"),  # «Ведущий» мастера «Нового ролика»
                tab="avatars",
                kind="read",
            )
        # «Новый аватар» прямо в шаге «Ведущий» мастера «Нового ролика» — аватары у каждого пользователя свои
        if m == "POST" and (
            path in ("/api/avatars/generate", "/api/avatars/analyze-reference") or path.endswith("/angles")
        ):
            return RoutePolicy(
                required_any=("avatars", "videos"),
                tab="avatars",
                kind="launch",
                action="Генерация аватара",
            )
        return RoutePolicy(required_any=("avatars", "videos"), tab="avatars", kind="mutation", action="Аватар")

    if path == "/api/projects" or path.startswith("/api/projects/"):
        # проекты («ролики» в меню слева) фильтруют и «Ролики», и «Монтаж»
        return RoutePolicy(
            required_any=("generations", "prompts", "graphics", "avatars", "library", "videos", "edit"),
            tab="generations",
            kind="mutation" if m in _MUTATING_METHODS else "read",
            action="Проекты" if m in _MUTATING_METHODS else None,
        )

    if path == "/api/library" or path.startswith("/api/library/"):
        return RoutePolicy(
            required_any=("library",),
            tab="library",
            kind="mutation" if m in _MUTATING_METHODS else "read",
            action="Библиотека" if m in _MUTATING_METHODS else None,
        )

    if path == "/api/mcp" or path.startswith("/api/mcp/"):
        return RoutePolicy(
            required_any=("docs",),
            tab="docs",
            kind="mutation" if m in _MUTATING_METHODS else "read",
            action="Запрос MCP" if m in _MUTATING_METHODS else None,
        )

    return RoutePolicy(kind="ignore")


def check_tab_access(user: UserRecord, policy: RoutePolicy) -> tuple[bool, str | None]:
    """Return `(allowed, russian_error_message)` for `user` accessing `policy`."""
    if user.role == "admin":
        return True, None
    if policy.admin_only:
        return False, "Доступ только для администратора"
    if not policy.required_any:
        return True, None
    allowed = parse_allowed_tabs(user.allowed_tabs_json)
    if allowed is None:
        return True, None
    allowed_set = set(allowed)
    if any(tab in allowed_set for tab in policy.required_any):
        return True, None
    primary = TAB_BY_ID.get(policy.required_any[0])
    label = primary.label if primary else policy.required_any[0]
    return False, f"Нет доступа к разделу «{label}»"
