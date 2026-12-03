"""MCP tools for Reels («Ролики», fl-reel), Montage & Infographics (fl-montage), and YouTube publishing (auto-youtube)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Literal

from mcp.server.mcpserver import Context, MCPServer
from mcp.types import ToolAnnotations

from src.mcp.client import FlPlatformClient, PlatformAPIError, extract_caller_headers

READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True)
CREATE_ACTION = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False)
SAFE_MUTATE = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True)


def _ctx_headers(ctx: Context | None):
    return extract_caller_headers(ctx)


def _compact_list(items: list[dict[str, Any]], fields: tuple[str, ...], status: str | None, limit: int) -> dict[str, Any]:
    filtered = [it for it in items if not status or it.get("status") == status]
    capped = filtered[: min(max(limit, 1), 200)]
    return {
        "total": len(filtered),
        "count": len(capped),
        "items": [{k: it.get(k) for k in fields if k in it} for it in capped],
    }


async def _control_montage_item(
    client: FlPlatformClient,
    kind: Literal["infographics", "edits"],
    jid: str,
    action: Literal["stop", "resume", "rerender", "rename", "delete"],
    *,
    again: bool = False,
    changes: dict[str, Any] | None = None,
    title: str | None = None,
    caller_headers=None,
) -> dict[str, Any]:
    base = f"/api/montage/{kind}/{jid}"
    if action == "delete":
        return await client.request("DELETE", base, caller_headers=caller_headers)
    if action == "stop":
        return await client.request("POST", f"{base}/stop", json_body={}, caller_headers=caller_headers)
    if action == "resume":
        return await client.request("POST", f"{base}/resume", json_body={"again": again}, caller_headers=caller_headers)
    if action == "rerender":
        return await client.request("POST", f"{base}/rerender", json_body={"changes": changes or {}}, caller_headers=caller_headers)
    if title is None:
        raise ValueError("`title` is required when `action='rename'`.")
    return await client.request("PATCH", base, json_body={"title": title}, caller_headers=caller_headers)


def register_studio_tools(mcp: MCPServer, client: FlPlatformClient) -> None:
    """Register `fl-reel`, `fl-montage`, and `auto-youtube` MCP tools on `mcp`."""

    # ------------------------------------------------------------------ fl-reel («Ролики», :8050)

    @mcp.tool(title="Get Reels Overview & Options", annotations=READ_ONLY)
    async def get_reels_overview(ctx: Context | None = None) -> dict[str, Any]:
        """Fetch live queue summary, categories/styles/engines/palettes options, and available «Озвучка» voice sources from `fl-reel`."""
        headers = _ctx_headers(ctx)
        queue, options, voice_sources = await asyncio.gather(
            client.request("GET", "/api/reels/queue", caller_headers=headers),
            client.request("GET", "/api/reels/options", caller_headers=headers),
            client.request("GET", "/api/reels/voice-sources", caller_headers=headers),
        )
        return {"queue": queue, "options": options, "voice_sources": voice_sources}

    @mcp.tool(title="List Reels", annotations=READ_ONLY)
    async def list_reels(
        project_id: str | None = None,
        status: str | None = None,
        limit: int = 30,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """List full-cycle video reels («Ролики») with stage, status, format, and retention flags."""
        items: list[dict[str, Any]] = await client.request(
            "GET",
            "/api/reels",
            params={"project_id": project_id or ""},
            caller_headers=_ctx_headers(ctx),
        )
        return _compact_list(
            items,
            ("id", "title", "status", "stage", "format", "progress", "updated", "project_id", "files_removed", "work_removed"),
            status,
            limit,
        )

    @mcp.tool(title="Get Reel Details", annotations=READ_ONLY)
    async def get_reel_details(
        reel_id: str,
        include_storyboard: bool = False,
        include_tracks: bool = False,
        include_youtube: bool = False,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Inspect a `fl-reel` job (materials, result links/status, optional storyboard, YouTube language tracks, and localized YouTube metadata)."""
        headers = _ctx_headers(ctx)
        reel = await client.request("GET", f"/api/reels/{reel_id}", caller_headers=headers)
        out: dict[str, Any] = {"reel": reel}
        tasks: list[tuple[str, Any]] = []
        if include_storyboard:
            tasks.append(("storyboard", client.request("GET", f"/api/reels/{reel_id}/storyboard", caller_headers=headers)))
        if include_tracks:
            tasks.append(("tracks", client.request("GET", f"/api/reels/{reel_id}/tracks", caller_headers=headers)))
        if include_youtube:
            tasks.append(("youtube", client.request("GET", f"/api/reels/{reel_id}/youtube", caller_headers=headers)))
        if tasks:
            results = await asyncio.gather(*(coro for _, coro in tasks), return_exceptions=True)
            for (key, _), res in zip(tasks, results, strict=True):
                out[key] = {"error": str(res)} if isinstance(res, BaseException) else res
        return out

    @mcp.tool(title="Create Full-Cycle Reel", annotations=CREATE_ACTION)
    async def create_reel(
        title: str,
        source: Literal["voice", "file"] = "voice",
        voice_job: int | None = None,
        script_path: str | None = None,
        script_text: str | None = None,
        project_id: str | None = None,
        shares: dict[str, float] | None = None,
        intro_shares: dict[str, float] | None = None,
        format: Literal["16:9", "9:16"] | None = None,
        quality: str | None = None,
        montage: str | None = None,
        music: str | None = None,
        ai_mode: str | None = None,
        engine: str | None = None,
        model: str | None = None,
        notes: str | None = None,
        extra_options: dict[str, Any] | None = None,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Launch a full-cycle reel («Ролики») from a `voice_job` ID or a script file/text (`.docx`/`.txt`/`.md`)."""
        body: dict[str, Any] = {
            **(extra_options or {}),
            "title": title,
            "source": source,
        }
        for key, val in (
            ("voice_job", voice_job),
            ("project_id", project_id),
            ("shares", shares),
            ("intro_shares", intro_shares),
            ("format", format),
            ("quality", quality),
            ("montage", montage),
            ("music", music),
            ("ai_mode", ai_mode),
            ("engine", engine),
            ("model", model),
            ("notes", notes),
        ):
            if val is not None:
                body[key] = val

        files = None
        if source == "file":
            if bool(script_path) == bool(script_text):
                raise ValueError("When `source='file'`, provide exactly one of `script_path` or `script_text`.")
            if script_path:
                p = Path(script_path).expanduser().resolve()
                if not p.is_file():
                    raise ValueError(f"Script file not found: {p}")
                files = {"script": (p.name, await asyncio.to_thread(p.read_bytes))}
            else:
                assert script_text is not None
                files = {"script": (f"{title.strip() or 'script'}.txt", script_text.encode("utf-8"))}

        return await client.request(
            "POST",
            "/api/reels",
            data={"data": json.dumps(body, ensure_ascii=False)},
            files=files,
            caller_headers=_ctx_headers(ctx),
        )

    @mcp.tool(title="Control Reel", annotations=SAFE_MUTATE)
    async def control_reel(
        reel_id: str,
        action: Literal["stop", "resume", "rename", "delete"],
        again: bool = False,
        title: str | None = None,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Stop, resume (`again=True` builds a new storyboard), rename (`title`), or delete a reel (and its R2 objects)."""
        headers = _ctx_headers(ctx)
        if action == "delete":
            return await client.request("DELETE", f"/api/reels/{reel_id}", caller_headers=headers)
        if action == "stop":
            return await client.request("POST", f"/api/reels/{reel_id}/stop", json_body={}, caller_headers=headers)
        if action == "resume":
            return await client.request("POST", f"/api/reels/{reel_id}/resume", json_body={"again": again}, caller_headers=headers)
        if title is None:
            raise ValueError("`title` is required when `action='rename'`.")
        return await client.request("PATCH", f"/api/reels/{reel_id}", json_body={"title": title}, caller_headers=headers)

    @mcp.tool(title="Update Reel Category Shares", annotations=SAFE_MUTATE)
    async def update_reel_shares(
        reel_id: str,
        shares: dict[str, float],
        intro_shares: dict[str, float] | None = None,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Update category share weights on a reel (finished storyboards re-allocate immediately without re-running the LLM)."""
        body: dict[str, Any] = {"shares": shares}
        if intro_shares is not None:
            body["intro_shares"] = intro_shares
        return await client.request("PUT", f"/api/reels/{reel_id}/shares", json_body=body, caller_headers=_ctx_headers(ctx))

    @mcp.tool(title="Build Reel Tracks or YouTube Metadata", annotations=CREATE_ACTION)
    async def manage_reel_outputs(
        reel_id: str,
        action: Literal["build_tracks", "generate_youtube"],
        youtube_title: str | None = None,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Trigger building per-language YouTube MP3 tracks or generating localized YouTube titles/descriptions for a reel."""
        headers = _ctx_headers(ctx)
        if action == "build_tracks":
            return await client.request("POST", f"/api/reels/{reel_id}/tracks", json_body={}, caller_headers=headers)
        body = {"title": youtube_title} if youtube_title is not None else {}
        return await client.request("POST", f"/api/reels/{reel_id}/youtube", json_body=body, caller_headers=headers)

    @mcp.tool(title="Set Reels Queue Concurrency", annotations=SAFE_MUTATE)
    async def set_reels_queue_limits(
        parallel: int = 0,
        auto: bool = False,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Set `fl-reel` worker concurrency (`parallel` e.g. 1, 2, 3, 5 or `auto=True`)."""
        return await client.request(
            "PUT",
            "/api/reels/queue/limits",
            json_body={"parallel": parallel, "auto": auto},
            caller_headers=_ctx_headers(ctx),
        )

    @mcp.tool(title="Search Epidemic Sound Audio", annotations=READ_ONLY)
    async def search_epidemic_audio(
        query: str | None = None,
        kind: Literal["music", "sfx"] = "music",
        limit: int = 10,
        vocals: bool = False,
        check_status: bool = False,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Search Epidemic Sound music tracks or SFX (with preview URLs) or check Epidemic MCP key status (`check_status=True`)."""
        headers = _ctx_headers(ctx)
        if check_status or not (query and query.strip()):
            return await client.request(
                "GET",
                "/api/reels/epidemic/status",
                params={"check": "true" if check_status else "false"},
                caller_headers=headers,
            )
        return await client.request(
            "GET",
            "/api/reels/epidemic/search",
            params={
                "q": query.strip(),
                "kind": kind,
                "limit": min(max(limit, 1), 50),
                "vocals": str(vocals).lower(),
            },
            caller_headers=headers,
        )

    # ------------------------------------------------------------------ fl-montage («Монтаж» и «Инфографика», :8060)

    @mcp.tool(title="Get Montage Options & Queue", annotations=READ_ONLY)
    async def get_montage_options(ctx: Context | None = None) -> dict[str, Any]:
        """Fetch infographic types/styles/palettes, montage styles/formats/qualities, and current `fl-montage` queue state."""
        headers = _ctx_headers(ctx)
        options, queue = await asyncio.gather(
            client.request("GET", "/api/montage/options", caller_headers=headers),
            client.request("GET", "/api/montage/queue", caller_headers=headers),
        )
        return {"options": options, "queue": queue}

    @mcp.tool(title="List Montage Infographics", annotations=READ_ONLY)
    async def list_montage_infographics(
        project_id: str | None = None,
        status: str | None = None,
        limit: int = 30,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """List `fl-montage` infographic jobs (lightweight summary with type, style, palette, status, and retention flags)."""
        items: list[dict[str, Any]] = await client.request(
            "GET",
            "/api/montage/infographics",
            params={"project_id": project_id or "", "light": "true"},
            caller_headers=_ctx_headers(ctx),
        )
        return _compact_list(
            items,
            ("id", "title", "status", "type", "style", "palette", "format", "quality", "updated", "project_id", "local_removed", "files_removed"),
            status,
            limit,
        )

    @mcp.tool(title="Get Montage Infographic Details", annotations=READ_ONLY)
    async def get_montage_infographic(job_id: str, ctx: Context | None = None) -> dict[str, Any]:
        """Get full details, rendered item files (with R2 sync status), and specs for a `fl-montage` infographic job."""
        return await client.request("GET", f"/api/montage/infographics/{job_id}", caller_headers=_ctx_headers(ctx))

    @mcp.tool(title="Create Montage Infographic Job", annotations=CREATE_ACTION)
    async def create_montage_infographic(
        title: str | None = None,
        text: str | None = None,
        file_path: str | None = None,
        orders: list[dict[str, Any]] | None = None,
        project_id: str | None = None,
        type: str | None = None,
        kind: str | None = None,
        format: Literal["16:9", "9:16"] | None = None,
        quality: str | None = None,
        style: str | None = None,
        palette: str | None = None,
        duration: float | None = None,
        alpha: bool | None = None,
        language: str | None = None,
        model: str | None = None,
        max_items: int | None = None,
        notes: str | None = None,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Create a `fl-montage` infographic job from `text`, a `.docx`/`.txt`/`.md` `file_path`, or explicit `orders`."""
        body: dict[str, Any] = {}
        for k, v in (
            ("title", title),
            ("text", text),
            ("orders", orders),
            ("project_id", project_id),
            ("type", type),
            ("kind", kind),
            ("format", format),
            ("quality", quality),
            ("style", style),
            ("palette", palette),
            ("duration", duration),
            ("alpha", alpha),
            ("language", language),
            ("model", model),
            ("max_items", max_items),
            ("notes", notes),
        ):
            if v is not None:
                body[k] = v

        headers = _ctx_headers(ctx)
        if file_path:
            p = Path(file_path).expanduser().resolve()
            if not p.is_file():
                raise ValueError(f"Infographics source file not found: {p}")
            return await client.request(
                "POST",
                "/api/montage/infographics",
                data={"data": json.dumps(body, ensure_ascii=False)},
                files={"file": (p.name, await asyncio.to_thread(p.read_bytes))},
                caller_headers=headers,
            )
        return await client.request("POST", "/api/montage/infographics", json_body=body, caller_headers=headers)

    @mcp.tool(title="Control Montage Infographic Job", annotations=SAFE_MUTATE)
    async def control_montage_infographic(
        job_id: str,
        action: Literal["stop", "resume", "rerender", "rename", "delete"],
        again: bool = False,
        changes: dict[str, Any] | None = None,
        title: str | None = None,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Stop, resume, rerender (`changes` e.g. style/palette/format/quality), rename, or delete a `fl-montage` infographic job."""
        return await _control_montage_item(
            client,
            "infographics",
            job_id,
            action,
            again=again,
            changes=changes,
            title=title,
            caller_headers=_ctx_headers(ctx),
        )

    @mcp.tool(title="List Montage Edits", annotations=READ_ONLY)
    async def list_montage_edits(
        project_id: str | None = None,
        status: str | None = None,
        limit: int = 30,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """List «Монтаж» description-based video edit jobs (`/api/montage/edits`)."""
        items: list[dict[str, Any]] = await client.request(
            "GET",
            "/api/montage/edits",
            params={"project_id": project_id or ""},
            caller_headers=_ctx_headers(ctx),
        )
        return _compact_list(
            items,
            ("id", "title", "status", "stage", "settings", "progress", "updated", "project_id", "local_removed", "files_removed"),
            status,
            limit,
        )

    @mcp.tool(title="Get Montage Edit Details", annotations=READ_ONLY)
    async def get_montage_edit(job_id: str, ctx: Context | None = None) -> dict[str, Any]:
        """Get plan, media thumbnails, music selection, and output video/DaVinci project files for a montage edit job."""
        return await client.request("GET", f"/api/montage/edits/{job_id}", caller_headers=_ctx_headers(ctx))

    @mcp.tool(title="Create Montage Edit Job", annotations=CREATE_ACTION)
    async def create_montage_edit(
        description: str,
        media_paths: list[str],
        title: str | None = None,
        project_id: str | None = None,
        voice_path: str | None = None,
        music_path: str | None = None,
        format: Literal["9:16", "16:9"] | None = None,
        quality: str | None = None,
        duration: float | None = None,
        style: str | None = None,
        music: str | None = None,
        model: str | None = None,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Upload local media clips/images (plus optional `voice_path` and `music_path`) and launch a «Монтаж» edit job."""
        if not media_paths:
            raise ValueError("`media_paths` must contain at least one video or image file.")
        body: dict[str, Any] = {"description": description}
        for k, v in (
            ("title", title),
            ("project_id", project_id),
            ("format", format),
            ("quality", quality),
            ("duration", duration),
            ("style", style),
            ("music", music),
            ("model", model),
        ):
            if v is not None:
                body[k] = v

        files: list[tuple[str, tuple[str, bytes]]] = []
        for raw_path in media_paths:
            p = Path(raw_path).expanduser().resolve()
            if not p.is_file():
                raise ValueError(f"Media file not found: {p}")
            files.append(("media", (p.name, await asyncio.to_thread(p.read_bytes))))
        if voice_path:
            vp = Path(voice_path).expanduser().resolve()
            if not vp.is_file():
                raise ValueError(f"Voice file not found: {vp}")
            files.append(("voice", (vp.name, await asyncio.to_thread(vp.read_bytes))))
        if music_path:
            mp = Path(music_path).expanduser().resolve()
            if not mp.is_file():
                raise ValueError(f"Music file not found: {mp}")
            files.append(("music", (mp.name, await asyncio.to_thread(mp.read_bytes))))

        return await client.request(
            "POST",
            "/api/montage/edits",
            data={"data": json.dumps(body, ensure_ascii=False)},
            files=files,
            caller_headers=_ctx_headers(ctx),
            timeout=120.0,
        )

    @mcp.tool(title="Control Montage Edit Job", annotations=SAFE_MUTATE)
    async def control_montage_edit(
        job_id: str,
        action: Literal["stop", "resume", "rerender", "rename", "delete"],
        again: bool = False,
        changes: dict[str, Any] | None = None,
        title: str | None = None,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Stop, resume, rerender (`changes` e.g. style/format/quality/duration), rename, or delete a montage edit job."""
        return await _control_montage_item(
            client,
            "edits",
            job_id,
            action,
            again=again,
            changes=changes,
            title=title,
            caller_headers=_ctx_headers(ctx),
        )

    # ------------------------------------------------------------------ auto-youtube (YouTube Publishing, :8080, admin only)

    @mcp.tool(title="Get YouTube Auto-Publish Overview", annotations=READ_ONLY)
    async def get_youtube_overview(ctx: Context | None = None) -> dict[str, Any]:
        """Inspect `auto-youtube` health, worker concurrency queue, and configured YouTube channels (admin only)."""
        headers = _ctx_headers(ctx)
        health, queue, channels = await asyncio.gather(
            client.request("GET", "/api/youtube/health", caller_headers=headers),
            client.request("GET", "/api/youtube/queue", caller_headers=headers),
            client.request("GET", "/api/youtube/channels", caller_headers=headers),
        )
        return {"health": health, "queue": queue, "channels": channels}

    @mcp.tool(title="List Octo Browser Profiles for YouTube", annotations=READ_ONLY)
    async def list_youtube_octo_profiles(
        search: str = "",
        tag: str | None = None,
        ctx: Context | None = None,
    ) -> list[dict[str, Any]]:
        """List available Octo Browser profiles suitable for linking YouTube channels (excluding `fl-api` profiles; admin only)."""
        return await client.request(
            "GET",
            "/api/youtube/octo/profiles",
            params={"search": search, "tag": tag},
            caller_headers=_ctx_headers(ctx),
        )

    @mcp.tool(title="Create, Update, or Delete YouTube Channel", annotations=SAFE_MUTATE)
    async def manage_youtube_channel(
        action: Literal["create", "update", "delete"],
        channel_id: str | None = None,
        title: str | None = None,
        octo_uuid: str | None = None,
        octo_title: str | None = None,
        proxy_label: str | None = None,
        metered_proxy: bool | None = None,
        octo_password: str | None = None,
        playlist: str | None = None,
        publish_time: str | None = None,
        monetization: Literal["auto", "on", "off"] | None = None,
        end_screen: bool | None = None,
        enabled: bool | None = None,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Manage `auto-youtube` channels linked to Octo Browser profiles (admin only)."""
        headers = _ctx_headers(ctx)
        if action == "delete":
            if not channel_id:
                raise ValueError("`channel_id` is required when `action='delete'`.")
            return await client.request("DELETE", f"/api/youtube/channels/{channel_id}", caller_headers=headers)

        body: dict[str, Any] = {}
        for k, v in (
            ("title", title),
            ("octo_uuid", octo_uuid),
            ("octo_title", octo_title),
            ("proxy_label", proxy_label),
            ("metered_proxy", metered_proxy),
            ("octo_password", octo_password),
            ("playlist", playlist),
            ("publish_time", publish_time),
            ("monetization", monetization),
            ("end_screen", end_screen),
            ("enabled", enabled),
        ):
            if v is not None:
                body[k] = v

        if action == "create":
            if not title or not octo_uuid:
                raise ValueError("`title` and `octo_uuid` are required when `action='create'`.")
            return await client.request("POST", "/api/youtube/channels", json_body=body, caller_headers=headers)

        if not channel_id:
            raise ValueError("`channel_id` is required when `action='update'`.")
        body.pop("octo_uuid", None)
        return await client.request("PATCH", f"/api/youtube/channels/{channel_id}", json_body=body, caller_headers=headers)

    @mcp.tool(title="List YouTube Uploads", annotations=READ_ONLY)
    async def list_youtube_uploads(
        reel_id: str | None = None,
        status: str | None = None,
        limit: int = 30,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """List scheduled, active, and completed YouTube Studio upload jobs (admin only)."""
        items: list[dict[str, Any]] = await client.request(
            "GET",
            "/api/youtube/uploads",
            params={"reel_id": reel_id},
            caller_headers=_ctx_headers(ctx),
        )
        filtered = [u for u in items if not status or u.get("status") == status]
        capped = filtered[: min(max(limit, 1), 200)]
        return {"total": len(filtered), "count": len(capped), "uploads": capped}

    @mcp.tool(title="Schedule YouTube Upload", annotations=CREATE_ACTION)
    async def schedule_youtube_upload(
        reel_id: str,
        channel_id: str,
        schedule_date: str,
        schedule_time: str | None = None,
        playlist: str | None = None,
        monetization: Literal["auto", "on", "off"] | None = None,
        end_screen: bool | None = None,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Schedule publishing a finished `fl-reel` video (with multilingual audio tracks & metadata) to a YouTube channel (`schedule_date`: `YYYY-MM-DD`; admin only)."""
        body: dict[str, Any] = {
            "reel_id": reel_id,
            "channel_id": channel_id,
            "schedule_date": schedule_date,
        }
        for k, v in (
            ("schedule_time", schedule_time),
            ("playlist", playlist),
            ("monetization", monetization),
            ("end_screen", end_screen),
        ):
            if v is not None:
                body[k] = v
        return await client.request("POST", "/api/youtube/uploads", json_body=body, caller_headers=_ctx_headers(ctx))

    @mcp.tool(title="Control YouTube Upload", annotations=SAFE_MUTATE)
    async def control_youtube_upload(
        upload_id: str,
        action: Literal["stop", "retry", "delete"],
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Stop a running YouTube upload, retry an errored/stopped upload, or delete an upload record (admin only)."""
        headers = _ctx_headers(ctx)
        if action == "delete":
            return await client.request("DELETE", f"/api/youtube/uploads/{upload_id}", caller_headers=headers)
        return await client.request("POST", f"/api/youtube/uploads/{upload_id}/{action}", json_body={}, caller_headers=headers)

    @mcp.tool(title="Set YouTube Queue Concurrency", annotations=SAFE_MUTATE)
    async def set_youtube_queue_limits(parallel: int, ctx: Context | None = None) -> dict[str, Any]:
        """Set max parallel Octo Browser uploads in `auto-youtube` (`1..5`; admin only)."""
        return await client.request(
            "PUT",
            "/api/youtube/queue/limits",
            json_body={"parallel": parallel},
            caller_headers=_ctx_headers(ctx),
        )
