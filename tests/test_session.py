import asyncio
from pathlib import Path

import httpx
import pytest

from src.accounts.account import AccountInfo
from src.core.errors import (
    ConsecutiveFailuresError,
    GenerationFilteredError,
    ImageQuotaError,
    RateLimitError,
    VideoModelRetiredError,
)
from src.core.settings import Settings
from src.dolphin import cooldowns
from src.engine import session as session_module
from src.engine.session import AccountSession
from src.flow.google_auth import sapisidhash_header
from src.flow.http import DEFAULT_GOOGLE_API_KEY, api_endpoint, api_headers
from src.flow.models import MediaInfo, VideoGenerationResponse


class FakeProducer:
    def __init__(self, settings, cdp_url=None, proxy_url=None, project_id=None) -> None:
        self.cdp_url = cdp_url
        self.on_authorization = None
        self.on_cookies = None
        self.failures = 0

    async def run(self) -> None:
        await asyncio.Event().wait()

    async def wait_for_cookies(self, timeout: float = 0) -> dict:
        return {"c": "1"}

    async def wait_for_project_id(self, timeout: float = 0) -> str:
        return "proj"

    async def wait_for_authorization(self, timeout: float = 0) -> str:
        return "Bearer t"

    async def wait_for_browser_headers(self, timeout: float = 0) -> dict:
        return {}

    async def get_token(self, action=None) -> str:
        return "tok"

    async def reauthenticate(self) -> str:
        return "Bearer t2"

    def report_failure(self) -> None:
        self.failures += 1

    def report_success(self) -> None:
        pass

    def pause(self, resume_in=None) -> None:
        pass

    def resume(self) -> None:
        pass


class FakeManager:
    def __init__(self, accounts: list[AccountInfo]) -> None:
        self.accounts = accounts
        self.idx = 0
        self.current_ws = None
        self.rotations = 0
        self.current_proxy_url = None
        self.current_proxy_key = "no-proxy"

    @property
    def count(self) -> int:
        return len(self.accounts)

    @property
    def current(self) -> AccountInfo:
        return self.accounts[self.idx]

    def start_current(self) -> str:
        self.current_ws = f"ws-{self.current.name}"
        return self.current_ws

    def rotate(self):
        self.rotations += 1
        self.idx = (self.idx + 1) % len(self.accounts)
        return self.current, self.start_current()

    def forget_browser(self) -> None:
        self.current_ws = None

    def mark_current_on_cooldown(self, max_seconds: float = 7200.0) -> float:
        return cooldowns.mark_cooldown(self.current.dolphin_id, self.current.name, max_seconds)

    def reset_cooldown(self, acc: AccountInfo) -> None:
        cooldowns.reset_cooldown(acc.dolphin_id)

    def pop_was_reset(self) -> bool:
        return False


def _error(status: int, reason: str = "") -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://aisandbox-pa.googleapis.com/v1/x")
    body = {"error": {"details": [{"reason": reason}]}} if reason else {}
    return httpx.HTTPStatusError("err", request=request, response=httpx.Response(status, json=body, request=request))


class FakeVideo:
    def __init__(self, errors: list[httpx.HTTPStatusError]) -> None:
        self.errors = list(errors)
        self.calls = 0

    async def generate(self, **kwargs) -> VideoGenerationResponse:
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return VideoGenerationResponse(media=[MediaInfo(media_id="m", project_id="proj", workflow_id="", status="")])


@pytest.fixture(autouse=True)
def no_waits(monkeypatch):
    monkeypatch.setattr(session_module, "RecaptchaTokenProducer", FakeProducer)
    monkeypatch.setattr(session_module, "DELAY_403", (0.0, 0.0))
    monkeypatch.setattr(session_module, "DELAY_403_REPEAT", (0.0, 0.0))
    monkeypatch.setattr(session_module, "DELAY_429_STEPS", (0.0, 0.0, 0.0))
    monkeypatch.setattr(session_module, "DELAY_USER_QUOTA_STEPS", (0.0, 0.0, 0.0))
    for registry in (
        cooldowns._COOLDOWNS,
        cooldowns._COOLDOWN_HITS,
        cooldowns._IMAGE_COOLDOWNS,
        cooldowns._IMAGE_COOLDOWN_HITS,
        cooldowns._MODEL_IMAGE_COOLDOWNS,
        cooldowns._MODEL_IMAGE_COOLDOWN_HITS,
    ):
        registry.clear()


def _accounts(tmp_path: Path, n: int) -> list[AccountInfo]:
    accounts = []
    for i in range(n):
        directory = tmp_path / f"account_{i}"
        directory.mkdir()
        accounts.append(AccountInfo(directory=directory, dolphin_id=f"d{i}"))
    return accounts


async def _session(tmp_path: Path, n: int, errors: list) -> tuple[AccountSession, FakeManager, FakeVideo]:
    manager = FakeManager(_accounts(tmp_path, n))
    session = AccountSession(Settings(_env_file=None), manager)
    video = FakeVideo(errors)
    session._video = video
    await session.ensure_started()
    return session, manager, video


async def test_403_backs_off_then_succeeds(tmp_path: Path):
    session, manager, video = await _session(tmp_path, 2, [_error(403), _error(403)])

    submitted = await session.submit_video(0, "p")

    assert submitted.media_id == "m" and video.calls == 3 and manager.rotations == 0
    await session.close()


async def test_third_403_rotates_to_next_account(tmp_path: Path):
    session, manager, _ = await _session(tmp_path, 2, [_error(403)] * 3)

    with pytest.raises(ConsecutiveFailuresError):
        await session.submit_video(0, "p")

    assert manager.rotations == 1 and session.name == "account_1"
    assert (tmp_path / "account_0" / "project_id.txt").read_text().strip() == "proj"
    await session.close()


async def test_second_403_rotation_on_same_proxy_cools_the_account_down(tmp_path: Path):
    session, manager, _ = await _session(tmp_path, 1, [_error(403)] * 6)

    for _ in range(2):
        with pytest.raises(ConsecutiveFailuresError):
            await session.submit_video(0, "p")

    assert session.on_cooldown and manager.rotations == 1
    with pytest.raises(RateLimitError):
        await session.submit_video(0, "p")
    await session.close()


async def test_400_is_a_permanent_skip(tmp_path: Path):
    session, _, _ = await _session(tmp_path, 1, [_error(400, "PUBLIC_ERROR_SOMETHING")])

    with pytest.raises(GenerationFilteredError):
        await session.submit_video(0, "p")
    await session.close()


async def test_retired_video_model_stops_the_job_instead_of_skipping(tmp_path: Path):
    # 11.12.2026: Omni 1.1 Flash answered 400 DEPRECATED_MODEL_KEY — all 480 rows were skipped one by one
    session, _, _ = await _session(tmp_path, 1, [_error(400, "DEPRECATED_MODEL_KEY")])

    with pytest.raises(VideoModelRetiredError) as err:
        await session.submit_video(0, "p")
    assert not isinstance(err.value, GenerationFilteredError)
    assert VideoModelRetiredError in session_module.FATAL_ERRORS
    await session.close()


async def test_image_quota_pauses_only_images(tmp_path: Path):
    session, manager, _ = await _session(tmp_path, 1, [])
    models_tried: list[str | None] = []

    class QuotaImage:
        async def generate(self, **kwargs):
            models_tried.append(kwargs.get("model_name"))
            raise _error(429, "PUBLIC_ERROR_PER_MODEL_DAILY_QUOTA_REACHED")

    session._image = QuotaImage()
    with pytest.raises(ImageQuotaError):
        await session.make_image(0, "p", tmp_path / "x.jpg")

    assert models_tried == ["BELUGA", "BELUGA_THINKING_MED"]
    assert not session.can_make_images() and session.can_make_videos() and manager.rotations == 0
    await session.close()


async def test_image_quota_falls_back_from_beluga_to_nano_banana_3(tmp_path: Path):
    session, manager, _ = await _session(tmp_path, 1, [])
    models_tried: list[str | None] = []

    class BelugaExhaustedImage:
        async def generate(self, **kwargs):
            model = kwargs.get("model_name")
            models_tried.append(model)
            if model == "BELUGA":
                raise _error(429, "PUBLIC_ERROR_PER_MODEL_DAILY_QUOTA_REACHED")
            return ["img-1"]

        async def download(self, media_id: str, cookies: dict, proxy_url=None) -> Path:
            p = tmp_path / f"{media_id}.jpg"
            p.write_bytes(b"jpg")
            return p

    session._image = BelugaExhaustedImage()
    out1 = await session.make_image(0, "p1", tmp_path / "1.jpg")
    out2 = await session.make_image(1, "p2", tmp_path / "2.jpg")

    assert out1.exists() and out2.exists()
    # First call hits BELUGA quota and switches to BELUGA_THINKING_MED; second call goes straight to BELUGA_THINKING_MED!
    assert models_tried == ["BELUGA", "BELUGA_THINKING_MED", "BELUGA_THINKING_MED"]
    assert session.can_make_images() and manager.rotations == 0
    await session.close()


async def test_video_user_quota_waits_without_proxy_penalty(tmp_path: Path):
    session, manager, video = await _session(
        tmp_path, 2, [_error(429, "PUBLIC_ERROR_USER_QUOTA_REACHED")] * 3
    )

    submitted = await session.submit_video(0, "p")

    assert submitted.media_id == "m"
    assert video.calls == 4 and manager.rotations == 0
    assert not session._proxy_failures
    await session.close()


async def test_401_signs_in_again_without_rotation(tmp_path: Path):
    session, manager, video = await _session(tmp_path, 2, [_error(401)])

    await session.submit_video(0, "p")

    assert video.calls == 2 and manager.rotations == 0
    await session.close()


def test_sapisidhash_headers_and_clients6_endpoint():
    cookies = {"SAPISID": "sap1", "__Secure-1PAPISID": "sap1p", "__Secure-3PAPISID": "sap3p"}
    auth = sapisidhash_header(cookies, "https://flow.google.com")
    assert auth is not None and auth.startswith("SAPISIDHASH ")

    headers = api_headers("https://flow.google.com", auth)
    assert headers["Authorization"] == auth
    assert headers["x-goog-api-key"] == DEFAULT_GOOGLE_API_KEY
    assert headers["x-goog-authuser"] == "0"

    rewritten = api_endpoint("https://aisandbox-pa.googleapis.com/v1/video:batchAsyncGenerateVideoText", auth)
    assert rewritten == "https://aisandbox-pa.clients6.google.com/v1/video:batchAsyncGenerateVideoText"


async def test_multi_reference_image_and_r2v_fallback(tmp_path: Path):
    session, _, _ = await _session(tmp_path, 1, [])
    refs = []
    for i in range(5):
        p = tmp_path / f"ref_{i}.jpg"
        p.write_bytes(f"img-{i}".encode())
        refs.append(p)

    captured_img_refs: list[list[str] | None] = []
    r2v_calls: list[tuple[str, list[str] | None, str]] = []

    class MultiRefImage:
        async def generate(self, **kwargs):
            captured_img_refs.append(kwargs.get("reference_media_ids"))
            return ["gen-scene"]

        async def download(self, media_id: str, cookies: dict, proxy_url=None) -> Path:
            out = tmp_path / f"{media_id}.jpg"
            out.write_bytes(b"scene")
            return out

    class MultiRefVideo:
        async def upload_image(self, image_path: Path, **kwargs) -> str:
            return f"up-{image_path.stem}"

        async def generate_from_image(self, *, media_id: str, extra_media_ids: list[str] | None = None, recaptcha_token: str = "", **kwargs):
            r2v_calls.append((media_id, extra_media_ids, recaptcha_token))
            if extra_media_ids:
                raise _error(400, "INVALID_ARGUMENT")
            return VideoGenerationResponse(media=[MediaInfo(media_id="v-ok", project_id="proj", workflow_id="", status="")])

    session._image = MultiRefImage()
    session._video = MultiRefVideo()
    scene = await session.make_image(0, "portrait", tmp_path / "scene.jpg", references=refs)
    # Capped at 4 imageInputs in Nano Banana
    assert captured_img_refs == [["up-ref_0", "up-ref_1", "up-ref_2", "up-ref_3"]]

    submitted = await session.submit_video(0, "walk forward", image=scene, extra_references=refs[:3])
    assert submitted.media_id == "v-ok"
    # First attempt passes 2 extra avatar anchors (total 3 referenceImages); on 400 falls back cleanly to single scene frame!
    assert len(r2v_calls) == 2
    assert r2v_calls[0][:2] == ("up-scene", ["up-ref_0", "up-ref_1"])
    assert r2v_calls[1][:2] == ("up-scene", None)
    await session.close()


async def test_short_duration_i2v_routes_to_start_frame_endpoint_and_portrait_aspect(tmp_path: Path):
    session, _, _ = await _session(tmp_path, 1, [])
    scene = tmp_path / "scene.jpg"
    scene.write_bytes(b"scene")
    ref = tmp_path / "avatar.jpg"
    ref.write_bytes(b"avatar")

    frame_calls: list[dict] = []
    r2v_calls: list[dict] = []

    class RoutingVideo:
        async def upload_image(self, image_path: Path, **kwargs) -> str:
            return f"up-{image_path.stem}"

        async def generate_from_frame(self, **kwargs):
            frame_calls.append(kwargs)
            return VideoGenerationResponse(media=[MediaInfo(media_id="v-4s", project_id="proj", workflow_id="", status="")])

        async def generate_from_image(self, **kwargs):
            r2v_calls.append(kwargs)
            return VideoGenerationResponse(media=[MediaInfo(media_id="v-8s", project_id="proj", workflow_id="", status="")])

    session._video = RoutingVideo()

    # 4s Veo 3.1 Lite uses start-frame endpoint (`generate_from_frame`) even when `image` + `extra_references` are passed
    sub_4s = await session.submit_video(
        0,
        "turn head",
        image=scene,
        model_key="veo_3_1_i2v_s_lite_4s_low_priority",
        extra_references=[ref],
        aspect_ratio="9:16",
    )
    assert sub_4s.media_id == "v-4s"
    assert len(frame_calls) == 1 and len(r2v_calls) == 0
    assert frame_calls[0]["model_key"] == "veo_3_1_i2v_s_lite_4s_low_priority"
    assert frame_calls[0]["aspect_ratio"] == "9:16"

    # Omni 1.2 Flash 4s (`macaron_cookie_r2v_4s`) natively supports referenceImages (`generate_from_image`)
    sub_flash = await session.submit_video(
        1,
        "smile",
        image=scene,
        model_key="macaron_cookie_r2v_4s",
        extra_references=[ref],
        aspect_ratio="16:9",
    )
    assert sub_flash.media_id == "v-8s"
    assert len(r2v_calls) == 1
    assert r2v_calls[0]["model_key"] == "macaron_cookie_r2v_4s"
    assert r2v_calls[0]["extra_media_ids"] == ["up-avatar"]
    await session.close()


async def test_start_and_end_frame_interpolation_and_cohort_fallback(tmp_path: Path):
    session, _, _ = await _session(tmp_path, 1, [])
    start_f = tmp_path / "start.jpg"
    start_f.write_bytes(b"start")
    end_f = tmp_path / "end.jpg"
    end_f.write_bytes(b"end")

    interp_calls: list[dict] = []

    class InterpVideo:
        async def upload_image(self, image_path: Path, **kwargs) -> str:
            return f"up-{image_path.stem}"

        async def generate_from_start_and_end_frames(self, **kwargs):
            interp_calls.append(dict(kwargs))
            mk = kwargs.get("model_key", "")
            # Simulate a cohort where `_low_priority` and `_4s` return 400 INVALID_ARGUMENT,
            # while base `veo_3_1_interpolation_lite` succeeds!
            if mk in ("veo_3_1_interpolation_lite_4s_low_priority", "veo_3_1_interpolation_lite_4s"):
                raise _error(400, "INVALID_ARGUMENT")
            return VideoGenerationResponse(media=[MediaInfo(media_id="v-interp", project_id="proj", workflow_id="", status="")])

    session._video = InterpVideo()

    sub1 = await session.submit_video(
        0,
        "180-degree camera orbit from back view to front view",
        image=start_f,
        end_image=end_f,
        model_key="veo_3_1_interpolation_lite_4s_low_priority",
        aspect_ratio="16:9",
    )
    assert sub1.media_id == "v-interp"
    assert [c["model_key"] for c in interp_calls] == [
        "veo_3_1_interpolation_lite_4s_low_priority",
        "veo_3_1_interpolation_lite_4s",
        "veo_3_1_interpolation_lite",
    ]
    assert interp_calls[-1]["start_media_id"] == "up-start"
    assert interp_calls[-1]["end_media_id"] == "up-end"

    # Second shot reuses the cached working key immediately without 400 retries!
    interp_calls.clear()
    sub2 = await session.submit_video(
        1,
        "second orbit",
        image=start_f,
        end_image=end_f,
        model_key="veo_3_1_interpolation_lite_4s_low_priority",
    )
    assert sub2.media_id == "v-interp"
    assert [c["model_key"] for c in interp_calls] == ["veo_3_1_interpolation_lite"]
    await session.close()


async def test_job_image_model_replaces_the_configured_models(tmp_path):
    """A job's own image model (fl-montage: Nano Banana 3) is the only one its images may use: an account without it
    stops taking this job's images instead of quietly drawing them with the default model."""
    from src.dolphin import cooldowns

    session, manager, _ = await _session(tmp_path, 1, [])
    did = manager.current.dolphin_id
    assert session.image_models == session._settings.image_models
    session.job_image_model = "BELUGA_THINKING_MED"
    assert session.image_models == ["BELUGA_THINKING_MED"] and session.can_make_images()
    with pytest.raises(ImageQuotaError):
        session._switch_or_raise_image_quota(1, manager.current, "BELUGA_THINKING_MED", _error(429), "quota reached")
    assert not session.can_make_images()
    session.job_image_model = None
    assert session.can_make_images()
    cooldowns.reset_image_cooldown(did, model="BELUGA_THINKING_MED")
