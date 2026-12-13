class RateLimitError(Exception):
    """API rate limit exceeded (HTTP 429). Rotate account."""


class ConsecutiveFailuresError(Exception):
    """Too many consecutive 403 errors. Rotate account."""


class GenerationFilteredError(Exception):
    """Generation blocked by a content filter (or rejected with 400). Skip this item permanently."""


class IpProhibitedError(Exception):
    """Generation failed with IP_PROHIBITED — proxy IP is blocked. Rotate account/proxy."""


class GenerationTimedOutError(Exception):
    """Generation failed with PUBLIC_ERROR_VIDEO_GENERATION_TIMED_OUT on the server side."""


class DiskFullError(Exception):
    """No space left on the output disk. Stop the batch instead of retrying or skipping items."""


class InputImageRejectedError(GenerationFilteredError):
    """Video failed with PUBLIC_ERROR_IP_INPUT_IMAGE: the source image shows protected
    intellectual property (logos, known characters). Not a proxy problem — a new source
    image may pass, otherwise the row is skipped like any filtered generation."""


class ImageQuotaError(Exception):
    """Image model daily quota reached for this account. The account can still make videos."""


class VideoAccessDeniedError(Exception):
    """The account has no access to the requested video model (PUBLIC_ERROR_MODEL_ACCESS_DENIED).

    A plan/entitlement problem, not a proxy or reCAPTCHA one: the account can still make
    images, so only its videos are paused — no proxy or account rotation.
    """


class VideoModelRetiredError(Exception):
    """Flow answered 400 DEPRECATED_MODEL_KEY: Google retired the video model the job asks for.

    No row, account or proxy can fix it — every video would fail the same way, so the job stops with
    this message instead of marking all its rows skipped (11.12.2026: Omni 1.1 Flash `abra_r2v_10s`,
    480 of 480 videos of «battle eng 29-2 (flash)» skipped). Put the new key into `modes.py` / `.env`.
    """


class RecaptchaInterfaceError(Exception):
    """grecaptcha.enterprise.execute is missing, or the page wrapped it and the original was not captured.

    A page/script problem, not an account or proxy problem — stop the batch without rotating.
    """


class GoogleNotSignedInError(Exception):
    """The Dolphin browser profile has no active Google session (no SAPISID cookies).

    Restarting the same profile cannot fix a missing Google login, so the session
    fails fast and puts the profile on cooldown instead of retrying browser launches.
    """
