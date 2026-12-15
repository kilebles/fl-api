# fl-api

Generation core for Google Flow (Veo video + image models): Dolphin Anty accounts, reCAPTCHA browser sessions, rotation, and ready-made batch modes. Extracted from `../flow-api` (Telegram bot) on 2026-10-07 without the bot, prompt generation, Yandex Disk, stock images and WARP. A FastAPI web API wraps `JobQueue`; results go to `storage/` served by the API (`STORAGE=local`, default, for running on the Mac) or to an S3 bucket (`STORAGE=s3`, Cloudflare R2 in production); a SaaS frontend comes next.

## Tech Stack

- **Python 3.12+**, **uv**
- **httpx** (async, http2), **playwright** (CDP to Dolphin Anty), **pydantic / pydantic-settings**, **loguru**, **openpyxl** (xlsx input)
- **FastAPI** + uvicorn, **SQLAlchemy async** (SQLite now, Postgres later), **boto3** (S3 API: R2 in prod, SeaweedFS from docker-compose locally)

## Layout

```
src/
├── core/        settings.py, errors.py, logger.py (loguru + flow-stat sink), db.py (Database: one async engine, Base,
│                additive migration — new model columns are added to existing tables on start)
├── auth/        service.py (AuthService: Argon2id passwords, Google OAuth 2.0 + PKCE, SHA-256 hashed opaque sessions,
│                user/admin roles; first user becomes admin and claims legacy unowned records)
├── projects/    service.py (ProjectService: projects = «Ролики», title + style line; jobs/prompt runs/infographic runs carry project_id)
├── avatars/     service.py (AvatarService: name, appearance text, reference image keys; i2i2v uses the first key)
├── accounts/    AccountInfo, ProxyInfo, AccountRepository (accounts/account_N/*.txt)
├── dolphin/     manager.py (DolphinAntyManager: start/rotate/proxies), local_api.py, public_api.py,
│                cooldowns.py (per-account pauses: cooldown / image quota / video denied)
├── flow/        HTTP clients for aisandbox-pa.googleapis.com: video.py, image.py, polling.py,
│                downloader.py, http.py (headers, error reasons), credentials.py, models.py,
│                browser/recaptcha.py (RecaptchaTokenProducer), human_behavior.py, timing.py
├── engine/      session.py (AccountSession — one browser session + the whole recovery policy),
│                scheduler.py (BatchScheduler — image/video queues, workers), chain.py (f2v), frames.py (ffmpeg)
├── jobs/        modes.py (Mode, Strategy, MODES), models.py (JobRequest, JobSpec, JobRow, JobState, JobStatus),
│                storage.py (JobOutput — results in the work folder + names already in the store),
│                runner.py (JobRunner — passes), repository.py (jobs / job_files tables),
│                sync.py (ResultSync — uploads results as they appear), queue.py (JobQueue — persistent, one job at a time),
│                excel.py (xlsx → rows)
├── prompts/     prompt generation ported from ../hdoc-prompts: models.py (I2VPrompt template, GeneratedPair),
│                llm.py (LLMClient: Gemini gemini-* / OpenAI gpt-*, structured JSON, retries), generation.py
│                (brief → template; template + paragraphs → pairs), builder.py (pure prompt/validation logic),
│                scenario.py (.docx/.txt → paragraphs), xlsx.py, service.py (PromptService: templates + background runs)
├── infographics/ ported from ../motion-aign: main.py (CLI: .docx → subjects + Wikimedia images → scenario.json),
│                categories.py (people / places / artifacts), services/ (Gemini detector, Wikidata, Wikimedia search with
│                a 6s throttle, image relevance/selection — sync, stdlib logging), service.py (InfographicsService)
├── storage/     objects.py (ObjectStore protocol: LocalObjectStore → /files/{key}, S3ObjectStore → presigned links)
├── mcp/         server.py (MCPServer factory, Streamable HTTP at /api/mcp & /mcp), client.py (FlPlatformClient:
│                in-process ASGI + optional upstream HTTP), tools_monitor.py, tools_jobs.py, tools_pipeline.py
└── api/         app.py (create_app, bearer token), routes.py (/api/…), prompts.py (/api/prompts/…),
                 infographics.py (/api/infographics/…), library.py (/api/projects, /api/avatars), schemas.py
renderer/        Remotion project (PersonalityCard composition) + render.mjs (bundle once, one Chrome, images over a local
                 HTTP server — jobs never share public/); `npm install` once, Chrome Headless Shell downloads on first render
scripts/         serve.py (web API), mcp_server.py (stdio MCP server), import_prompt_templates.py (hdoc-prompts data/prompts/*.json → DB), run_job.py (CLI, local output only), check_session.py, probe_image_model.py
tests/           fakes + tests for scheduler, runner, queue, session recovery
```

## Flow of a job

```
POST /api/jobs (JobRequest) → jobs table (queued) → JobQueue worker:
   work/{id}/: download avatar/static image, restore skips + images/clips of unfinished rows from the store
   JobRunner.run(JobSpec, output=JobOutput(stored=names in job_files)) → passes:
   JobOutput.missing() → BatchScheduler(sessions).run(work_items)   (or run_chain for f2v)
      worker per AccountSession: pick video (image ready) else image → session.make_image / submit_video
      → finish_video (poll + download) in the background → {name}.mp4 / {name}.jpg / {name}.skip
   no progress in a pass → wait for the earliest cooldown if every account is paused; while an account is on the
   rolling image quota (hit counter, not the cooldown clock) → next pass in 15 min, up to ~26h; else STOPPED
   ResultSync (kicked on every change): upload jpg/mp4 → store key jobs/{id}/{name}, record in job_files;
   final results deleted locally at once, the folder at the end (kept if an upload failed)
```

- A restart re-queues running jobs; `retry` re-queues stopped/failed/cancelled ones — only unfinished rows run.
- Queue order: fast lane (≤ `FAST_LANE_MAX_ROWS` rows) first, then `coalesce(queue_at, created_at)`: fl-reel sends the reel's
  creation as `JobRequest.queue_at`, so an earlier reel's chunks (fallbacks too) run before a newer reel's; its shot-check
  replacements go a week earlier — first.

- `ACCOUNTS_ENABLED` limits jobs to some accounts (default: every account with a dolphin_id).
- `VIDEO_FIRST_ACCOUNTS` (on the server: account_1,account_2 — Ultra) leave the images to the other accounts (Pro/Plus 5,
  6, 7 and the free ones): such an account takes an image only when no other working account can make images, or when it
  waited for ready videos `IMAGE_HELP_WAIT` (60) s in total over the last 5 × that and the image queue is longer than the
  number of image accounts (they fall behind); a video always comes first. Not in pooled mode (`MAX_ACTIVE_BROWSERS` <
  accounts). 29.11 Ultra 1 and 2 made 717 and 592 images — whenever no video was ready.
- **Strategy.PARALLEL**: one `AccountSession` per account (single-account `DolphinAntyManager`); rotation restarts the same profile, an account on cooldown just stops working.
- **Strategy.SEQUENTIAL**: one session over a manager with all accounts; rotation moves to the next account. f2v always runs this way.
- Jobs run one at a time — they all drive the same Dolphin profiles.

## Modes (`src/jobs/modes.py`)

| Mode | Rows | Result | Video model |
|---|---|---|---|
| `t2v` | prompt | mp4 | `VIDEO_MODEL_KEY` |
| `flash_t2v` | prompt | mp4 | `FLASH_T2V_MODEL_KEY` (macaron_cookie_t2v_10s — Omni 1.2 Flash) |
| `img` | image_prompt | jpg | — (`IMAGE_MODEL_NAME`) |
| `i2v` | prompt + image_prompt, or `static_image` (+ optional `end_image`) for all rows | jpg + mp4 | `I2V_MODEL_KEY` (`INTERPOLATION_MODEL_KEY` when `end_image` is set) |
| `fl2v` | prompt + `static_image` (start) + `end_image` (end) | mp4 | `INTERPOLATION_MODEL_KEY` |
| `flash_i2v` | prompt + image_prompt | jpg + mp4 | `FLASH_I2V_MODEL_KEY` (macaron_cookie_r2v_10s — Omni 1.2 Flash, Flow «Ingredients») |
| `i2i2v` | prompt + image_prompt + `avatar` (uploaded once per project, passed as `imageInputs`) | jpg + mp4 | `I2V_MODEL_KEY` |
| `f2v` | prompt, in order; clip N starts from the last frame of the last good clip | mp4 (+ frames/) | first clip `FLASH_T2V_MODEL_KEY`, then `F2V_MODEL_KEY` |

## Recovery policy (`AccountSession`)

- **401**: re-sign-in to labs.google once, then rotate.
- **403**: pause 7–14s, then 30–60s; 3rd in a row → rotate; 2 such rotations on the same proxy → account cooldown (5m doubling, max 2h). `PUBLIC_ERROR_MODEL_ACCESS_DENIED` = plan lacks the model: pauses only videos (`mark_video_denied`, 30m doubling) or only images; no rotation.
- **429**: `PER_MODEL_DAILY_QUOTA_REACHED` → video: account cooldown (max 4h) + rotation; image: image-only cooldown (`ImageQuotaError`), the account keeps making videos. `TOO_MUCH_TRAFFIC` → pause 2/5/10 min, no rotation. Others → 7/30/90s pause, 4th in a row rotates.
- **400**: permanent skip (`.skip`). `DEPRECATED_MODEL_KEY` is not a row problem — Google retired the model: a video
  raises `VideoModelRetiredError` (fatal, the job fails with that message, no rows skipped), an image switches to the next
  `IMAGE_MODEL_NAMES`. Flow's codenames: Omni 1.1 Flash `abra_*` retired ~05.12.2026 (11.12 «battle eng 29-2 (flash)» —
  480 of 480 videos skipped), Omni 1.2 Flash `macaron_cookie_{t2v,r2v,i2v}_{N}s`; `modes.current_video_model` maps
  retired prefixes (`RETIRED_VIDEO_MODEL_PREFIXES`) in stored jobs. A new key: Flow → DevTools → Network → search the
  responses (`batchexecute`) for the codename, e.g. `_r2v`.
- Polling: `PUBLIC_ERROR_IP_INPUT_IMAGE` = the source image shows protected IP (logos, characters), not a proxy block → `InputImageRejectedError`: a generated image is deleted and made again once, then the row is skipped (static image: skip at once), no rotation. `IP_PROHIBITED` → rotate; server `TIMED_OUT` twice on different rows → rotate, twice on the same row → skip.
- reCAPTCHA token timeout: wait once, then restart the browser. `RecaptchaInterfaceError`, `DiskFullError`, `DolphinNotRunningError` stop the job (`FATAL_ERRORS`).
- Every `ROTATE_EVERY_GENERATIONS` videos the session rotates in the background.

## Flow frontend notes

Flow lives on `flow.google.com` (since 2026-09-09). The API token (`ya29…`) comes from the legacy next-auth session `labs.google/fx/api/auth/session`; the producer re-signs in automatically and refreshes every `LABS_SESSION_REFRESH_INTERVAL`. Project pages: `flow.google.com/project/{id}`, persisted per account in `project_id.txt`. Flow wraps `grecaptcha.execute`; the init script in `recaptcha.py` captures the original. When images return 404 "Requested entity was not found", the image model name was retired: run `scripts/probe_image_model.py` and set `IMAGE_MODEL_NAME`.

## Accounts

```
accounts/account_N/
├── dolphin_id.txt
├── proxies.txt         # host:port:user:password per line
├── dead_proxies.txt    # maintained automatically (profiles that failed to start on a proxy)
└── project_id.txt      # written automatically
```

## Monitoring

`MONITOR_URL` enables the flow-stat sink (`../flow-stat`); events carry `event_type`, `account`, `proxy` via `logger.bind`. One `success` event per saved file.

## Web API (`scripts/serve.py`)

`GET /api/modes` · `POST /api/uploads` (picture → key) · `POST /api/rows/xlsx` (xlsx + mode → rows) ·
`GET/POST /api/jobs` · `GET /api/jobs/{id}` (+ rows, queue position) · `GET /api/jobs/{id}/files` (presigned `url` / `download_url`) · `GET /api/jobs/{id}/zip` · `POST /api/jobs/{id}/zip/link` → `GET /api/jobs/{id}/zip/shared?…&sig=` (signed archive link without a session, 7 days, `src/api/share.py`; `/api/auth/verify` lets it through) ·
`POST /api/jobs/{id}/cancel|retry` · `DELETE /api/jobs/{id}` (with its objects) · `GET /api/events` (SSE `job` events) · `GET /api/accounts` · `GET /health` · `GET /files/{key}` (local storage only, unsigned, range requests).
`API_TOKEN` → `Authorization: Bearer …` (or `?token=` for EventSource). serve.py disables uvicorn's loop setup: Playwright needs the proactor loop on Windows.

## Prompts (`/api/prompts`)

Brief (.txt/.docx) → `POST /templates` (Gemini `PROMPT_TEMPLATE_MODEL`, ~5–60 s, synchronous) → style template.
Scenario (.docx/.txt) + template + model + pair_count → `POST /runs` → background run (rolling story summary in order,
stock subjects for the whole scenario, then pairs per paragraph concurrently) → rows `{paragraph}.{pair}` with img/vid →
`GET /runs/{id}/xlsx` (number, img_prompt, vid_prompt, stock_query_1..3, paragraph) or straight into an i2v job.
Runs don't use the browser accounts: up to `PROMPT_PARALLEL_RUNS` at once; unfinished runs restart on API start.
Keys: `GOOGLE_API_KEY`, `OPENAI_API_KEY` (the hdoc-prompts Google key is invalid; fl-api uses motion-aign's).

## Infographics (`/api/infographics`)

Scenario .docx + categories → `POST /runs` → up to `INFOGRAPHICS_PARALLEL_RUNS` (2) runs at once — the search one run at
a time (Wikimedia throttles per process), renders side by side with Remotion's tabs split between them (render ~3 min
per card is most of a run: 28.11 23 cards — search 20 min, render 81 min), so one run renders while the next searches;
failed clips get one more try in a fresh browser (`RETRY`) — two subprocess stages with `PROGRESS` lines in
`work/infographics/{id}/log.txt`: `python -m src.infographics.main` (searching: Gemini detects subjects, Wikidata years,
Wikimedia images picked by Gemini; slow — Wikimedia 429s are waited out) then `node renderer/render.mjs plan.json`
(rendering, ~1 min per 10 s card). `subjects` (JSON form field) instead of a file — an order of the reels brain
(fl-reel): given subjects `{key, paragraph_number, paragraph, name, query, category}`, no detection
(`main.py --subjects`), one card per item named by its key. `priority` (form field, with `subjects`) — the brain's order for a new user's first
video (the site's onboarding): first in the queue, may start beyond `INFOGRAPHICS_PARALLEL_RUNS` (one such run at a
time) and searches without waiting for another run's search — a card or two, while a reel's run renders for over an hour. Clips go to the store as they appear (`infographics/{id}/videos/`); a restart resumes
(scenario.json present → no new search, uploaded clips are not rendered again). Remotion may need a company license for SaaS.
Render on the GPU worker (15.12, `src/infographics/gpu.py`, `src/api/gpu_cards.py`): the server's CPU was at 100 % with card
renders while render-pc idled — when a worker with `cards` in its heartbeat is online, the render goes there: a job in
memory, the worker (fl-render on render-pc, motionpr.org → Caddy `/api/*` → Windows, service token) claims it at
`/api/gpu/cards/claim`, downloads the images (`/jobs/{id}/files/{name}`), renders with its copy of `renderer/` (`gl:
angle`) and posts every clip into `videos/` (`/upload/{name}`, written beside and renamed) — `_upload_videos` moves them
to the store as before; progress keeps a 180 s lease. Not claimed within `GPU_CARDS_CLAIM_WAIT` (30 min), the worker gone
or failed — the missing cards render on the server. `GPU_CARDS=false` — off. `GET /api/gpu/cards/status` — workers, jobs.
Models of the card search (15.12, `src/infographics/services/llm.py`): the prepayment of the Gemini API key ran out
(402 from 14:42 UTC — every run found 0 images); Danil: leave the paid key altogether. The detector, the title check and
the picture choice ask **agy by subscription** only (`INFOGRAPHICS_CLI_MODEL`, gemini-4-neon-low; the task in task.md,
the images beside it, the answer in answer.json; no commands, edits only in the task folder — as fl-montage). agy not
signed in / out of quota — not asked again for the rest of the run. `INFOGRAPHICS_LLM=api` — the paid API instead, only
on purpose; `AGY_PATH`. agy's login lives in the Windows profile: it answers in the fl-api process (the Administrator's
interactive task), not over SSH.

## Voice (`/api/voice`)

Not here: translation + Fish voiceover + mixing and their web API live in `../fl-voice_translator` (its own FastAPI app
`api/`, `start_api.bat`, port 8010, same `API_TOKEN`). Caddy routes `/api/voice/*` to it before the `/api/*` rule.

## MCP Control Plane (`/api/mcp` & `scripts/mcp_server.py`)

Streamable HTTP MCP server (`mcp==2.3.0`) mounted at `/api/mcp` (and `/mcp`) plus standalone `stdio` entrypoint `uv run python scripts/mcp_server.py`.
Exposes 81 tools, resources (`fl://modes`, `fl://pipeline`, `fl://jobs/{job_id}`, `fl://reels/{reel_id}`), and prompts (`ops_health_check`, `launch_video_pipeline`, `publish_reel_to_youtube`, `troubleshoot_job`) across monitoring, browser account cooldowns/proxies, `JobQueue` + 7-day archive links, projects/avatars, prompts, infographics, subscription quotas (`fl-limits`), admin user ACL/usage, and upstream microservices (`fl-reel`, `fl-montage`, `auto-youtube`, `fl-scenario`, `fl-prompts`, `fl-voice`, `fl-footage`).
Tab ACL (`auth/permissions.py: classify_request`) reads the path the way the module will route it — percent-decoded once, doubled slashes and dot segments folded (`_normalize_path`, 10.12: `/api/%79outube/channels` matched no rule, passed `forward_auth` for any signed-in user and reached the module, which decodes it); a new module route needs its rule here, an unknown path is still «ignore».
Daily limits (`users.tab_limits_json`, `usage.check_and_record`): a new non-admin user gets `DEFAULT_USER_TAB_LIMITS` (empty on the Linux copy: 10.12 «5 видео в день» was replaced the same day by 300 minutes of video a day for every client — fl-reel `clients.daily_minutes`, the gateway cannot read a reel's length); in «Видео с нуля» only `POST /api/reels` (a new video) is a launch — «Продолжить», tracks and titles are mutations and never hit the limit.
Authenticated via personal MCP keys (`GET/POST/DELETE /api/auth/tokens`, `flk_…`), service `API_TOKEN`, or `fl_session` (`Authorization: Bearer …` or `?token=…`); Caddy `GET /api/auth/verify` also validates `flk_…` keys and emits signed `X-Fl-Gateway-Auth`.

## Usage

```bash
uv sync
(cd renderer && npm install)          # once, for infographics
uv run python scripts/serve.py
uv run python scripts/run_job.py t2v path/to/rome_179.xlsx [--strategy sequential]
uv run python scripts/check_session.py account_1 [--generate]
uv run pytest
```

## Code Style

- Type hints everywhere, English docstrings on public classes/methods, no comments unless necessary
- loguru for logging, async/await for I/O
- Errors of a running job go to logs and flow-stat; callers see only the job state and progress
