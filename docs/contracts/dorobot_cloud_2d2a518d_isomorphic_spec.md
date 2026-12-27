# `dorobot-cloud@2d2a518d` Isomorphic Wire Contract & Patch Spec

> Status: Contract specification (Track E / M10).
> Parity reference: M4 implementation in
> `crates/dorobot-studio-core/src/collection_task_client.rs`
> and
> `crates/dorobot-studio-core/src/local_cloud_demo_server.rs`.
> Scope: Exact drop-in wire contract and module mapping targeting `dorobot-cloud@2d2a518d`.

---

## 1. Target Modules in `dorobot-cloud@2d2a518d`

| Module | Responsibility |
| --- | --- |
| `dorobot_cloud/db.py` | SQLite schema migrations (`users`, `sessions`, `projects`, `collection_tasks`, `datasets`, `dataset_leases`, `idempotency_keys`) and optimistic revision columns. |
| `dorobot_cloud/auth.py` | PBKDF2-HMAC-SHA256 (`>= 100_000` iterations, 16-byte salt, `hmac.compare_digest`), opaque Bearer token (`drc_<64-hex>`) + optional `HttpOnly; SameSite=Lax` `dorobot_session` cookie, 12h TTL (`43_200_000 ms`). |
| `dorobot_cloud/routers/projects.py` | `GET /api/v1/projects`, `POST /api/v1/projects`, `PATCH /api/v1/projects/{id}`, and `DELETE /api/v1/projects/{id}` (rejects empty or case-insensitive `"local"` `project_id`; delete blocks with `409 E_PROJECT_HAS_TASKS` when non-empty). |
| `dorobot_cloud/routers/collection_tasks.py` | Task CRUD (`POST/GET/PATCH/DELETE`), `If-Match` optimistic locking on `PATCH`/`unclaim`, strict `403 E_SELF_CLAIM_FORBIDDEN` on `/claim`, `IN_PROGRESS -> PENDING` `/unclaim`, `CANCELLED -> PENDING` relist, and delete guard (`409 E_TASK_NOT_DELETABLE`). |
| `dorobot_cloud/routers/datasets.py` | TTL edit leases (`60_000 ms` default, clamped `[15_000, 300_000]`), `lerobot-manifest` w/ `ETag`, episode listing, multipart `name="archive"` idempotent upload, and disjoint-merge `commit-edits` w/ `409 E_EDIT_CONFLICT`. |

---

## 2. Database Schema (`dorobot_cloud/db.py`)

```sql
CREATE TABLE IF NOT EXISTS users (
    username TEXT PRIMARY KEY,
    salt BLOB NOT NULL,
    pw_hash BLOB NOT NULL,
    role TEXT NOT NULL,
    projects_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    token TEXT PRIMARY KEY,
    subject TEXT NOT NULL REFERENCES users(username),
    role TEXT NOT NULL,
    projects_json TEXT NOT NULL,
    expires_at_ms REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS projects (
    project_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    archived INTEGER NOT NULL DEFAULT 0,
    created_by TEXT
);

CREATE TABLE IF NOT EXISTS collection_tasks (
    task_id TEXT PRIMARY KEY,
    project TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    status TEXT NOT NULL,
    created_by TEXT,
    assignee TEXT,
    device_id TEXT,
    completed_episodes INTEGER NOT NULL DEFAULT 0,
    revision INTEGER NOT NULL DEFAULT 1,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS datasets (
    dataset_id TEXT PRIMARY KEY,
    revision INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS dataset_leases (
    dataset_id TEXT PRIMARY KEY REFERENCES datasets(dataset_id),
    lease_id TEXT NOT NULL,
    holder_subject TEXT NOT NULL,
    expires_at_ms REAL NOT NULL,
    dataset_revision INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS dataset_episodes (
    dataset_id TEXT NOT NULL,
    episode_index INTEGER NOT NULL,
    length INTEGER NOT NULL,
    task TEXT NOT NULL,
    deleted INTEGER NOT NULL DEFAULT 0,
    trim_start_frame INTEGER NOT NULL DEFAULT 0,
    trim_end_frame INTEGER NOT NULL DEFAULT 0,
    quality_tags_json TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    updated_by TEXT NOT NULL,
    episode_revision INTEGER NOT NULL,
    PRIMARY KEY (dataset_id, episode_index)
);

CREATE TABLE IF NOT EXISTS idempotency_keys (
    scope TEXT NOT NULL,
    idem_key TEXT NOT NULL,
    resource_id TEXT NOT NULL,
    PRIMARY KEY (scope, idem_key)
);
```

---

## 3. Authentication (`dorobot_cloud/auth.py`)

- **Algorithm**: `hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 100_000)` (32-byte digest).
- **Verification**: `hmac.compare_digest(computed, stored_hash)` (constant-time).
- **Token format**: `f"drc_{uuid4().hex}{uuid4().hex}"`.
- **Accepted credentials on protected routes**:
  1. `Authorization: Bearer <token>` header, or
  2. `Cookie: dorobot_session=<token>`.
- **Session expiry**: `expires_at_ms = now_ms + 43_200_000.0` (12h). Expired or unknown tokens return `401 {"error_code": "E_CLOUD_UNAUTHORIZED"}`.
- **Local demo seeded accounts** (only in non-production local demo mode; never hardcoded in production): `dora` / `bob` (`role="developer"`).

---

## 4. Complete HTTP Endpoint Contract

| Method | Path | Auth | Request / Headers | Success | Key Error Cases |
| --- | --- | --- | --- | --- | --- |
| `GET` | `/health` | No | — | `200 OK` health JSON | — |
| `POST` | `/api/v1/auth/login` | No | `{"username", "password"}` | `200 OK` + `Set-Cookie: dorobot_session=...` + `{"token", "subject", "role", "projects", "expires_at_ms"}` | `401 E_AUTH_INVALID_CREDENTIALS`, `422 E_CLOUD_VALIDATION_FAILED` |
| `GET` | `/api/v1/auth/me` | Yes | — | `200 OK` `{"subject", "role", "projects", ...}` | `401 E_CLOUD_UNAUTHORIZED` |
| `DELETE` | `/api/v1/auth/session` | Yes | — | `200 OK` `{"revoked": true}` + clears cookie | `401 E_CLOUD_UNAUTHORIZED` |
| `GET` | `/api/v1/projects` | Yes | — | `200 OK` `{"items": CloudProject[], "total": int}` | `401 E_CLOUD_UNAUTHORIZED` |
| `POST` | `/api/v1/projects` | Yes | `{"project_id", "name", "description"?}` | `201 Created` `CloudProject` | `422 E_CLOUD_VALIDATION_FAILED` (empty or `"local"`) |
| `PATCH` | `/api/v1/projects/{id}` | Yes | `{"name"?, "description"?, "archived"?}` | `200 OK` `CloudProject` | `403 E_CLOUD_FORBIDDEN` (non-creator & non-admin), `404 E_CLOUD_NOT_FOUND`, `422 E_CLOUD_VALIDATION_FAILED` |
| `DELETE` | `/api/v1/projects/{id}` | Yes | — | `200 OK` `{"deleted": true, "project_id"}` | `403 E_CLOUD_FORBIDDEN`, `404 E_CLOUD_NOT_FOUND`, `409 E_PROJECT_HAS_TASKS` |
| `POST` | `/api/v1/collection-tasks` | Yes | `CreateCollectionTaskEnvelope` (<= `65_536` bytes), optional `X-Idempotency-Key` | `201 Created` `CloudCollectionTask` | `422 E_CLOUD_VALIDATION_FAILED` |
| `GET` | `/api/v1/collection-tasks` | Yes | optional `?project=` / `?status=` | `200 OK` task list | `401 E_CLOUD_UNAUTHORIZED` |
| `GET` | `/api/v1/collection-tasks/{id}` | Yes | — | `200 OK` `CloudCollectionTask` | `404 E_CLOUD_NOT_FOUND` |
| `POST` | `/api/v1/collection-tasks/{id}/claim` | Yes | `{"device_id", "assignee"?}` | `200 OK` `CloudCollectionTask` (`status="IN_PROGRESS"`, `revision += 1`) | `403 E_SELF_CLAIM_FORBIDDEN` (`claimer == created_by`), `409 E_TASK_CLOSED` (`CANCELLED`/`COMPLETED`), `409 E_CLOUD_CONFLICT` (claimed by another device), `404`, `422` |
| `POST` | `/api/v1/collection-tasks/{id}/unclaim` | Yes | optional `If-Match: "rev-<n>"` / `{"base_revision"?}` | `200 OK` `CloudCollectionTask` (`IN_PROGRESS -> PENDING`, clears `assignee`/`device_id`, `revision += 1`) | `403 E_CLOUD_FORBIDDEN` (not assignee/creator/admin), `404 E_CLOUD_NOT_FOUND`, `409 E_TASK_CLOSED`, `409 E_REVISION_MISMATCH`, `409 E_CLOUD_CONFLICT` (not `IN_PROGRESS`) |
| `PATCH` | `/api/v1/collection-tasks/{id}` | Yes | `If-Match: "rev-<n>"` (or `base_revision`), `{"status"?: "COMPLETED" \| "CANCELLED" \| "PENDING", "scene"?, "target_episodes"?, "initial_state_desc"?, "abnormal_ratio"?, "reset_countdown_sec"?}` | `200 OK` `CloudCollectionTask` (`revision += 1`) | `403 E_CLOUD_FORBIDDEN` (non-creator & non-admin), `409 E_REVISION_MISMATCH` w/ `server_revision`, `422 E_CLOUD_VALIDATION_FAILED` (`PENDING` relist only from `CANCELLED`/`ASSIGNED`) |
| `DELETE` | `/api/v1/collection-tasks/{id}` | Yes | — | `200 OK` `{"deleted": true, "task_id"}` | `403 E_CLOUD_FORBIDDEN`, `404 E_CLOUD_NOT_FOUND`, `409 E_TASK_NOT_DELETABLE` (`IN_PROGRESS`/`COMPLETED`) |
| `POST` | `/api/v1/datasets/{id}/lease` | Yes | `{"lease_id"?, "ttl_ms"?}` | `200 OK` `DatasetLeaseInfo` | `423 E_EDIT_LOCKED` w/ `holder_subject`, `expires_at_ms` |
| `DELETE` | `/api/v1/datasets/{id}/lease` | Yes | optional `?lease_id=` | `200 OK` `{"released": true}` | — (idempotent release only by holder) |
| `GET` | `/api/v1/datasets/{id}/lerobot-manifest` | Yes | — | `200 OK` + `ETag: "rev-<n>"` `DatasetManifest` | `401 E_CLOUD_UNAUTHORIZED` |
| `GET` | `/api/v1/datasets/{id}/episodes` | Yes | — | `200 OK` `{"dataset_id", "revision", "episodes"}` | `401 E_CLOUD_UNAUTHORIZED` |
| `POST` | `/api/v1/datasets/{id}/episodes` | Yes | `multipart/form-data` part `name="archive"` (max `64 MiB`), optional `X-Idempotency-Key`, `?num_frames=` | `201 Created` (or `200 OK` on idem replay) `{"record_id", "dataset_id", "episode_index", "sha256", "dataset_revision"}` | `409 E_TASK_CLOSED` (`CANCELLED`), `422 E_CLOUD_VALIDATION_FAILED`, `413 E_CLOUD_PAYLOAD_TOO_LARGE` |
| `POST` | `/api/v1/datasets/{id}/commit-edits` | Yes | `If-Match: "rev-<n>"` (or `base_revision`), `CommitEditsRequest` | `200 OK` `{"revision", "auto_merged", "applied_episodes"}` | `423 E_EDIT_LOCKED`, `409 E_EDIT_CONFLICT` w/ `server_revision`, `base_revision`, `conflicting_episodes`, `non_conflicting_episodes` |
| `GET` | `/api/v1/records` | Yes | — | `200 OK` `CloudRecordList` | `401 E_CLOUD_UNAUTHORIZED` |
| `GET` | `/api/v1/records/{id}` | Yes | — | `200 OK` `CloudRecord` | `404 E_CLOUD_NOT_FOUND` |
| `GET` | `/api/v1/records/{id}/download` | Yes | — | `200 OK` archive bytes | `404 E_CLOUD_NOT_FOUND` |

### Disjoint Merge & Conflict Rule (`POST /api/v1/datasets/{id}/commit-edits`)

1. Reject with `423 E_EDIT_LOCKED` if an unexpired lease is held by a different `principal.subject`.
2. Resolve `base_rev` from `If-Match` header (accepting `"rev-<n>"` or `<n>`) falling back to `req.base_revision`.
3. If `base_rev < ds.revision`:
   - For each `edit` in `req.episode_edits`:
     - If server has `srv_ep` with `srv_ep.episode_revision > base_rev` AND editable fields differ from `edit`, append to `conflicting_episodes`.
     - Otherwise append to `non_conflicting_episodes`.
   - If `conflicting_episodes` is non-empty, return `409 E_EDIT_CONFLICT` without mutating server state.
   - If empty, set `auto_merged = true` and apply edits atomically under `new_rev = ds.revision + 1`.

### Upload Integrity Rule (`POST /api/v1/datasets/{id}/episodes`)

- Parse `multipart/form-data` extracting the part with `name="archive"`; compute lowercase 64-hex SHA-256 (`hashlib.sha256(archive_bytes).hexdigest()`).
- Store under `idempotency_keys(scope='upload_episode', idem_key=X-Idempotency-Key)`; duplicate keys replay `200 OK` with the original `record_id`, `episode_index`, `sha256`, and current `dataset_revision` without creating a second episode.
- Note: Studio's `collection_task_client.rs` sends `name="archive"` via `tar::Builder`; keep `POST /api/v1/datasets/{id}/episodes` accepting both `multipart/form-data` and raw archive body for parity with `local_cloud_demo_server.rs`.

---

## 5. Error-Code Contract Table (S3 Parity with `CloudTaskError`)

| Error Code | HTTP Status | Recoverable | Meaning |
| --- | --- | --- | --- |
| `E_CLOUD_INVALID_URL` | client | no | Malformed or missing endpoint URL |
| `E_CLOUD_INSECURE_ENDPOINT` | client | no | Non-loopback plain `http://` endpoint rejected |
| `E_CLOUD_INVALID_TOKEN` | client | no | Empty or malformed bearer token |
| `E_AUTH_INVALID_CREDENTIALS` | `401` | yes | Invalid username or password |
| `E_CLOUD_VALIDATION_FAILED` | `422` | no | Schema / parameter / multipart validation failure |
| `E_CLOUD_UNAUTHORIZED` | `401` | yes | Missing, expired, or revoked session/bearer token |
| `E_CLOUD_FORBIDDEN` | `403` | no | Caller lacks role/ownership permission |
| `E_SELF_CLAIM_FORBIDDEN` | `403` | no | Creator attempted to claim own task (`claimer == created_by`) |
| `E_CLOUD_NOT_FOUND` | `404` | no | Task, dataset, or record does not exist |
| `E_CLOUD_CONFLICT` | `409` | yes | Resource state conflict (e.g. claimed by another device) |
| `E_TASK_CLOSED` | `409` | no | Task is `CANCELLED` or `COMPLETED` |
| `E_TASK_NOT_DELETABLE` | `409` | no | Only `PENDING`/`ASSIGNED`/`CANCELLED` tasks may be deleted |
| `E_PROJECT_HAS_TASKS` | `409` | no | Cannot delete a project that still contains tasks |
| `E_REVISION_MISMATCH` | `409` | yes | `If-Match` / `base_revision` does not match `server_revision` |
| `E_EDIT_CONFLICT` | `409` | yes | Overlapping episode edit conflict requiring side-by-side resolution |
| `E_EDIT_LOCKED` | `423` | yes | Dataset edit lease held by another user (`holder_subject`, `expires_at_ms`) |
| `E_CLOUD_PAYLOAD_TOO_LARGE` | `413` | no | Body exceeds limit (`65_536` B create task, `64 MiB` episode archive) |
| `E_CLOUD_TIMEOUT` | client / `504` | yes | Request exceeded timeout |
| `E_CLOUD_UNREACHABLE` | client | yes | Network/DNS/connection refused |
| `E_CLOUD_RATE_LIMITED` | `429` | yes | Rate limit hit |
| `E_CLOUD_SERVER_ERROR` | `5xx` | yes | Unexpected server error |
| `E_CLOUD_INVALID_RESPONSE` | client | yes | Unexpected response shape or encoding |
| `E_CHECKSUM_MISMATCH` | client / `422` | yes | Uploaded/downloaded SHA-256 mismatch |
| `E_CLOUD_CANCELLED` | client | yes | Request cancelled by caller |
