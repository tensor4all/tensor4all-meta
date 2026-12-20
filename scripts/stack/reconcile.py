#!/usr/bin/env python3
"""Reconcile #198 read-only stack audit reports into GitHub dependency issues (#199).

Consumes the versioned JSON report emitted by ``scripts/stack/audit.py`` and
produces:
  (a) a deterministic JSON action plan, and
  (b) a rendered Markdown summary (and per-incident issue bodies).

Default mode is ``--dry-run`` (zero GitHub writes).  Writes happen ONLY when:
  1. ``--apply`` is explicitly passed (and ``--disable`` /
     ``STACK_NOTIFICATIONS_DISABLED`` is not set),
  2. maintainer config has ``enabled: true``,
  3. the reporting scope has ``enrolled: true`` and a validated destination
     (private scopes require an approved private destination), and
  4. pre-write re-reads (destination issues including closed, mappings, and
     consumer default-branch SHAs) confirm the report is fresh, in order, and
     unambiguous.

Never edits dependency files, never opens PRs, never merges or publishes,
never assigns issues, never adds ``ai-ready``, never reopens manually closed
issues, and never executes scanned repository code.

Uses only the Python 3.9+ standard library.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import os
import pathlib
import re
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX
    fcntl = None  # type: ignore

SCHEMA = 1
KEY_VERSION = "v1"
MARKER_PREFIX = "stack-reconcile:v1"
META_MARKER_RE = re.compile(
    r"<!--\s*stack-reconcile:v1:meta\s+(\{.*?\})\s*-->",
    re.DOTALL,
)
BOT_START_MARKER = "<!-- stack-reconcile:v1:bot-start -->"
BOT_END_MARKER = "<!-- stack-reconcile:v1:bot-end -->"

ACTIONABLE_REASON_TO_CLASS = {
    "confirmed_split": "split",
    "confirmed_source_split": "split",
    "stale_published_downstream": "split",
    "resolution_failure_confirmed": "resolution_failure",
    "mandatory_minimum_missed": "mandatory_minimum",
    "expired_exception": "expired_waiver",
    "overdue_migration": "overdue_migration",
    "missing_parent": "overdue_migration",
}

REPORT_ONLY_REASONS = {
    "compatible_newer_version",
    "single_package_hypothetical_split",
    "migration_without_due_date",
    "migration_not_due",
    "waived_split",
}

UNKNOWN_REASONS = {
    "missing_cache",
    "timeout",
    "malformed_metadata",
    "unsupported_platform",
    "partial_scan",
    "inconclusive_join",
    "bounded_search_exhausted",
    "tooling_error",
    "inconclusive",
    "resolution_failure",
}

DEFAULT_SCHEDULED_TRIGGERS = ("daily", "weekly", "schedule", "scheduled")

# Secret / credential patterns to redact from all public output.
_SECRET_PATTERNS = [
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{10,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{10,}\b"),
    re.compile(r"(?i)(authorization\s*:\s*(?:bearer|token)\s+)[^\s\"']+"),
    re.compile(r"(?i)((?:access_token|api_key|password|secret|token)\s*[=:]\s*)[^\s\"'&;]+"),
    re.compile(r"(https?://)([^/\s:@]+):([^/\s@]+)@"),
]

# Absolute local filesystem paths (Unix / macOS / Windows) to redact.
_ABS_PATH_PATTERNS = [
    re.compile(r"(?<![A-Za-z0-9_:/.-])/(?:Users|home|private|var|tmp|opt|etc|root|Volumes|mnt|srv)(?:/[^\s\"'`<>|),;]+)+"),
    re.compile(r"\b[A-Za-z]:\\(?:[^\s\"'`<>|),;\\]+\\)*[^\s\"'`<>|),;\\]+"),
]

# GitHub @mention pattern outside inline code.
_MENTION_RE = re.compile(r"(?<![A-Za-z0-9_`])@([A-Za-z0-9](?:[A-Za-z0-9-]{0,38}))")

# Per-destination in-process serialization locks.
_DEST_LOCKS_GUARD = threading.Lock()
_DEST_LOCKS: Dict[str, threading.Lock] = {}


# ---------------------------------------------------------------------------
# Exceptions


class ReconcileError(Exception):
    def __init__(self, message: str, reason_code: str = "reconcile_error"):
        super().__init__(message)
        self.reason_code = reason_code


class GitHubError(ReconcileError):
    def __init__(self, message: str, status_code: Optional[int] = None, reason_code: str = "github_error"):
        super().__init__(message, reason_code=reason_code)
        self.status_code = status_code


class GitHubPermissionError(GitHubError):
    def __init__(self, message: str, status_code: int = 403):
        super().__init__(message, status_code=status_code, reason_code="permission_denied")


class GitHubTimeoutError(GitHubError):
    def __init__(self, message: str):
        super().__init__(message, status_code=None, reason_code="github_timeout")


# ---------------------------------------------------------------------------
# Deterministic utilities and sanitization


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_value(value: Any) -> str:
    return sha256_text(canonical_json(value))


def parse_utc(value: Any, field: str = "timestamp") -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ReconcileError("{} must be a non-empty ISO-8601 UTC timestamp".format(field))
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ReconcileError("invalid UTC timestamp for {}: {!r}".format(field, value)) from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def format_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def redact_text(
    text: str,
    private_terms: Sequence[str] = (),
    neutralize_mentions: bool = True,
) -> str:
    """Treat project text as untrusted data: redact secrets/paths, strip HTML comments, neutralize @mentions."""
    if not isinstance(text, str):
        text = str(text)
    cleaned = text
    # Strip HTML comments so untrusted data can never spoof reconcile markers.
    cleaned = cleaned.replace("<!--", "< !--").replace("-->", "-- >")
    # Redact credentials / tokens.
    cleaned = _SECRET_PATTERNS[0].sub("<redacted-token>", cleaned)
    cleaned = _SECRET_PATTERNS[1].sub("<redacted-token>", cleaned)
    cleaned = _SECRET_PATTERNS[2].sub(r"\1<redacted-token>", cleaned)
    cleaned = _SECRET_PATTERNS[3].sub(r"\1<redacted-secret>", cleaned)
    cleaned = _SECRET_PATTERNS[4].sub(r"\1<redacted-credentials>@", cleaned)
    # Redact absolute local paths.
    for pat in _ABS_PATH_PATTERNS:
        cleaned = pat.sub("<redacted-path>", cleaned)
    # Redact private package / consumer / repo identifiers when producing public output.
    for term in sorted({t for t in private_terms if isinstance(t, str) and t}, key=len, reverse=True):
        cleaned = re.sub(re.escape(term), "<redacted-private>", cleaned)
    if neutralize_mentions:
        cleaned = _neutralize_mentions(cleaned)
    return cleaned


def _neutralize_mentions(text: str) -> str:
    """Wrap bare @mentions in inline backticks outside existing backtick spans."""
    parts = text.split("`")
    for idx in range(0, len(parts), 2):
        parts[idx] = _MENTION_RE.sub(r"`@\1`", parts[idx])
    return "`".join(parts)


def sanitize_value(
    value: Any,
    private_terms: Sequence[str] = (),
    neutralize_mentions: bool = True,
) -> Any:
    if isinstance(value, str):
        return redact_text(value, private_terms=private_terms, neutralize_mentions=neutralize_mentions)
    if isinstance(value, list):
        return [sanitize_value(v, private_terms, neutralize_mentions) for v in value]
    if isinstance(value, dict):
        return {
            redact_text(str(k), private_terms=private_terms, neutralize_mentions=False): sanitize_value(
                v, private_terms, neutralize_mentions
            )
            for k, v in value.items()
        }
    return value


def quote_diagnostic_block(text: str, private_terms: Sequence[str] = ()) -> str:
    """Quote untrusted diagnostics in a fenced code block that cannot be escaped."""
    cleaned = redact_text(text, private_terms=private_terms, neutralize_mentions=False).strip()
    if not cleaned:
        return ""
    fence_len = 3
    while "`" * fence_len in cleaned:
        fence_len += 1
    fence = "`" * fence_len
    return "{fence}text\n{body}\n{fence}".format(fence=fence, body=cleaned)


def escape_md_cell(text: str, private_terms: Sequence[str] = ()) -> str:
    cleaned = redact_text(text, private_terms=private_terms, neutralize_mentions=True)
    return cleaned.replace("\r", " ").replace("\n", " ").replace("|", "\\|")


# ---------------------------------------------------------------------------
# Per-destination serialization


def _get_dest_lock(destination: str) -> threading.Lock:
    key = destination.strip().lower()
    with _DEST_LOCKS_GUARD:
        lock = _DEST_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _DEST_LOCKS[key] = lock
        return lock


@contextlib.contextmanager
def serialize_destination(destination: str, lock_dir: Optional[pathlib.Path] = None):
    """Serialize writes per destination repo (in-process lock + optional advisory file lock)."""
    thread_lock = _get_dest_lock(destination)
    with thread_lock:
        file_handle = None
        if lock_dir is not None and fcntl is not None:
            lock_dir.mkdir(parents=True, exist_ok=True)
            safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", destination.strip().lower())
            lock_path = lock_dir / "{}.lock".format(safe_name)
            file_handle = open(lock_path, "a+", encoding="utf-8")
            fcntl.flock(file_handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if file_handle is not None:
                try:
                    if fcntl is not None:
                        fcntl.flock(file_handle.fileno(), fcntl.LOCK_UN)
                finally:
                    file_handle.close()


# ---------------------------------------------------------------------------
# GitHub client abstraction (REST + read-only snapshot + write guard)


class GitHubClient:
    """Abstract interface used by the reconciler (easily mocked offline)."""

    def get_repository(self, repo: str) -> dict:
        raise NotImplementedError

    def check_write_permission(self, repo: str) -> Tuple[bool, str]:
        raise NotImplementedError

    def get_default_branch_sha(self, repo: str, branch: Optional[str] = None) -> Optional[str]:
        raise NotImplementedError

    def list_issues(self, repo: str, state: str = "all") -> List[dict]:
        raise NotImplementedError

    def list_pull_requests(self, repo: str, state: str = "open") -> List[dict]:
        raise NotImplementedError

    def get_issue(self, repo: str, number: int) -> Optional[dict]:
        raise NotImplementedError

    def list_issue_comments(self, repo: str, number: int) -> List[dict]:
        raise NotImplementedError

    def create_issue(self, repo: str, title: str, body: str) -> dict:
        raise NotImplementedError

    def update_issue(
        self,
        repo: str,
        number: int,
        *,
        title: Optional[str] = None,
        body: Optional[str] = None,
        state: Optional[str] = None,
        state_reason: Optional[str] = None,
    ) -> dict:
        raise NotImplementedError


class ReadOnlyGuardClient(GitHubClient):
    """Wraps a GitHubClient and refuses all mutating calls (defense in depth for --dry-run)."""

    def __init__(self, inner: GitHubClient):
        self._inner = inner

    def get_repository(self, repo: str) -> dict:
        return self._inner.get_repository(repo)

    def check_write_permission(self, repo: str) -> Tuple[bool, str]:
        return self._inner.check_write_permission(repo)

    def get_default_branch_sha(self, repo: str, branch: Optional[str] = None) -> Optional[str]:
        return self._inner.get_default_branch_sha(repo, branch=branch)

    def list_issues(self, repo: str, state: str = "all") -> List[dict]:
        return self._inner.list_issues(repo, state=state)

    def list_pull_requests(self, repo: str, state: str = "open") -> List[dict]:
        return self._inner.list_pull_requests(repo, state=state)

    def get_issue(self, repo: str, number: int) -> Optional[dict]:
        return self._inner.get_issue(repo, number)

    def list_issue_comments(self, repo: str, number: int) -> List[dict]:
        return self._inner.list_issue_comments(repo, number)

    def create_issue(self, repo: str, title: str, body: str) -> dict:
        raise ReconcileError("internal guard: create_issue refused in read-only mode", "dry_run_guard")

    def update_issue(
        self,
        repo: str,
        number: int,
        *,
        title: Optional[str] = None,
        body: Optional[str] = None,
        state: Optional[str] = None,
        state_reason: Optional[str] = None,
    ) -> dict:
        raise ReconcileError("internal guard: update_issue refused in read-only mode", "dry_run_guard")


class SnapshotGitHubClient(GitHubClient):
    """Read-only offline GitHub client backed by a JSON snapshot (for offline rehearsals)."""

    def __init__(self, data: Optional[dict] = None):
        raw = copy.deepcopy(data or {})
        self.repos: Dict[str, dict] = raw.get("repos", {})
        self.default_shas: Dict[str, str] = raw.get("default_branch_shas", {})
        self.issues: Dict[str, List[dict]] = raw.get("issues", {})
        self.pulls: Dict[str, List[dict]] = raw.get("pulls", {})
        self.comments: Dict[str, List[dict]] = raw.get("comments", {})
        self.permissions: Dict[str, bool] = raw.get("permissions", {})

    def get_repository(self, repo: str) -> dict:
        if repo in self.repos:
            return copy.deepcopy(self.repos[repo])
        return {"full_name": repo, "private": False, "default_branch": "main"}

    def check_write_permission(self, repo: str) -> Tuple[bool, str]:
        if repo in self.permissions:
            ok = bool(self.permissions[repo])
            return ok, "ok" if ok else "snapshot denies issues:write for {}".format(repo)
        return False, "read-only snapshot client has no write credentials"

    def get_default_branch_sha(self, repo: str, branch: Optional[str] = None) -> Optional[str]:
        if branch and "{}@{}".format(repo, branch) in self.default_shas:
            return self.default_shas["{}@{}".format(repo, branch)]
        return self.default_shas.get(repo)

    def list_issues(self, repo: str, state: str = "all") -> List[dict]:
        items = [copy.deepcopy(i) for i in self.issues.get(repo, []) if not i.get("is_pull_request")]
        if state == "all":
            return items
        return [i for i in items if i.get("state") == state]

    def list_pull_requests(self, repo: str, state: str = "open") -> List[dict]:
        items = [copy.deepcopy(p) for p in self.pulls.get(repo, [])]
        if state == "all":
            return items
        return [p for p in items if p.get("state", "open") == state]

    def get_issue(self, repo: str, number: int) -> Optional[dict]:
        for item in self.issues.get(repo, []):
            if int(item.get("number", -1)) == int(number):
                return copy.deepcopy(item)
        for item in self.pulls.get(repo, []):
            if int(item.get("number", -1)) == int(number):
                copy_item = copy.deepcopy(item)
                copy_item["is_pull_request"] = True
                return copy_item
        return None

    def list_issue_comments(self, repo: str, number: int) -> List[dict]:
        key = "{}#{}".format(repo, number)
        return [copy.deepcopy(c) for c in self.comments.get(key, [])]

    def create_issue(self, repo: str, title: str, body: str) -> dict:
        raise GitHubPermissionError("snapshot client is read-only; cannot create issue in {}".format(repo))

    def update_issue(
        self,
        repo: str,
        number: int,
        *,
        title: Optional[str] = None,
        body: Optional[str] = None,
        state: Optional[str] = None,
        state_reason: Optional[str] = None,
    ) -> dict:
        raise GitHubPermissionError(
            "snapshot client is read-only; cannot update issue {}#{}".format(repo, number)
        )


class RestGitHubClient(GitHubClient):
    """Minimal stdlib GitHub REST API client (requires explicit token for writes)."""

    def __init__(
        self,
        token: Optional[str] = None,
        api_base: str = "https://api.github.com",
        timeout: int = 30,
        allow_writes: bool = False,
    ):
        self.token = token
        self.api_base = api_base.rstrip("/")
        self.timeout = timeout
        self.allow_writes = allow_writes

    def _request(self, method: str, path: str, payload: Optional[dict] = None) -> Tuple[int, Any, Dict[str, str]]:
        if method not in ("GET", "HEAD") and not self.allow_writes:
            raise GitHubPermissionError("write HTTP method {} blocked by read-only client".format(method))
        url = "{}{}".format(self.api_base, path)
        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "tensor4all-stack-reconcile/1",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if self.token:
            headers["Authorization"] = "Bearer {}".format(self.token)
        data = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8")
                body = json.loads(raw) if raw else None
                resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                return resp.status, body, resp_headers
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                pass
            if exc.code in (401, 403):
                raise GitHubPermissionError(
                    "GitHub API {} {} refused ({}): {}".format(method, path, exc.code, err_body),
                    status_code=exc.code,
                ) from exc
            if exc.code == 404:
                return 404, None, {}
            raise GitHubError(
                "GitHub API {} {} failed ({}): {}".format(method, path, exc.code, err_body),
                status_code=exc.code,
            ) from exc
        except (TimeoutError, urllib.error.URLError) as exc:
            reason = getattr(exc, "reason", exc)
            if isinstance(reason, TimeoutError) or "timed out" in str(exc).lower():
                raise GitHubTimeoutError("GitHub API {} {} timed out".format(method, path)) from exc
            raise GitHubError("GitHub API {} {} network error: {}".format(method, path, exc)) from exc

    def _paginated_get(self, path: str, max_pages: int = 10) -> List[dict]:
        results: List[dict] = []
        sep = "&" if "?" in path else "?"
        for page in range(1, max_pages + 1):
            status, body, _ = self._request("GET", "{}{}per_page=100&page={}".format(path, sep, page))
            if status == 404 or not isinstance(body, list):
                break
            results.extend(body)
            if len(body) < 100:
                break
        return results

    @staticmethod
    def _normalize_issue(raw: dict) -> dict:
        user = raw.get("user") or {}
        closed_by = raw.get("closed_by") or {}
        return {
            "number": int(raw["number"]),
            "title": raw.get("title") or "",
            "body": raw.get("body") or "",
            "state": raw.get("state") or "open",
            "author": user.get("login") or "",
            "closed_by": closed_by.get("login") if closed_by else None,
            "closed_at": raw.get("closed_at"),
            "created_at": raw.get("created_at"),
            "updated_at": raw.get("updated_at"),
            "labels": [lb.get("name") for lb in (raw.get("labels") or []) if isinstance(lb, dict) and lb.get("name")],
            "assignees": [a.get("login") for a in (raw.get("assignees") or []) if isinstance(a, dict) and a.get("login")],
            "html_url": raw.get("html_url") or "",
            "is_pull_request": "pull_request" in raw,
            "head_ref": (raw.get("head") or {}).get("ref") if isinstance(raw.get("head"), dict) else None,
        }

    def get_repository(self, repo: str) -> dict:
        status, body, _ = self._request("GET", "/repos/{}".format(repo))
        if status == 404 or not isinstance(body, dict):
            raise GitHubError("repository not found or inaccessible: {}".format(repo), status_code=404)
        return {
            "full_name": body.get("full_name", repo),
            "private": bool(body.get("private", False)),
            "default_branch": body.get("default_branch", "main"),
            "permissions": body.get("permissions") or {},
        }

    def check_write_permission(self, repo: str) -> Tuple[bool, str]:
        if not self.token:
            return False, "missing GITHUB_TOKEN for issues:write on {}".format(repo)
        if not self.allow_writes:
            return False, "client configured read-only"
        try:
            info = self.get_repository(repo)
        except GitHubPermissionError as exc:
            return False, str(exc)
        except GitHubError as exc:
            return False, str(exc)
        perms = info.get("permissions") or {}
        # Installation tokens may omit repo permissions dict; actual write calls still enforce 403.
        if perms and not any(perms.get(k) for k in ("admin", "maintain", "push", "triage")):
            return False, "token lacks write/issue permission on {}".format(repo)
        return True, "ok"

    def get_default_branch_sha(self, repo: str, branch: Optional[str] = None) -> Optional[str]:
        target_branch = branch
        if not target_branch:
            target_branch = self.get_repository(repo).get("default_branch", "main")
        status, body, _ = self._request(
            "GET", "/repos/{}/commits/{}".format(repo, urllib.parse.quote(target_branch, safe=""))
        )
        if status == 404 or not isinstance(body, dict):
            return None
        return body.get("sha")

    def list_issues(self, repo: str, state: str = "all") -> List[dict]:
        rows = self._paginated_get("/repos/{}/issues?state={}".format(repo, urllib.parse.quote(state)))
        return [self._normalize_issue(r) for r in rows if "pull_request" not in r]

    def list_pull_requests(self, repo: str, state: str = "open") -> List[dict]:
        rows = self._paginated_get("/repos/{}/pulls?state={}".format(repo, urllib.parse.quote(state)))
        result = []
        for r in rows:
            item = self._normalize_issue(r)
            item["is_pull_request"] = True
            result.append(item)
        return result

    def get_issue(self, repo: str, number: int) -> Optional[dict]:
        status, body, _ = self._request("GET", "/repos/{}/issues/{}".format(repo, int(number)))
        if status == 404 or not isinstance(body, dict):
            return None
        return self._normalize_issue(body)

    def list_issue_comments(self, repo: str, number: int) -> List[dict]:
        rows = self._paginated_get("/repos/{}/issues/{}/comments".format(repo, int(number)))
        return [
            {
                "id": r.get("id"),
                "author": (r.get("user") or {}).get("login") or "",
                "body": r.get("body") or "",
                "created_at": r.get("created_at"),
            }
            for r in rows
        ]

    def create_issue(self, repo: str, title: str, body: str) -> dict:
        _, created, _ = self._request(
            "POST",
            "/repos/{}/issues".format(repo),
            payload={"title": title, "body": body},
        )
        return self._normalize_issue(created)

    def update_issue(
        self,
        repo: str,
        number: int,
        *,
        title: Optional[str] = None,
        body: Optional[str] = None,
        state: Optional[str] = None,
        state_reason: Optional[str] = None,
    ) -> dict:
        payload: Dict[str, Any] = {}
        if title is not None:
            payload["title"] = title
        if body is not None:
            payload["body"] = body
        if state is not None:
            payload["state"] = state
        if state_reason is not None:
            payload["state_reason"] = state_reason
        _, updated, _ = self._request(
            "PATCH",
            "/repos/{}/issues/{}".format(repo, int(number)),
            payload=payload,
        )
        return self._normalize_issue(updated)


# ---------------------------------------------------------------------------
# Config, report and state loaders


def read_json_file(path: pathlib.Path, label: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ReconcileError("{} not found: {}".format(label, path), "missing_file") from exc
    except (OSError, ValueError) as exc:
        raise ReconcileError("cannot read {} {}: {}".format(label, path, exc), "invalid_json") from exc


def write_json_file(path: pathlib.Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def validate_config(raw: Any) -> dict:
    if not isinstance(raw, dict) or raw.get("schema") != SCHEMA:
        raise ReconcileError("notification config must be a JSON object with schema 1", "invalid_config")
    scopes = raw.get("scopes")
    if not isinstance(scopes, dict) or not scopes:
        raise ReconcileError("notification config requires non-empty 'scopes'", "invalid_config")
    for sname, scfg in scopes.items():
        if not isinstance(scfg, dict):
            raise ReconcileError("scope {} must be an object".format(sname), "invalid_config")
        vis = scfg.get("visibility")
        if vis not in ("public", "private"):
            raise ReconcileError("scope {} visibility must be public or private".format(sname), "invalid_config")
        if not isinstance(scfg.get("enrolled", False), bool):
            raise ReconcileError("scope {} enrolled must be boolean".format(sname), "invalid_config")
    trackers = raw.get("trackers", [])
    if not isinstance(trackers, list):
        raise ReconcileError("notification config 'trackers' must be a list", "invalid_config")
    return copy.deepcopy(raw)


def validate_report(raw: Any) -> dict:
    if not isinstance(raw, dict) or raw.get("schema") != SCHEMA or raw.get("kind") != "stack-audit":
        raise ReconcileError(
            "audit report must be a schema 1 JSON object with kind 'stack-audit'", "invalid_report"
        )
    if not isinstance(raw.get("decisions"), list):
        raise ReconcileError("audit report missing 'decisions' list", "invalid_report")
    if not isinstance(raw.get("run"), dict) or not raw["run"].get("time"):
        raise ReconcileError("audit report missing 'run.time'", "invalid_report")
    parse_utc(raw["run"]["time"], "report.run.time")
    return copy.deepcopy(raw)


def empty_state() -> dict:
    return {
        "schema": SCHEMA,
        "last_run_time_by_destination": {},
        "incidents": {},
    }


def load_state(path: Optional[pathlib.Path]) -> dict:
    if path is None or not path.exists():
        return empty_state()
    raw = read_json_file(path, "reconciler state")
    if not isinstance(raw, dict) or raw.get("schema") != SCHEMA:
        raise ReconcileError("reconciler state must have schema 1", "invalid_state")
    state = empty_state()
    state["last_run_time_by_destination"] = dict(raw.get("last_run_time_by_destination") or {})
    state["incidents"] = copy.deepcopy(raw.get("incidents") or {})
    return state


# ---------------------------------------------------------------------------
# Marker parsing and bot-owned section manipulation


def parse_issue_marker(body: str) -> Optional[dict]:
    """Extract the machine-readable stack-reconcile:v1 metadata from an issue body."""
    if not isinstance(body, str):
        return None
    matches = META_MARKER_RE.findall(body)
    if len(matches) != 1:
        return None
    try:
        meta = json.loads(matches[0])
    except ValueError:
        return None
    if not isinstance(meta, dict):
        return None
    if meta.get("schema") != SCHEMA or not isinstance(meta.get("incident_key"), str):
        return None
    return meta


def split_bot_section(body: str) -> Optional[Tuple[str, str, str]]:
    """Return (prefix, bot_inner, suffix) around bot-start / bot-end markers, or None."""
    if not isinstance(body, str):
        return None
    if body.count(BOT_START_MARKER) != 1 or body.count(BOT_END_MARKER) != 1:
        return None
    start_idx = body.index(BOT_START_MARKER)
    end_idx = body.index(BOT_END_MARKER)
    if end_idx < start_idx:
        return None
    prefix = body[:start_idx]
    inner = body[start_idx + len(BOT_START_MARKER) : end_idx]
    suffix = body[end_idx + len(BOT_END_MARKER) :]
    return prefix, inner, suffix


def _strip_meta_comment(text: str) -> str:
    return META_MARKER_RE.sub("", text).strip()


def compose_issue_body(
    meta: dict,
    bot_markdown: str,
    existing_body: Optional[str] = None,
) -> Tuple[str, bool]:
    """Compose an issue body while updating ONLY the bot-owned section.

    Returns ``(new_body, ok)``.  If ``existing_body`` is supplied and its markers
    are missing/corrupted or a human edited inside the bot-owned section, returns
    ``(existing_body, False)`` so human edits are never clobbered.
    """
    inner_clean = "\n" + bot_markdown.strip() + "\n"
    meta_out = dict(meta)
    meta_out["schema"] = SCHEMA
    meta_out["bot_section_sha256"] = sha256_text(inner_clean)
    meta_line = "<!-- {}:meta {} -->".format(MARKER_PREFIX, canonical_json(meta_out))

    if existing_body is None:
        return (
            "{meta}\n{start}{inner}{end}\n".format(
                meta=meta_line,
                start=BOT_START_MARKER,
                inner=inner_clean,
                end=BOT_END_MARKER,
            ),
            True,
        )

    existing_meta = parse_issue_marker(existing_body)
    parts = split_bot_section(existing_body)
    if existing_meta is None or parts is None:
        return existing_body, False
    prefix, old_inner, suffix = parts
    expected_sha = existing_meta.get("bot_section_sha256")
    if expected_sha and sha256_text(old_inner) != expected_sha:
        # Human edited inside the bot-owned section: refuse to overwrite.
        return existing_body, False

    # Replace only the meta comment and the bot-owned section; preserve prefix/suffix verbatim.
    if META_MARKER_RE.search(prefix):
        new_prefix = META_MARKER_RE.sub(lambda _: meta_line, prefix, count=1)
        new_suffix = suffix
    elif META_MARKER_RE.search(suffix):
        new_prefix = prefix
        new_suffix = META_MARKER_RE.sub(lambda _: meta_line, suffix, count=1)
    else:
        new_prefix = meta_line + "\n" + prefix
        new_suffix = suffix

    new_body = "{prefix}{start}{inner}{end}{suffix}".format(
        prefix=new_prefix,
        start=BOT_START_MARKER,
        inner=inner_clean,
        end=BOT_END_MARKER,
        suffix=new_suffix,
    )
    return new_body, True


def inspect_issue_touch_status(
    issue: dict,
    comments: Sequence[dict],
    automation_author: str,
    expected_key: str,
) -> Tuple[bool, List[str]]:
    """Return (is_untouched_bot_owned, reasons_if_touched)."""
    reasons: List[str] = []
    if issue.get("author") != automation_author:
        reasons.append("issue author {!r} is not automation author {!r}".format(
            issue.get("author"), automation_author
        ))
    body = issue.get("body") or ""
    meta = parse_issue_marker(body)
    if meta is None:
        reasons.append("missing or invalid reconcile marker")
    elif meta.get("incident_key") != expected_key:
        reasons.append("marker incident_key mismatch")
    parts = split_bot_section(body)
    if parts is None:
        reasons.append("missing bot-owned section markers")
    else:
        prefix, inner, suffix = parts
        if _strip_meta_comment(prefix) or _strip_meta_comment(suffix):
            reasons.append("human text present outside bot-owned section")
        if meta is not None:
            expected_sha = meta.get("bot_section_sha256")
            if expected_sha and sha256_text(inner) != expected_sha:
                reasons.append("bot-owned section was modified")
            expected_title = meta.get("bot_title")
            if expected_title and issue.get("title") != expected_title:
                reasons.append("issue title was edited")
    if issue.get("assignees"):
        reasons.append("issue has assignees")
    if issue.get("labels"):
        reasons.append("issue has labels ({})".format(", ".join(sorted(issue["labels"]))))
    human_comments = [c for c in comments if c.get("author") != automation_author]
    if human_comments:
        reasons.append("issue has {} human comment(s)".format(len(human_comments)))
    return len(reasons) == 0, reasons


# ---------------------------------------------------------------------------
# Incident identity, grouping and fingerprinting


def _normalize_blocking_edge(decision: dict) -> Optional[str]:
    """Return a version-free blocking parent edge like 'colmat->threadteam' if present."""
    ev = decision.get("evidence") or {}
    raw_edge = ev.get("blocking_edge")
    if isinstance(raw_edge, str) and "->" in raw_edge:
        left, right = [part.strip() for part in raw_edge.split("->", 1)]
        left_pkg = left.split("@", 1)[0].strip()
        right_pkg = right.split("@", 1)[0].strip()
        if left_pkg and right_pkg:
            return "{}->{}".format(left_pkg, right_pkg)
    return None


def compute_incident_key(
    visibility: str,
    decision: dict,
) -> Tuple[str, str, str]:
    """Return (incident_class, stable_key, visible_incident_id).

    Explicitly excludes changing SHAs, detected versions, run times and machine paths.
    """
    reason = decision.get("reason_code") or ""
    inc_class = ACTIONABLE_REASON_TO_CLASS.get(reason)
    if not inc_class:
        raise ReconcileError("non-actionable decision passed to key builder: {}".format(reason))
    pkg = decision.get("managed_name") or "none"
    policy_id = decision.get("policy_id") or decision.get("waiver") or "none"
    cause = "none"
    if inc_class == "resolution_failure":
        # Independent failure without a common managed package cause: key by consumer + root.
        cause = "consumer={}:root={}".format(
            decision.get("consumer") or "unknown",
            decision.get("root") or ".",
        )
    elif reason == "missing_parent" and policy_id == "none":
        edge = _normalize_blocking_edge(decision)
        if edge:
            cause = "edge={}".format(edge)
        else:
            cause = "consumer={}:root={}".format(
                decision.get("consumer") or "unknown",
                decision.get("root") or ".",
            )
    stable_key = "{ver}|scope={vis}|class={cls}|pkg={pkg}|policy={pol}|cause={cause}".format(
        ver=KEY_VERSION,
        vis=visibility,
        cls=inc_class,
        pkg=pkg,
        pol=policy_id,
        cause=cause,
    )
    inc_id = "INC-{}".format(sha256_text(stable_key)[:12].upper())
    return inc_class, stable_key, inc_id


def compute_incident_fingerprint(incident: dict) -> str:
    """Normalized material fingerprint of an incident (excludes run time, run URL, unchanged SHAs)."""
    rows = []
    for dec in incident["decisions"]:
        ev = dec.get("evidence") or {}
        baseline = dec.get("baseline") or {}
        rows.append(
            {
                "consumer": dec.get("consumer"),
                "root": dec.get("root"),
                "configuration": dec.get("configuration"),
                "target": dec.get("target"),
                "baseline_kind": baseline.get("kind"),
                "baseline_published": baseline.get("value") if baseline.get("kind") == "published" else None,
                "status": dec.get("status"),
                "reason_code": dec.get("reason_code"),
                "managed_name": dec.get("managed_name"),
                "canonical_ids": sorted(dec.get("canonical_ids") or []),
                "policy_id": dec.get("policy_id"),
                "waiver": dec.get("waiver"),
                "proposed_version_set": {
                    k: sorted(v) for k, v in sorted((dec.get("proposed_version_set") or {}).items())
                },
                "blocking_edge": ev.get("blocking_edge"),
                "next_prerequisite": ev.get("next_prerequisite"),
                "target_requirement": ev.get("target"),
                "verification_level": dec.get("verification_level"),
                "next_action": dec.get("next_action"),
            }
        )
    rows.sort(
        key=lambda r: (
            r["consumer"] or "",
            r["root"] or "",
            r["configuration"] or "",
            r["baseline_kind"] or "",
            r["reason_code"] or "",
        )
    )
    payload = {
        "incident_key": incident["incident_key"],
        "rows": rows,
        "related_trackers": sorted(t["url"] for t in incident.get("related_trackers", [])),
    }
    return sha256_value(payload)


def _affected_scopes_from_decisions(decisions: Sequence[dict]) -> Tuple[List[str], List[str]]:
    locked_scopes = set()
    published_scopes = set()
    for dec in decisions:
        cid = dec.get("consumer")
        cfg = dec.get("configuration")
        if not cid or not cfg:
            continue
        scope_key = "{}:{}".format(cid, cfg)
        if (dec.get("baseline") or {}).get("kind") == "published":
            published_scopes.add(scope_key)
        else:
            locked_scopes.add(scope_key)
    return sorted(locked_scopes), sorted(published_scopes)


def group_actionable_incidents(
    report: dict,
    visibility: str,
    private_terms: Sequence[str] = (),
) -> List[dict]:
    """Group actionable decisions from a #198 report into consolidated incidents."""
    groups: Dict[str, dict] = {}
    frozen_consumers = {
        c["id"]: c for c in (report.get("frozen") or {}).get("consumers", []) if isinstance(c, dict) and c.get("id")
    }
    for dec in report.get("decisions", []):
        if dec.get("status") != "actionable":
            continue
        reason = dec.get("reason_code") or ""
        if reason not in ACTIONABLE_REASON_TO_CLASS:
            continue
        inc_class, stable_key, inc_id = compute_incident_key(visibility, dec)
        group = groups.get(stable_key)
        if group is None:
            group = {
                "incident_key": stable_key,
                "incident_id": inc_id,
                "incident_class": inc_class,
                "visibility": visibility,
                "canonical_package": dec.get("managed_name"),
                "policy_id": dec.get("policy_id") or dec.get("waiver"),
                "decisions": [],
                "consumers": set(),
                "consumer_shas": {},
                "consumer_repos": {},
                "related_trackers": [],
            }
            groups[stable_key] = group
        sanitized_dec = sanitize_value(dec, private_terms=private_terms, neutralize_mentions=False)
        group["decisions"].append(sanitized_dec)
        cid = dec.get("consumer")
        if cid:
            group["consumers"].add(cid)
            if dec.get("consumer_sha") and (dec.get("baseline") or {}).get("kind") == "git":
                group["consumer_shas"][cid] = dec["consumer_sha"]
            fc = frozen_consumers.get(cid)
            if fc and fc.get("repository"):
                group["consumer_repos"][cid] = fc["repository"]

    result = []
    for key in sorted(groups):
        grp = groups[key]
        grp["consumers"] = sorted(grp["consumers"])
        locked_scopes, pub_scopes = _affected_scopes_from_decisions(grp["decisions"])
        grp["affected_scopes"] = locked_scopes
        grp["affected_published"] = pub_scopes
        grp["fingerprint"] = compute_incident_fingerprint(grp)
        result.append(grp)
    return result


# ---------------------------------------------------------------------------
# Tracker matching, deduplication and ambiguity detection


def _repo_from_url(repo_url: Optional[str]) -> Optional[str]:
    if not isinstance(repo_url, str) or not repo_url:
        return None
    m = re.search(r"github\.com[:/]([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:\.git)?/?$", repo_url.strip())
    return m.group(1) if m else None


def resolve_consumer_repo(consumer_id: str, scope_cfg: dict, report: dict) -> Optional[str]:
    mapped = (scope_cfg.get("consumer_repositories") or {}).get(consumer_id)
    if isinstance(mapped, str) and "/" in mapped:
        return mapped
    for fc in (report.get("frozen") or {}).get("consumers", []):
        if fc.get("id") == consumer_id:
            parsed = _repo_from_url(fc.get("repository"))
            if parsed:
                return parsed
    return None


def _tracker_matches_incident(tracker: dict, incident: dict) -> Tuple[bool, str]:
    """Return (matches, coverage_kind: 'full' | 'partial' | 'none')."""
    if tracker.get("visibility", "public") != incident["visibility"]:
        return False, "none"
    explicit_key = tracker.get("incident_key")
    if explicit_key:
        if explicit_key == incident["incident_key"]:
            return True, "full"
        return False, "none"
    match = tracker.get("match") or {}
    classes = match.get("incident_classes") or []
    if incident["incident_class"] not in classes:
        return False, "none"
    packages = match.get("packages") or []
    if packages and "*" not in packages:
        if incident.get("canonical_package") not in packages:
            return False, "none"
    policy_ids = match.get("policy_ids") or []
    if policy_ids and "*" not in policy_ids:
        if incident.get("policy_id") not in policy_ids:
            return False, "none"
    consumers = match.get("consumers") or ["*"]
    inc_consumers = set(incident["consumers"])
    if "*" in consumers:
        return True, "full"
    covered = inc_consumers.intersection(set(consumers))
    if not covered:
        return False, "none"
    if covered == inc_consumers:
        return True, "full"
    return True, "partial"


def match_reviewed_trackers(
    incident: dict,
    trackers: Sequence[dict],
    client: GitHubClient,
) -> dict:
    """Re-read live state of candidate reviewed trackers and classify matches."""
    full_matches: List[dict] = []
    partial_matches: List[dict] = []
    closed_matches: List[dict] = []
    for tracker in trackers:
        matched, cov = _tracker_matches_incident(tracker, incident)
        if not matched:
            continue
        repo = tracker.get("repo")
        number = tracker.get("number")
        live = None
        read_failed = False
        if repo and number is not None:
            try:
                live = client.get_issue(repo, int(number))
            except GitHubError:
                read_failed = True
        if read_failed:
            live_state = "unreadable"
        elif isinstance(live, dict):
            live_state = live.get("state") or "open"
        else:
            live_state = "not_found"
        entry = {
            "id": tracker.get("id"),
            "repo": repo,
            "number": number,
            "kind": tracker.get("kind", "issue"),
            "role": tracker.get("role", "incident"),
            "url": (live or {}).get("html_url") or tracker.get("url") or "https://github.com/{}/issues/{}".format(repo, number),
            "state": live_state,
            "coverage": cov,
            "consumers": (tracker.get("match") or {}).get("consumers", ["*"]),
            "note": tracker.get("note", ""),
        }
        allow_closed = bool((tracker.get("match") or {}).get("allow_closed", False))
        if live_state in ("closed", "not_found") and not allow_closed:
            closed_matches.append(entry)
            continue
        if cov == "full":
            full_matches.append(entry)
        else:
            partial_matches.append(entry)
    return {
        "full": full_matches,
        "partial": partial_matches,
        "closed": closed_matches,
    }


def _text_mentions_package(text: str, pkg: Optional[str]) -> bool:
    if not pkg or pkg == "none":
        return False
    return re.search(r"(?<![A-Za-z0-9_-]){}(?![A-Za-z0-9_-])".format(re.escape(pkg)), text, re.IGNORECASE) is not None


def _text_matches_incident_class(text: str, inc_class: str) -> bool:
    low = text.lower()
    if inc_class == "split":
        return any(word in low for word in ("split", "duplicate", "single-version", "two published", "multiple version"))
    if inc_class == "overdue_migration":
        return any(word in low for word in ("migration", "bump", "upgrade", "update"))
    if inc_class == "mandatory_minimum":
        return any(word in low for word in ("minimum", "required fix", "floor", "bump", "update"))
    if inc_class == "expired_waiver":
        return any(word in low for word in ("waiver", "exception", "expired"))
    if inc_class == "resolution_failure":
        return any(word in low for word in ("resolution", "resolve", "cargo lock", "metadata"))
    return False


def find_unmapped_human_matches(
    incident: dict,
    destination: str,
    scope_cfg: dict,
    report: dict,
    dest_open_issues: Sequence[dict],
    client: GitHubClient,
    automation_author: str,
    known_tracker_urls: Iterable[str],
) -> List[dict]:
    """Find open unmapped human issues or matching update PRs that cover the incident."""
    known = set(known_tracker_urls)
    matches: List[dict] = []
    pkg = incident.get("canonical_package")
    policy_id = incident.get("policy_id")
    inc_id = incident["incident_id"]
    inc_key = incident["incident_key"]
    inc_class = incident["incident_class"]

    def check_item(repo: str, item: dict, kind: str, scope_covers_all: bool) -> None:
        if item.get("state", "open") != "open":
            return
        if item.get("author") == automation_author and parse_issue_marker(item.get("body") or "") is not None:
            return
        url = item.get("html_url") or "https://github.com/{}/{}/{}".format(
            repo, "pull" if kind == "pr" else "issues", item.get("number")
        )
        if url in known:
            return
        combined = "{}\n{}\n{}".format(
            item.get("title") or "",
            item.get("body") or "",
            item.get("head_ref") or "",
        )
        direct_ref = inc_id in combined or inc_key in combined or (policy_id and policy_id in combined)
        if kind == "pr":
            pkg_hit = _text_mentions_package(combined, pkg)
            pr_action = any(
                w in combined.lower()
                for w in ("bump", "update", "migrate", "migration", "fix", "split", "upgrade", "deps")
            )
            matched = bool(direct_ref or (pkg_hit and pr_action))
        else:
            pkg_hit = _text_mentions_package(combined, pkg)
            cls_hit = _text_matches_incident_class(combined, inc_class)
            consumer_hit = all(c.lower() in combined.lower() for c in incident["consumers"]) if len(incident["consumers"]) == 1 else any(
                c.lower() in combined.lower() for c in incident["consumers"]
            )
            if inc_class == "resolution_failure":
                matched = bool(direct_ref or (cls_hit and consumer_hit))
            else:
                matched = bool(direct_ref or (pkg_hit and cls_hit and (scope_covers_all or consumer_hit)))
        if matched and scope_covers_all:
            matches.append(
                {
                    "repo": repo,
                    "number": item.get("number"),
                    "kind": kind,
                    "title": item.get("title") or "",
                    "author": item.get("author") or "",
                    "url": url,
                }
            )

    # Check open human issues & PRs in destination.
    for issue in dest_open_issues:
        check_item(destination, issue, "issue", scope_covers_all=True)
    try:
        dest_prs = client.list_pull_requests(destination, state="open")
    except GitHubError:
        dest_prs = []
    for pr in dest_prs:
        check_item(destination, pr, "pr", scope_covers_all=True)

    # When a single consumer is affected, check open human issues & matching update PRs in that consumer repo.
    if len(incident["consumers"]) == 1:
        consumer_repo = resolve_consumer_repo(incident["consumers"][0], scope_cfg, report)
        if consumer_repo and consumer_repo != destination:
            try:
                c_issues = client.list_issues(consumer_repo, state="open")
            except GitHubError:
                c_issues = []
            for issue in c_issues:
                check_item(consumer_repo, issue, "issue", scope_covers_all=True)
            try:
                c_prs = client.list_pull_requests(consumer_repo, state="open")
            except GitHubError:
                c_prs = []
            for pr in c_prs:
                check_item(consumer_repo, pr, "pr", scope_covers_all=True)

    matches.sort(key=lambda m: (m["repo"], m["kind"], int(m["number"] or 0)))
    return matches


# ---------------------------------------------------------------------------
# Required issue content & provenance rendering


def _infer_next_repo(incident: dict, scope_cfg: dict, report: dict) -> str:
    """Identify the next repository to act in publication/consumer order."""
    prereqs = []
    for dec in incident["decisions"]:
        ev = dec.get("evidence") or {}
        if ev.get("next_prerequisite"):
            prereqs.append(str(ev["next_prerequisite"]))
    if prereqs:
        return "upstream prerequisite: {}".format(", ".join(sorted(set(prereqs))))
    repos = []
    for cid in incident["consumers"]:
        repo = resolve_consumer_repo(cid, scope_cfg, report)
        repos.append(repo or cid)
    return ", ".join(sorted(set(repos))) or "maintainer triage"


def render_incident_title(incident: dict, private_terms: Sequence[str] = ()) -> str:
    cls = incident["incident_class"]
    pkg = incident.get("canonical_package") or "dependency"
    consumers = incident["consumers"]
    if len(consumers) == 1:
        consumer_part = consumers[0]
    elif len(consumers) <= 3:
        consumer_part = "{} consumers ({})".format(len(consumers), ", ".join(consumers))
    else:
        consumer_part = "{} consumers ({}, ...)".format(len(consumers), ", ".join(consumers[:2]))

    reasons = {d.get("reason_code") for d in incident["decisions"]}
    if cls == "split":
        if "confirmed_source_split" in reasons:
            detail = "multiple sources"
        elif reasons == {"stale_published_downstream"}:
            detail = "stale published downstream"
        else:
            detail = "two published release lines"
        raw = "[stack] {} split in {} — {}".format(pkg, consumer_part, detail)
    elif cls == "overdue_migration":
        pol = incident.get("policy_id")
        if "missing_parent" in reasons:
            detail = "blocked on upstream prerequisite"
        else:
            detail = "overdue migration"
        suffix = " ({})".format(pol) if pol else ""
        raw = "[stack] {} {}{} in {}".format(pkg, detail, suffix, consumer_part)
    elif cls == "mandatory_minimum":
        pol = incident.get("policy_id")
        suffix = " ({})".format(pol) if pol else ""
        raw = "[stack] {} missed mandatory minimum{} in {}".format(pkg, suffix, consumer_part)
    elif cls == "expired_waiver":
        pol = incident.get("policy_id")
        suffix = " ({})".format(pol) if pol else ""
        raw = "[stack] {} expired identity waiver{} in {}".format(pkg, suffix, consumer_part)
    elif cls == "resolution_failure":
        root = (incident["decisions"][0].get("root") if incident["decisions"] else ".") or "."
        raw = "[stack] confirmed resolution failure in {} ({})".format(consumer_part, root)
    else:
        raw = "[stack] {} incident in {}".format(pkg, consumer_part)
    return redact_text(raw, private_terms=private_terms, neutralize_mentions=False)


def render_provenance_footer(
    provenance_cfg: dict,
    run: dict,
    destination: str,
    target_issue_url: Optional[str] = None,
    private_terms: Sequence[str] = (),
) -> str:
    """Render visible Provenance footer conforming to tensor4all-agent-rules common/provenance.md."""
    agent = provenance_cfg.get("agent") or "stack-notifications"
    account = provenance_cfg.get("account") or "github-actions[bot]"
    rendering = provenance_cfg.get("rendering") or "deterministic-template"
    model = provenance_cfg.get("model")
    human_requested = bool(provenance_cfg.get("human_requested", False))
    human_reviewed = bool(provenance_cfg.get("human_reviewed", False))
    trigger = run.get("trigger") or "manual"
    run_url = run.get("url")
    run_time = run.get("time") or format_utc(datetime.now(timezone.utc))
    target_link = target_issue_url or "https://github.com/{}/issues".format(destination)

    if rendering == "deterministic-template" and not model:
        author_phrase = (
            "generated by deterministic template rendering (`scripts/stack/reconcile.py`, "
            "no AI/LLM model used) via `{agent}` on account `{account}`"
        ).format(agent=agent, account=account)
    else:
        model_label = "`{}`".format(model) if model else "unavailable (not supplied by execution environment)"
        author_phrase = (
            "written by AI (model: {model_label}) via `{agent}` on account `{account}`"
        ).format(model_label=model_label, agent=agent, account=account)

    if human_requested and human_reviewed:
        review_phrase = "on a human request; human-reviewed"
    elif human_requested:
        review_phrase = "on a human request; the final text was not separately human-reviewed"
    else:
        review_phrase = "**not** on a human request for this specific post; not human-reviewed"

    trigger_detail = "automated `{}` trigger".format(trigger)
    if run_url:
        trigger_detail += " ([audit run]({}))".format(run_url)
    trigger_detail += " targeting [{}]({})".format(destination, target_link)

    footer = (
        "> **Provenance** — {author_phrase}, {review_phrase}: {trigger_detail}. "
        "Timestamp: `{run_time}` (UTC). Review it before relying on it."
    ).format(
        author_phrase=author_phrase,
        review_phrase=review_phrase,
        trigger_detail=trigger_detail,
        run_time=run_time,
    )
    return redact_text(footer, private_terms=private_terms, neutralize_mentions=True)


def render_incident_body(
    incident: dict,
    report: dict,
    scope_cfg: dict,
    destination: str,
    provenance_cfg: dict,
    target_issue_url: Optional[str] = None,
    recovery_evidence: Optional[dict] = None,
    private_terms: Sequence[str] = (),
) -> str:
    """Render the complete bot-owned Markdown body for an incident issue."""
    run = report["run"]
    frozen = report.get("frozen") or {}
    pkg = incident.get("canonical_package") or "(none)"
    next_repo = _infer_next_repo(incident, scope_cfg, report)

    lines: List[str] = []
    status_label = "recovered (verified clean)" if recovery_evidence else "active (actionable)"
    lines.append(
        "**Incident ID:** `{id}` | **Class:** `{cls}` | **Package:** `{pkg}` | **Status:** {st}".format(
            id=incident["incident_id"],
            cls=incident["incident_class"],
            pkg=escape_md_cell(pkg, private_terms),
            st=status_label,
        )
    )
    if incident.get("policy_id"):
        lines.append("**Policy / Waiver ID:** `{}`".format(escape_md_cell(str(incident["policy_id"]), private_terms)))
    lines.append("")

    # Effect (factual, no unverified numerical claims).
    lines.append("## Effect")
    lines.append("")
    if recovery_evidence:
        lines.append(
            "Previously reported dependency incident `{id}` has cleared across all previously affected "
            "configurations and required published artifacts in {n} consecutive complete clean scheduled scans "
            "at least {h} hours apart.".format(
                id=incident["incident_id"],
                n=len(recovery_evidence.get("clean_scans", [])),
                h=recovery_evidence.get("min_interval_hours", 24),
            )
        )
    elif incident["incident_class"] == "split":
        lines.append(
            "Multiple instances of managed package `{pkg}` are present simultaneously in the active dependency "
            "graph of {n} affected consumer(s). Duplicate instances break single-version type/identity unification "
            "across the stack. (This report checks dependency graph identity only and makes no claim of numerical "
            "or runtime damage without separate test evidence.)".format(
                pkg=escape_md_cell(pkg, private_terms),
                n=len(incident["consumers"]),
            )
        )
    elif incident["incident_class"] == "overdue_migration":
        lines.append(
            "Reviewed policy `{pol}` for `{pkg}` is overdue and still unsatisfied in {n} affected consumer(s). "
            "No automatic dependency bump or PR has been created.".format(
                pol=escape_md_cell(str(incident.get("policy_id") or "unspecified"), private_terms),
                pkg=escape_md_cell(pkg, private_terms),
                n=len(incident["consumers"]),
            )
        )
    elif incident["incident_class"] == "mandatory_minimum":
        lines.append(
            "Reviewed mandatory minimum `{pol}` for `{pkg}` is missed in {n} affected consumer(s). "
            "No automatic dependency bump or PR has been created.".format(
                pol=escape_md_cell(str(incident.get("policy_id") or "unspecified"), private_terms),
                pkg=escape_md_cell(pkg, private_terms),
                n=len(incident["consumers"]),
            )
        )
    elif incident["incident_class"] == "expired_waiver":
        lines.append(
            "Reviewed identity exception `{pol}` for `{pkg}` has expired while the split remains active."
            .format(
                pol=escape_md_cell(str(incident.get("policy_id") or "unspecified"), private_terms),
                pkg=escape_md_cell(pkg, private_terms),
            )
        )
    else:
        lines.append(
            "Confirmed dependency resolution failure reproduced independently twice under declared supported inputs."
        )
    lines.append("")

    # Affected consumers & configurations table.
    lines.append("## Affected consumers and configurations")
    lines.append("")
    lines.append("| Consumer | Root | Configuration | Target | Baseline | Status / Reason | Next repo to act |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    if incident["decisions"]:
        for dec in incident["decisions"]:
            bl = dec.get("baseline") or {}
            bl_text = "{} `{}`".format(
                bl.get("kind", "git"),
                (str(bl.get("value", ""))[:12] if bl.get("kind") == "git" else str(bl.get("value", ""))),
            )
            ev = dec.get("evidence") or {}
            dec_next = ev.get("next_prerequisite") or resolve_consumer_repo(dec.get("consumer", ""), scope_cfg, report) or dec.get("consumer", "")
            lines.append(
                "| {c} | `{r}` | `{cfg}` | `{tgt}` | {bl} | `{st}` / `{rc}` | `{nxt}` |".format(
                    c=escape_md_cell(str(dec.get("consumer", "")), private_terms),
                    r=escape_md_cell(str(dec.get("root", ".")), private_terms),
                    cfg=escape_md_cell(str(dec.get("configuration", "")), private_terms),
                    tgt=escape_md_cell(str(dec.get("target", "")), private_terms),
                    bl=escape_md_cell(bl_text, private_terms),
                    st=escape_md_cell(str(dec.get("status", "")), private_terms),
                    rc=escape_md_cell(str(dec.get("reason_code", "")), private_terms),
                    nxt=escape_md_cell(str(dec_next), private_terms),
                )
            )
    else:
        lines.append("| (all previously affected configurations verified clean) | - | - | - | - | `clean` | none |")
    lines.append("")

    # Current vs required IDs.
    lines.append("## Current vs required IDs")
    lines.append("")
    all_ids = sorted({cid for d in incident["decisions"] for cid in (d.get("canonical_ids") or [])})
    current_vers = sorted({
        "{}@{}".format(d.get("managed_name") or pkg, v)
        for d in incident["decisions"]
        for v in ((d.get("evidence") or {}).get("current_versions") or [])
    })
    targets = sorted({
        canonical_json((d.get("evidence") or {}).get("target"))
        for d in incident["decisions"]
        if (d.get("evidence") or {}).get("target") is not None
    })
    if all_ids:
        lines.append("- **Observed canonical IDs:** " + ", ".join("`{}`".format(escape_md_cell(i, private_terms)) for i in all_ids))
    elif current_vers:
        lines.append("- **Observed locked versions:** " + ", ".join("`{}`".format(escape_md_cell(v, private_terms)) for v in current_vers))
    else:
        lines.append("- **Observed canonical IDs:** none currently active")
    if targets:
        lines.append("- **Required target / minimum:** " + ", ".join("`{}`".format(escape_md_cell(t, private_terms)) for t in targets))
    else:
        lines.append("- **Required ID:** single unified canonical ID per managed package across active graph")
    lines.append("")

    # Shortest dependency paths & parent requirements.
    lines.append("## Shortest dependency paths and parent requirements")
    lines.append("")
    path_lines: List[str] = []
    for dec in incident["decisions"]:
        c_label = "{}:{}".format(dec.get("consumer"), dec.get("configuration"))
        for path in dec.get("constraint_paths") or []:
            rendered = " -> ".join(str(p) for p in path)
            path_lines.append("[{}] {}".format(c_label, rendered))
        ev = dec.get("evidence") or {}
        if ev.get("blocking_edge"):
            path_lines.append(
                "[{}] blocking edge: {} (published {}, requirement: {})".format(
                    c_label,
                    ev.get("blocking_edge"),
                    ev.get("published_version"),
                    ev.get("blocked_by"),
                )
            )
        if ev.get("errors"):
            for err in ev["errors"][:3]:
                path_lines.append("[{}] error: {}".format(c_label, err))
    if path_lines:
        lines.append(quote_diagnostic_block("\n".join(sorted(set(path_lines))), private_terms=private_terms))
    else:
        lines.append("- No active conflicting dependency paths.")
    lines.append("")

    # Candidate group or upstream blocker.
    lines.append("## Candidate fix group or upstream blocker")
    lines.append("")
    proposed_sets = [
        (d.get("consumer"), d.get("configuration"), d.get("proposed_version_set"), d.get("verification_level"))
        for d in incident["decisions"]
        if d.get("proposed_version_set")
    ]
    blockers = sorted({
        (
            str((d.get("evidence") or {}).get("blocking_edge") or ""),
            str((d.get("evidence") or {}).get("published_version") or ""),
            str((d.get("evidence") or {}).get("next_prerequisite") or ""),
        )
        for d in incident["decisions"]
        if (d.get("evidence") or {}).get("blocking_edge") or (d.get("evidence") or {}).get("next_prerequisite")
    })
    if proposed_sets:
        for cid, cfg, pset, vlevel in proposed_sets:
            rendered_set = ", ".join("{}={}".format(k, ",".join(v)) for k, v in sorted(pset.items()))
            lines.append(
                "- `{c}:{cfg}` candidate coordinated version set: `{s}` (verification level: `{v}`).".format(
                    c=escape_md_cell(str(cid), private_terms),
                    cfg=escape_md_cell(str(cfg), private_terms),
                    s=escape_md_cell(rendered_set, private_terms),
                    v=escape_md_cell(str(vlevel), private_terms),
                )
            )
        lines.append(
            "- **Verification boundary:** a suggested version set that resolved (`resolution` or `resolver+checker`) "
            "is **not** a tested fix; compilation, unit/integration tests, numerical checks and published adoption "
            "have not been run by this workflow."
        )
    elif blockers:
        for edge, pub_ver, prereq in blockers:
            lines.append(
                "- Upstream blocker: edge `{edge}` (published `{pub}`) — next upstream prerequisite: `{prereq}`.".format(
                    edge=escape_md_cell(edge, private_terms),
                    pub=escape_md_cell(pub_ver, private_terms),
                    prereq=escape_md_cell(prereq, private_terms),
                )
            )
    else:
        lines.append("- No simulated coordinated version set available; inspect constraint paths above.")
    lines.append("- **Next repository to act:** `{}`".format(escape_md_cell(next_repo, private_terms)))
    lines.append("")

    # What was actually verified.
    lines.append("## What was actually verified")
    lines.append("")
    vlevels = sorted({str(d.get("verification_level", "unknown")) for d in incident["decisions"]}) or ["checker"]
    lines.append("- Verification level(s) reported by audit: `{}`".format(", ".join(vlevels)))
    lines.append("- Cargo version: `{}`".format(escape_md_cell(str(frozen.get("cargo_version") or "unknown"), private_terms)))
    lines.append("- Frozen registry digest: `{}`".format(escape_md_cell(str(frozen.get("registry_digest") or "unknown"), private_terms)))
    lines.append("- Frozen policy digest: `{}`".format(escape_md_cell(str(frozen.get("policy_digest") or "unknown"), private_terms)))
    lines.append("- Frozen inventory digest: `{}`".format(escape_md_cell(str(frozen.get("inventory_digest") or "unknown"), private_terms)))
    lines.append("- Frozen checker digest: `{}`".format(escape_md_cell(str(frozen.get("checker_digest") or "unknown"), private_terms)))
    lines.append(
        "- **Not verified here:** compilation, test suites, numerical accuracy, performance, and downstream publication."
    )
    lines.append("")

    # Reproduction command.
    lines.append("## Reproduction command")
    lines.append("")
    repro_cmds = [
        "python3 scripts/stack/audit.py --config <frozen-config.json> --requirements stack/requirements.json --mode manual --format json"
    ]
    if pkg != "(none)":
        repro_cmds.append("cargo tree --locked -i {}".format(pkg))
    lines.append(quote_diagnostic_block("\n".join(repro_cmds), private_terms=private_terms))
    lines.append("")

    # Pinned evidence links.
    lines.append("## Pinned evidence links")
    lines.append("")
    if run.get("url"):
        lines.append("- Audit run: {}".format(redact_text(str(run["url"]), private_terms=private_terms)))
    else:
        lines.append("- Audit run time (UTC): `{}` (trigger: `{}`)".format(run.get("time"), run.get("trigger")))
    for cid in incident["consumers"]:
        repo = resolve_consumer_repo(cid, scope_cfg, report)
        sha = incident["consumer_shas"].get(cid)
        if repo and sha:
            lines.append("- `{}` @ [`{}`](https://github.com/{}/tree/{})".format(
                escape_md_cell(cid, private_terms), sha[:12], repo, sha
            ))
    for trk in incident.get("related_trackers", []):
        lines.append(
            "- Related tracker ({role}): [{repo}#{num}]({url})".format(
                role=escape_md_cell(str(trk.get("role", "tracker")), private_terms),
                repo=escape_md_cell(str(trk.get("repo", "")), private_terms),
                num=trk.get("number"),
                url=trk.get("url"),
            )
        )
    lines.append("")

    # Recovery evidence when closing.
    if recovery_evidence:
        lines.append("## Recovery evidence")
        lines.append("")
        for scan in recovery_evidence.get("clean_scans", []):
            url_part = " ({})".format(scan["run_url"]) if scan.get("run_url") else ""
            lines.append(
                "- Complete clean scheduled scan (`{trig}`) at `{tm}`{url}".format(
                    trig=scan.get("trigger"), tm=scan.get("run_time"), url=url_part
                )
            )
        lines.append(
            "- Verified previously affected scopes: {}".format(
                ", ".join("`{}`".format(s) for s in recovery_evidence.get("verified_scopes", [])) or "(none)"
            )
        )
        if recovery_evidence.get("verified_published"):
            lines.append(
                "- Verified published probes: {}".format(
                    ", ".join("`{}`".format(s) for s in recovery_evidence.get("verified_published", []))
                )
            )
        lines.append("")

    # Closure checklist.
    lines.append("## Closure checklist")
    lines.append("")
    lines.append("- [ ] Confirm upstream prerequisite or coordinated version set is published and resolves cleanly.")
    lines.append("- [ ] Verify single-version check (`cargo tree --locked -i {}`) passes on all affected consumers and configurations.".format(
        escape_md_cell(pkg, private_terms)
    ))
    lines.append("- [ ] Run affected consumer build and test gates (resolution alone is not a tested fix).")
    if incident.get("affected_published"):
        lines.append("- [ ] Verify fresh published-version downstream probe resolves without splits.")
    lines.append(
        "- [ ] Untouched bot-owned incidents auto-close after two consecutive complete clean scheduled scans >= 24h apart covering all previously affected configurations and required published artifacts."
    )
    lines.append("")

    # Provenance footer.
    lines.append("---")
    lines.append("")
    lines.append(
        render_provenance_footer(
            provenance_cfg,
            run,
            destination,
            target_issue_url=target_issue_url,
            private_terms=private_terms,
        )
    )
    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# Recovery & clean-coverage checks


def _env_notifications_disabled() -> bool:
    return os.environ.get("STACK_NOTIFICATIONS_DISABLED", "").strip().lower() in ("1", "true", "yes")


def _report_proves_scopes_clean(
    report: dict,
    required_locked: Sequence[str],
    required_published: Sequence[str],
    incident_pkg: Optional[str],
    affected_consumers: Sequence[str],
) -> Tuple[bool, List[str]]:
    """Verify whether a report proves all previously affected configs & published artifacts clean.

    Unknown, skipped (unchanged), disappeared, or excepted (waived_split) rows NEVER prove recovery.
    """
    reasons: List[str] = []
    if not report.get("complete"):
        reasons.append("audit report is incomplete")
    missing = (report.get("scopes") or {}).get("missing") or []
    if missing:
        reasons.append("report has {} missing scope(s)".format(len(missing)))
    unchanged = {
        "{}:{}".format(s.get("consumer"), s.get("configuration"))
        for s in ((report.get("scopes") or {}).get("unchanged") or [])
    }
    tested_locked_clean = {
        "{}:{}".format(item.get("consumer"), item.get("configuration"))
        for item in ((report.get("coverage") or {}).get("tested") or [])
        if item.get("kind") == "locked" and item.get("state") == "clean"
    }
    tested_pub_clean = {
        "{}:{}".format(item.get("consumer"), item.get("configuration"))
        for item in ((report.get("coverage") or {}).get("tested") or [])
        if item.get("kind") == "published_probe" and item.get("state") == "clean"
    }
    for scope_key in required_locked:
        if scope_key in unchanged:
            reasons.append("scope {} was skipped (unchanged daily reuse) and did not run fresh".format(scope_key))
        elif scope_key not in tested_locked_clean:
            reasons.append("scope {} not verified clean in coverage.tested".format(scope_key))
    for scope_key in required_published:
        if scope_key in unchanged:
            reasons.append("published probe {} was skipped (unchanged daily reuse) and did not run fresh".format(scope_key))
        elif scope_key not in tested_pub_clean:
            reasons.append("published probe {} not verified clean in coverage.tested".format(scope_key))

    # Any unknown or waived/excepted row for the affected consumers/package blocks recovery.
    consumer_set = set(affected_consumers)
    for dec in report.get("decisions", []):
        if dec.get("status") == "unknown":
            reasons.append("unknown decision present ({}:{})".format(dec.get("consumer"), dec.get("reason_code")))
        if dec.get("reason_code") == "waived_split":
            if (not incident_pkg or dec.get("managed_name") == incident_pkg) and (
                not consumer_set or dec.get("consumer") in consumer_set
            ):
                reasons.append("excepted/waived row for {} never proves recovery".format(dec.get("consumer")))
    return len(reasons) == 0, reasons


# ---------------------------------------------------------------------------
# Core reconciliation engine


def _configured_private_identities(config: dict) -> Tuple[set, set]:
    """Return (private_consumer_ids, private_repo_slugs) derived from notification config."""
    priv_consumers = set()
    priv_repos = set()
    for cid in config.get("private_consumers", []):
        if isinstance(cid, str) and cid and cid != "*":
            priv_consumers.add(cid)
    for scfg in (config.get("scopes") or {}).values():
        if scfg.get("visibility") == "private":
            for cid in scfg.get("consumers") or []:
                if isinstance(cid, str) and cid and cid != "*":
                    priv_consumers.add(cid)
            for cid, repo in (scfg.get("consumer_repositories") or {}).items():
                if isinstance(cid, str) and cid:
                    priv_consumers.add(cid)
                if isinstance(repo, str) and repo:
                    slug = _repo_from_url(repo) or repo
                    priv_repos.add(slug.lower())
    return priv_consumers, priv_repos


def _collect_private_terms(report: dict, config: dict) -> List[str]:
    terms = set()
    for pkg in config.get("private_packages", []):
        if isinstance(pkg, str) and pkg:
            terms.add(pkg)
    priv_consumers, priv_repos = _configured_private_identities(config)
    terms.update(priv_consumers)
    public_destinations = {
        scfg["destination"].lower()
        for scfg in (config.get("scopes") or {}).values()
        if scfg.get("visibility") == "public" and isinstance(scfg.get("destination"), str)
    }
    for scfg in (config.get("scopes") or {}).values():
        if scfg.get("visibility") == "private":
            dest = scfg.get("destination")
            if isinstance(dest, str) and dest and dest.lower() not in public_destinations:
                terms.add(dest)
            for repo in (scfg.get("consumer_repositories") or {}).values():
                if isinstance(repo, str) and repo:
                    terms.add(repo)
    # Match real #198 frozen.consumers[] entries (which emit id and repository,
    # without a per-consumer scope field) against configured private identities.
    for fc in (report.get("frozen") or {}).get("consumers", []):
        if not isinstance(fc, dict):
            continue
        cid = fc.get("id")
        repo_raw = fc.get("repository")
        repo_slug = (_repo_from_url(repo_raw) or (repo_raw if isinstance(repo_raw, str) else "")).lower()
        if (cid and cid in priv_consumers) or (repo_slug and repo_slug in priv_repos):
            if cid:
                terms.add(cid)
            if isinstance(repo_raw, str) and repo_raw:
                terms.add(repo_raw)
                parsed = _repo_from_url(repo_raw)
                if parsed:
                    terms.add(parsed)
    return sorted(terms)


def _select_scope(config: dict, report: dict, scope_name: Optional[str]) -> Tuple[str, dict]:
    scopes = config["scopes"]
    if scope_name:
        if scope_name not in scopes:
            raise ReconcileError("scope {!r} not defined in notification config".format(scope_name), "unknown_scope")
        return scope_name, scopes[scope_name]
    rep_vis = report.get("visibility", "public")
    if rep_vis in scopes:
        return rep_vis, scopes[rep_vis]
    for name, scfg in scopes.items():
        if scfg.get("visibility") == rep_vis:
            return name, scfg
    raise ReconcileError("no configured scope matches report visibility {!r}".format(rep_vis), "unknown_scope")


def _filter_report_for_visibility(
    report: dict,
    target_visibility: str,
    config: Optional[dict] = None,
    scope_cfg: Optional[dict] = None,
) -> dict:
    """When producing public output, strip consumers/packages configured as private or outside scope."""
    if target_visibility != "public":
        return copy.deepcopy(report)
    filtered = copy.deepcopy(report)
    cfg = config or {}
    priv_consumers, priv_repos = _configured_private_identities(cfg)
    priv_packages = {
        pkg for pkg in cfg.get("private_packages", []) if isinstance(pkg, str) and pkg
    }
    allowed_consumers = None
    if scope_cfg is not None:
        raw_allowed = scope_cfg.get("consumers") or ["*"]
        if "*" not in raw_allowed:
            allowed_consumers = set(raw_allowed)

    strip_ids = set(priv_consumers)
    for fc in (filtered.get("frozen") or {}).get("consumers", []):
        if not isinstance(fc, dict):
            continue
        cid = fc.get("id")
        repo_raw = fc.get("repository")
        repo_slug = (_repo_from_url(repo_raw) or (repo_raw if isinstance(repo_raw, str) else "")).lower()
        if cid and (
            cid in priv_consumers
            or (repo_slug and repo_slug in priv_repos)
            or (allowed_consumers is not None and cid not in allowed_consumers)
        ):
            strip_ids.add(cid)
    if allowed_consumers is not None:
        for dec in filtered.get("decisions", []):
            cid = dec.get("consumer")
            if cid and cid not in allowed_consumers:
                strip_ids.add(cid)
        for bucket in ("checked", "missing", "unchanged"):
            for item in filtered.get("scopes", {}).get(bucket, []):
                cid = item.get("consumer")
                if cid and cid not in allowed_consumers:
                    strip_ids.add(cid)
        for bucket in ("tested", "untested"):
            for item in filtered.get("coverage", {}).get(bucket, []):
                cid = item.get("consumer")
                if cid and cid not in allowed_consumers:
                    strip_ids.add(cid)

    if strip_ids:
        if isinstance(filtered.get("frozen"), dict) and isinstance(filtered["frozen"].get("consumers"), list):
            filtered["frozen"]["consumers"] = [
                c for c in filtered["frozen"]["consumers"] if not isinstance(c, dict) or c.get("id") not in strip_ids
            ]
        filtered["decisions"] = [
            d for d in filtered["decisions"] if not isinstance(d, dict) or d.get("consumer") not in strip_ids
        ]
        if isinstance(filtered.get("scopes"), dict):
            for bucket in ("checked", "missing", "unchanged"):
                if isinstance(filtered["scopes"].get(bucket), list):
                    filtered["scopes"][bucket] = [
                        s for s in filtered["scopes"][bucket] if not isinstance(s, dict) or s.get("consumer") not in strip_ids
                    ]
        if isinstance(filtered.get("coverage"), dict):
            for bucket in ("tested", "untested"):
                if isinstance(filtered["coverage"].get(bucket), list):
                    filtered["coverage"][bucket] = [
                        c for c in filtered["coverage"][bucket] if not isinstance(c, dict) or c.get("consumer") not in strip_ids
                    ]
    if priv_packages:
        filtered["decisions"] = [
            d for d in filtered["decisions"] if d.get("managed_name") not in priv_packages
        ]
    return filtered


def _check_manual_closure_reset(
    config: dict,
    incident_key: str,
    closed_at: Optional[str],
    issue_number: int,
) -> bool:
    for entry in config.get("manual_closure_resets", []):
        if isinstance(entry, str) and entry == incident_key:
            return True
        if isinstance(entry, dict) and entry.get("incident_key") == incident_key:
            if entry.get("issue_number") is not None and int(entry["issue_number"]) != int(issue_number):
                continue
            reset_after = entry.get("reset_after")
            if reset_after and closed_at:
                try:
                    if parse_utc(reset_after) < parse_utc(closed_at):
                        continue
                except ReconcileError:
                    continue
            return True
    return False


def _verify_fresh_shas(
    incident_consumers: Sequence[str],
    consumer_shas: Dict[str, str],
    scope_cfg: dict,
    report: dict,
    client: GitHubClient,
) -> Tuple[bool, List[dict]]:
    """Re-read default-branch SHAs for affected consumers; detect stale reports."""
    mismatches = []
    default_branches = scope_cfg.get("default_branches") or {}
    for cid in incident_consumers:
        rep_sha = consumer_shas.get(cid)
        if not rep_sha:
            continue
        repo = resolve_consumer_repo(cid, scope_cfg, report)
        if not repo:
            continue
        branch = default_branches.get(repo)
        live_sha = client.get_default_branch_sha(repo, branch=branch)
        if live_sha and live_sha != rep_sha:
            mismatches.append(
                {
                    "consumer": cid,
                    "repo": repo,
                    "report_sha": rep_sha,
                    "live_sha": live_sha,
                }
            )
    return len(mismatches) == 0, mismatches


def _check_out_of_order(
    report_run_dt: datetime,
    destination: str,
    state: dict,
    existing_meta: Optional[dict],
) -> Tuple[bool, Optional[str]]:
    """Return (is_out_of_order, newer_seen_timestamp)."""
    candidates: List[Tuple[datetime, str]] = []
    dest_last = (state.get("last_run_time_by_destination") or {}).get(destination)
    if dest_last:
        try:
            candidates.append((parse_utc(dest_last), dest_last))
        except ReconcileError:
            pass
    if existing_meta and existing_meta.get("last_run_time"):
        try:
            candidates.append((parse_utc(existing_meta["last_run_time"]), existing_meta["last_run_time"]))
        except ReconcileError:
            pass
    for seen_dt, seen_str in candidates:
        if report_run_dt < seen_dt:
            return True, seen_str
    return False, None


def reconcile(
    report: dict,
    config: dict,
    client: GitHubClient,
    *,
    dry_run: bool = True,
    disabled: bool = False,
    scope_name: Optional[str] = None,
    state: Optional[dict] = None,
    config_reloader: Optional[Callable[[], dict]] = None,
    lock_dir: Optional[pathlib.Path] = None,
) -> Tuple[dict, dict]:
    """Run one reconciliation pass.

    Returns ``(plan_dict, new_state_dict)``.
    """
    report = validate_report(report)
    config = validate_config(config)
    new_state = copy.deepcopy(state) if state is not None else empty_state()
    scope_key, scope_cfg = _select_scope(config, report, scope_name)
    scope_vis = scope_cfg["visibility"]
    private_terms = _collect_private_terms(report, config) if scope_vis == "public" else []
    report_run = report["run"]
    report_run_dt = parse_utc(report_run["time"], "report.run.time")
    report_run_str = format_utc(report_run_dt)
    automation_author = config.get("automation_author") or "github-actions[bot]"
    provenance_cfg = config.get("provenance") or {}
    recovery_cfg = config.get("recovery") or {}
    req_clean_scans = int(recovery_cfg.get("required_clean_scans", 2))
    min_interval_hours = float(recovery_cfg.get("min_interval_hours", 24))
    scheduled_triggers = set(recovery_cfg.get("scheduled_triggers") or DEFAULT_SCHEDULED_TRIGGERS)

    # Determine effective write gate.
    write_block_reasons: List[str] = []
    if dry_run:
        write_block_reasons.append("dry_run_default")
    if disabled or _env_notifications_disabled():
        write_block_reasons.append("disabled_by_flag")
    if not config.get("enabled", False):
        write_block_reasons.append("disabled_by_config")
    if not scope_cfg.get("enrolled", False):
        write_block_reasons.append("scope_not_enrolled")
    writes_allowed = len(write_block_reasons) == 0

    active_client: GitHubClient = client if writes_allowed else ReadOnlyGuardClient(client)
    destination = scope_cfg.get("destination")

    # Never emit a visibility=private #198 report into a public scope.
    report_vis = report.get("visibility", "public")
    if report_vis == "private" and scope_vis != "private":
        plan = {
            "schema": SCHEMA,
            "kind": "stack-reconcile-plan",
            "mode": "dry-run" if not writes_allowed else "apply",
            "writes_allowed": False,
            "write_block_reasons": sorted(
                set(write_block_reasons + ["private_report_withheld_from_public_scope"])
            ),
            "scope": scope_key,
            "visibility": scope_vis,
            "destination": None,
            "status": "scope_failed",
            "scope_error": "private_report_withheld_from_public_scope",
            "withheld_from_public": True,
            "run": {
                "time": report_run_str,
                "trigger": report_run.get("trigger"),
                "url": None,
            },
            "incomplete_run": not bool(report.get("complete", False)),
            "monitoring_failures": [],
            "actions": [],
            "report_only": [],
            "manual_closures": [],
            "manual_triage": [],
            "writes_executed": 0,
        }
        return plan, new_state

    # Enforce private destination & visibility contract BEFORE inspecting/emitting findings.
    if scope_vis == "private":
        priv_fail_reason = None
        if not destination or not isinstance(destination, str) or "/" not in destination:
            priv_fail_reason = "private_destination_missing"
        elif scope_cfg.get("destination_visibility") != "private":
            priv_fail_reason = "private_destination_not_approved_private"
        else:
            try:
                repo_info = active_client.get_repository(destination)
                if not repo_info.get("private", False):
                    priv_fail_reason = "destination_repository_is_public"
            except GitHubPermissionError:
                priv_fail_reason = "private_destination_access_denied"
            except GitHubError:
                priv_fail_reason = "private_destination_unreachable"
        if priv_fail_reason:
            plan = {
                "schema": SCHEMA,
                "kind": "stack-reconcile-plan",
                "mode": "dry-run" if not writes_allowed else "apply",
                "writes_allowed": False,
                "write_block_reasons": sorted(set(write_block_reasons + [priv_fail_reason])),
                "scope": scope_key,
                "visibility": scope_vis,
                "destination": None,
                "status": "scope_failed",
                "scope_error": priv_fail_reason,
                "withheld_from_public": True,
                "run": {
                    "time": report_run_str,
                    "trigger": report_run.get("trigger"),
                    "url": None,
                },
                "incomplete_run": not bool(report.get("complete", False)),
                "monitoring_failures": [],
                "actions": [],
                "report_only": [],
                "manual_closures": [],
                "manual_triage": [],
                "writes_executed": 0,
            }
            return plan, new_state

    if not destination or not isinstance(destination, str) or "/" not in destination:
        raise ReconcileError("scope {!r} requires a valid destination 'owner/repo'".format(scope_key), "invalid_config")

    # For public scope, strip any configured private consumers/packages before processing.
    scoped_report = _filter_report_for_visibility(report, scope_vis, config=config, scope_cfg=scope_cfg)

    # Check monitoring / incomplete scan status.
    monitoring_failures: List[dict] = []
    for m in (scoped_report.get("scopes") or {}).get("missing") or []:
        monitoring_failures.append(
            sanitize_value(
                {"kind": "missing_scope", "consumer": m.get("consumer"), "configuration": m.get("configuration"), "reason": m.get("reason")},
                private_terms=private_terms,
            )
        )
    for dec in scoped_report.get("decisions", []):
        if dec.get("status") == "unknown":
            monitoring_failures.append(
                sanitize_value(
                    {
                        "kind": "unknown_decision",
                        "consumer": dec.get("consumer"),
                        "configuration": dec.get("configuration"),
                        "reason_code": dec.get("reason_code"),
                        "next_action": dec.get("next_action"),
                    },
                    private_terms=private_terms,
                )
            )
    incomplete_run = (not bool(scoped_report.get("complete", False))) or bool(monitoring_failures)

    # Collect report-only items (summary only; never open issues).
    report_only_items = []
    for dec in scoped_report.get("decisions", []):
        if dec.get("status") == "report-only" or dec.get("reason_code") in REPORT_ONLY_REASONS:
            linked_freshness = []
            for trk in config.get("trackers", []):
                if trk.get("role") == "freshness" and trk.get("visibility", "public") == scope_vis:
                    tmatch = trk.get("match") or {}
                    t_reasons = tmatch.get("report_only_reasons") or []
                    t_consumers = tmatch.get("consumers") or ["*"]
                    if dec.get("reason_code") in t_reasons and (
                        "*" in t_consumers or dec.get("consumer") in t_consumers
                    ):
                        linked_freshness.append(trk.get("url"))
            report_only_items.append(
                sanitize_value(
                    {
                        "consumer": dec.get("consumer"),
                        "configuration": dec.get("configuration"),
                        "managed_name": dec.get("managed_name"),
                        "reason_code": dec.get("reason_code"),
                        "waiver": dec.get("waiver"),
                        "policy_id": dec.get("policy_id"),
                        "next_action": dec.get("next_action"),
                        "related_trackers": linked_freshness,
                    },
                    private_terms=private_terms,
                )
            )

    # Group actionable findings into consolidated incidents.
    incidents = group_actionable_incidents(scoped_report, scope_vis, private_terms=private_terms)

    actions: List[dict] = []
    manual_closures: List[dict] = []
    manual_triage: List[dict] = []
    permission_errors: List[dict] = []
    writes_executed = 0

    # Serialize per destination across the read-verify-write critical section.
    with serialize_destination(destination, lock_dir=lock_dir):
        # Reload config/mappings right before reconciling if a reloader was provided.
        if config_reloader is not None:
            reloaded = validate_config(config_reloader())
            config = reloaded
            _, scope_cfg = _select_scope(config, scoped_report, scope_name)
            if not config.get("enabled", False) or not scope_cfg.get("enrolled", False):
                writes_allowed = False
                if not config.get("enabled", False) and "disabled_by_config" not in write_block_reasons:
                    write_block_reasons.append("disabled_by_config")
                if not scope_cfg.get("enrolled", False) and "scope_not_enrolled" not in write_block_reasons:
                    write_block_reasons.append("scope_not_enrolled")
                active_client = ReadOnlyGuardClient(client)

        # Check write permissions when writes are enabled.
        if writes_allowed:
            perm_ok, perm_msg = active_client.check_write_permission(destination)
            if not perm_ok:
                permission_errors.append({"destination": destination, "error": perm_msg})
                writes_allowed = False
                write_block_reasons.append("permission_denied")
                active_client = ReadOnlyGuardClient(client)

        # Re-read ALL current issues in destination (open AND closed).
        try:
            dest_all_issues = active_client.list_issues(destination, state="all")
        except GitHubPermissionError as exc:
            permission_errors.append({"destination": destination, "error": str(exc)})
            dest_all_issues = []
            writes_allowed = False
            write_block_reasons.append("permission_denied")
            active_client = ReadOnlyGuardClient(client)

        dest_open_issues = [i for i in dest_all_issues if i.get("state") == "open"]

        # Index existing issues carrying our marker by incident_key.
        bot_issues_by_key: Dict[str, List[dict]] = {}
        untrusted_marker_issues_by_key: Dict[str, List[dict]] = {}
        for issue in dest_all_issues:
            meta = parse_issue_marker(issue.get("body") or "")
            if meta is None:
                continue
            ikey = meta["incident_key"]
            if issue.get("author") == automation_author:
                bot_issues_by_key.setdefault(ikey, []).append(issue)
            else:
                untrusted_marker_issues_by_key.setdefault(ikey, []).append(issue)

        active_keys = set()

        # ---- Reconcile each active actionable incident ----
        for inc in incidents:
            ikey = inc["incident_key"]
            active_keys.add(ikey)
            inc_state = new_state["incidents"].setdefault(
                ikey,
                {
                    "incident_id": inc["incident_id"],
                    "ever_affected_scopes": [],
                    "ever_affected_published": [],
                    "ever_affected_consumers": [],
                    "clean_scans": [],
                    "last_run_time": None,
                },
            )

            # Check untrusted marker author first.
            if ikey in untrusted_marker_issues_by_key:
                triage_entry = {
                    "incident_id": inc["incident_id"],
                    "incident_key": ikey,
                    "reason": "untrusted_marker_author",
                    "candidates": [
                        {"repo": destination, "number": i["number"], "author": i.get("author")}
                        for i in untrusted_marker_issues_by_key[ikey]
                    ],
                }
                manual_triage.append(triage_entry)
                actions.append(
                    {
                        "action": "manual_triage",
                        "executed": False,
                        "reason": "untrusted_marker_author",
                        "incident_id": inc["incident_id"],
                        "incident_key": ikey,
                        "destination": destination,
                        "details": triage_entry,
                    }
                )
                continue

            # Check reviewed tracker mappings (live re-read).
            tracker_match = match_reviewed_trackers(inc, config.get("trackers", []), active_client)
            full_trackers = tracker_match["full"]
            partial_trackers = tracker_match["partial"]
            inc["related_trackers"] = list(partial_trackers)
            inc["fingerprint"] = compute_incident_fingerprint(inc)

            existing_bot = bot_issues_by_key.get(ikey, [])
            open_bot = [i for i in existing_bot if i.get("state") == "open"]
            closed_bot = [i for i in existing_bot if i.get("state") == "closed"]

            # Ambiguous multiple bot issues.
            if len(open_bot) > 1 or (not open_bot and len(closed_bot) > 1):
                triage_entry = {
                    "incident_id": inc["incident_id"],
                    "incident_key": ikey,
                    "reason": "ambiguous_bot_issues",
                    "candidates": [{"repo": destination, "number": i["number"], "state": i["state"]} for i in existing_bot],
                }
                manual_triage.append(triage_entry)
                actions.append(
                    {
                        "action": "manual_triage",
                        "executed": False,
                        "reason": "ambiguous_bot_issues",
                        "incident_id": inc["incident_id"],
                        "incident_key": ikey,
                        "destination": destination,
                        "details": triage_entry,
                    }
                )
                continue

            # Ambiguous multiple reviewed full trackers.
            if len(full_trackers) > 1:
                triage_entry = {
                    "incident_id": inc["incident_id"],
                    "incident_key": ikey,
                    "reason": "ambiguous_tracker_mapping",
                    "candidates": full_trackers,
                }
                manual_triage.append(triage_entry)
                actions.append(
                    {
                        "action": "manual_triage",
                        "executed": False,
                        "reason": "ambiguous_tracker_mapping",
                        "incident_id": inc["incident_id"],
                        "incident_key": ikey,
                        "destination": destination,
                        "details": triage_entry,
                    }
                )
                continue

            # Ambiguous conflict between an existing open bot issue and a different full tracker.
            if len(full_trackers) == 1 and len(open_bot) == 1:
                t = full_trackers[0]
                b = open_bot[0]
                if not (t["repo"] == destination and int(t["number"]) == int(b["number"])):
                    triage_entry = {
                        "incident_id": inc["incident_id"],
                        "incident_key": ikey,
                        "reason": "ambiguous_bot_and_tracker",
                        "candidates": [t, {"repo": destination, "number": b["number"], "kind": "bot_issue"}],
                    }
                    manual_triage.append(triage_entry)
                    actions.append(
                        {
                            "action": "manual_triage",
                            "executed": False,
                            "reason": "ambiguous_bot_and_tracker",
                            "incident_id": inc["incident_id"],
                            "incident_key": ikey,
                            "destination": destination,
                            "details": triage_entry,
                        }
                    )
                    continue

            # Single unambiguous reviewed tracker covers the full incident -> link only, zero writes.
            if len(full_trackers) == 1:
                t = full_trackers[0]
                actions.append(
                    {
                        "action": "link_existing",
                        "executed": False,
                        "reason": "covered_by_reviewed_tracker",
                        "incident_id": inc["incident_id"],
                        "incident_key": ikey,
                        "destination": destination,
                        "linked_tracker": t,
                    }
                )
                continue

            # Check unmapped existing open human issues or matching update PRs when no bot issue owns it yet.
            if not open_bot and not closed_bot:
                known_urls = [t["url"] for t in partial_trackers + tracker_match["closed"]]
                human_matches = find_unmapped_human_matches(
                    inc, destination, scope_cfg, scoped_report, dest_open_issues,
                    active_client, automation_author, known_urls,
                )
                if len(human_matches) == 1:
                    actions.append(
                        {
                            "action": "link_existing",
                            "executed": False,
                            "reason": "covered_by_existing_human_{}".format(human_matches[0]["kind"]),
                            "incident_id": inc["incident_id"],
                            "incident_key": ikey,
                            "destination": destination,
                            "linked_tracker": human_matches[0],
                        }
                    )
                    continue
                if len(human_matches) > 1:
                    triage_entry = {
                        "incident_id": inc["incident_id"],
                        "incident_key": ikey,
                        "reason": "ambiguous_existing_human_trackers",
                        "candidates": human_matches,
                    }
                    manual_triage.append(triage_entry)
                    actions.append(
                        {
                            "action": "manual_triage",
                            "executed": False,
                            "reason": "ambiguous_existing_human_trackers",
                            "incident_id": inc["incident_id"],
                            "incident_key": ikey,
                            "destination": destination,
                            "details": triage_entry,
                        }
                    )
                    continue

            # Active actionable finding resets any clean recovery streak.
            inc_state["clean_scans"] = []

            target_issue = open_bot[0] if open_bot else (closed_bot[0] if closed_bot else None)
            existing_meta = parse_issue_marker(target_issue.get("body") or "") if target_issue else None

            # Out-of-order check BEFORE any write.
            out_of_order, newer_ts = _check_out_of_order(report_run_dt, destination, new_state, existing_meta)
            if out_of_order:
                actions.append(
                    {
                        "action": "skip",
                        "executed": False,
                        "reason": "out_of_order_run",
                        "incident_id": inc["incident_id"],
                        "incident_key": ikey,
                        "destination": destination,
                        "details": {"report_time": report_run_str, "latest_seen_time": newer_ts},
                    }
                )
                continue

            # If existing bot issue is closed: check manual closure vs automatic closure.
            if target_issue is not None and target_issue.get("state") == "closed":
                auto_closed = bool((existing_meta or {}).get("auto_closed", False))
                closed_by = target_issue.get("closed_by")
                manually_closed = (not auto_closed) or (closed_by is not None and closed_by != automation_author)
                if manually_closed:
                    if not _check_manual_closure_reset(
                        config, ikey, target_issue.get("closed_at"), int(target_issue["number"])
                    ):
                        closure_info = {
                            "incident_id": inc["incident_id"],
                            "incident_key": ikey,
                            "repo": destination,
                            "number": target_issue["number"],
                            "closed_by": closed_by,
                            "closed_at": target_issue.get("closed_at"),
                            "url": target_issue.get("html_url"),
                        }
                        manual_closures.append(closure_info)
                        actions.append(
                            {
                                "action": "skip",
                                "executed": False,
                                "reason": "manually_closed_awaiting_reset",
                                "incident_id": inc["incident_id"],
                                "incident_key": ikey,
                                "destination": destination,
                                "issue_number": target_issue["number"],
                                "details": closure_info,
                            }
                        )
                        continue
                    else:
                        # Explicit reset by maintainer: create a fresh issue instead of reopening manually closed one.
                        target_issue = None
                        existing_meta = None

            # For an existing open bot issue:
            if target_issue is not None and target_issue.get("state") == "open":
                prev_ever_scopes = set((existing_meta or {}).get("ever_affected_scopes") or [])
                prev_ever_pub = set((existing_meta or {}).get("ever_affected_published") or [])
                # If any previously affected scope is missing, skipped as unchanged, or unknown, do not drop scopes!
                missing_keys = {
                    "{}:{}".format(m.get("consumer"), m.get("configuration"))
                    for m in ((scoped_report.get("scopes") or {}).get("missing") or [])
                }
                unchanged_keys = {
                    "{}:{}".format(u.get("consumer"), u.get("configuration"))
                    for u in ((scoped_report.get("scopes") or {}).get("unchanged") or [])
                }
                unknown_keys = {
                    "{}:{}".format(d.get("consumer"), d.get("configuration"))
                    for d in scoped_report.get("decisions", [])
                    if d.get("status") == "unknown"
                }
                checked_keys = {
                    "{}:{}".format(s.get("consumer"), s.get("configuration"))
                    for s in ((scoped_report.get("scopes") or {}).get("checked") or [])
                }
                disappeared = (prev_ever_scopes - checked_keys) if incomplete_run else set()
                missing_affected = (
                    (prev_ever_scopes | prev_ever_pub).intersection(
                        missing_keys | unchanged_keys | unknown_keys
                    )
                    | disappeared
                )
                if missing_affected:
                    actions.append(
                        {
                            "action": "skip",
                            "executed": False,
                            "reason": "incomplete_scan_for_affected_scopes",
                            "incident_id": inc["incident_id"],
                            "incident_key": ikey,
                            "destination": destination,
                            "issue_number": target_issue["number"],
                            "details": {"missing_affected_scopes": sorted(missing_affected)},
                        }
                    )
                    continue

                # Unchanged fingerprint -> ZERO writes!
                if existing_meta and existing_meta.get("fingerprint") == inc["fingerprint"]:
                    actions.append(
                        {
                            "action": "noop",
                            "executed": False,
                            "reason": "unchanged_fingerprint",
                            "incident_id": inc["incident_id"],
                            "incident_key": ikey,
                            "destination": destination,
                            "issue_number": target_issue["number"],
                            "fingerprint": inc["fingerprint"],
                        }
                    )
                    continue

            # Re-read consumer default-branch SHAs right before create/update/reopen.
            shas_fresh, sha_mismatches = _verify_fresh_shas(
                inc["consumers"], inc["consumer_shas"], scope_cfg, scoped_report, active_client
            )
            if not shas_fresh:
                actions.append(
                    {
                        "action": "skip",
                        "executed": False,
                        "reason": "stale_consumer_sha",
                        "incident_id": inc["incident_id"],
                        "incident_key": ikey,
                        "destination": destination,
                        "issue_number": target_issue["number"] if target_issue else None,
                        "details": {"mismatches": sha_mismatches},
                    }
                )
                continue

            # Track union of all ever-affected scopes/published probes for recovery verification.
            ever_scopes = sorted(
                set(inc_state.get("ever_affected_scopes") or [])
                | set((existing_meta or {}).get("ever_affected_scopes") or [])
                | set(inc["affected_scopes"])
            )
            ever_pub = sorted(
                set(inc_state.get("ever_affected_published") or [])
                | set((existing_meta or {}).get("ever_affected_published") or [])
                | set(inc["affected_published"])
            )
            ever_consumers = sorted(
                set(inc_state.get("ever_affected_consumers") or [])
                | set((existing_meta or {}).get("ever_affected_consumers") or [])
                | set(inc["consumers"])
            )
            inc_state["ever_affected_scopes"] = ever_scopes
            inc_state["ever_affected_published"] = ever_pub
            inc_state["ever_affected_consumers"] = ever_consumers

            title = render_incident_title(inc, private_terms=private_terms)
            target_url = target_issue.get("html_url") if target_issue else None
            bot_md = render_incident_body(
                inc,
                scoped_report,
                scope_cfg,
                destination,
                provenance_cfg,
                target_issue_url=target_url,
                private_terms=private_terms,
            )
            meta_payload = {
                "schema": SCHEMA,
                "incident_id": inc["incident_id"],
                "incident_key": ikey,
                "incident_class": inc["incident_class"],
                "canonical_package": inc.get("canonical_package"),
                "fingerprint": inc["fingerprint"],
                "last_run_time": report_run_str,
                "ever_affected_scopes": ever_scopes,
                "ever_affected_published": ever_pub,
                "ever_affected_consumers": ever_consumers,
                "auto_closed": False,
                "bot_title": (existing_meta or {}).get("bot_title") or title,
            }

            if target_issue is None:
                # CREATE
                body_text, _ = compose_issue_body(meta_payload, bot_md, existing_body=None)
                plan_entry: Dict[str, Any] = {
                    "action": "create",
                    "executed": False,
                    "reason": "new_actionable_incident",
                    "incident_id": inc["incident_id"],
                    "incident_key": ikey,
                    "destination": destination,
                    "title": title,
                    "fingerprint": inc["fingerprint"],
                    "rendered_body": body_text,
                }
                if writes_allowed:
                    try:
                        created = active_client.create_issue(destination, title, body_text)
                        plan_entry["executed"] = True
                        plan_entry["issue_number"] = created["number"]
                        plan_entry["issue_url"] = created.get("html_url")
                        writes_executed += 1
                        dest_all_issues.append(created)
                        bot_issues_by_key.setdefault(ikey, []).append(created)
                    except GitHubTimeoutError as exc:
                        # Recheck before retrying a create!
                        rechecked = active_client.list_issues(destination, state="all")
                        landed = None
                        for candidate in rechecked:
                            cmeta = parse_issue_marker(candidate.get("body") or "")
                            if (
                                candidate.get("author") == automation_author
                                and cmeta is not None
                                and cmeta.get("incident_key") == ikey
                            ):
                                landed = candidate
                                break
                        if landed is not None:
                            plan_entry["executed"] = True
                            plan_entry["reason"] = "created_recovered_after_timeout"
                            plan_entry["issue_number"] = landed["number"]
                            plan_entry["issue_url"] = landed.get("html_url")
                            writes_executed += 1
                            dest_all_issues.append(landed)
                            bot_issues_by_key.setdefault(ikey, []).append(landed)
                        else:
                            # Did not land; retry create once.
                            try:
                                created = active_client.create_issue(destination, title, body_text)
                                plan_entry["executed"] = True
                                plan_entry["reason"] = "created_after_timeout_retry"
                                plan_entry["issue_number"] = created["number"]
                                plan_entry["issue_url"] = created.get("html_url")
                                writes_executed += 1
                                dest_all_issues.append(created)
                                bot_issues_by_key.setdefault(ikey, []).append(created)
                            except GitHubError as retry_exc:
                                plan_entry["action"] = "error"
                                plan_entry["reason"] = "create_failed_after_timeout"
                                plan_entry["error"] = str(retry_exc)
                    except GitHubPermissionError as exc:
                        plan_entry["action"] = "error"
                        plan_entry["reason"] = "permission_denied"
                        plan_entry["error"] = str(exc)
                        permission_errors.append({"destination": destination, "error": str(exc)})
                else:
                    plan_entry["blocked_reasons"] = list(write_block_reasons)
                actions.append(plan_entry)
            else:
                # UPDATE or REOPEN (after auto-close)
                is_reopen = target_issue.get("state") == "closed"
                new_body, ok = compose_issue_body(meta_payload, bot_md, existing_body=target_issue.get("body") or "")
                if not ok:
                    actions.append(
                        {
                            "action": "skip",
                            "executed": False,
                            "reason": "human_edited_bot_section",
                            "incident_id": inc["incident_id"],
                            "incident_key": ikey,
                            "destination": destination,
                            "issue_number": target_issue["number"],
                        }
                    )
                    continue
                action_name = "reopen" if is_reopen else "update"
                reason_name = "confirmed_recurrence_after_auto_close" if is_reopen else "material_change"
                plan_entry = {
                    "action": action_name,
                    "executed": False,
                    "reason": reason_name,
                    "incident_id": inc["incident_id"],
                    "incident_key": ikey,
                    "destination": destination,
                    "issue_number": target_issue["number"],
                    "fingerprint": inc["fingerprint"],
                    "rendered_body": new_body,
                }
                if writes_allowed:
                    try:
                        updated = active_client.update_issue(
                            destination,
                            int(target_issue["number"]),
                            body=new_body,
                            state="open" if is_reopen else None,
                        )
                        plan_entry["executed"] = True
                        plan_entry["issue_url"] = updated.get("html_url")
                        writes_executed += 1
                    except GitHubPermissionError as exc:
                        plan_entry["action"] = "error"
                        plan_entry["reason"] = "permission_denied"
                        plan_entry["error"] = str(exc)
                        permission_errors.append({"destination": destination, "error": str(exc)})
                else:
                    plan_entry["blocked_reasons"] = list(write_block_reasons)
                actions.append(plan_entry)

            inc_state["last_run_time"] = report_run_str

        # ---- Check open bot-owned incidents with NO active actionable finding (recovery / closure) ----
        for ikey in sorted(bot_issues_by_key):
            if ikey in active_keys:
                continue
            open_bot = [i for i in bot_issues_by_key[ikey] if i.get("state") == "open"]
            if not open_bot:
                continue
            if len(open_bot) > 1:
                triage_entry = {
                    "incident_key": ikey,
                    "reason": "ambiguous_open_bot_issues_during_recovery",
                    "candidates": [{"repo": destination, "number": i["number"]} for i in open_bot],
                }
                manual_triage.append(triage_entry)
                actions.append(
                    {
                        "action": "manual_triage",
                        "executed": False,
                        "reason": "ambiguous_open_bot_issues_during_recovery",
                        "incident_key": ikey,
                        "destination": destination,
                        "details": triage_entry,
                    }
                )
                continue

            issue = open_bot[0]
            meta = parse_issue_marker(issue.get("body") or "") or {}
            inc_id = meta.get("incident_id") or "INC-{}".format(sha256_text(ikey)[:12].upper())
            inc_state = new_state["incidents"].setdefault(
                ikey,
                {
                    "incident_id": inc_id,
                    "ever_affected_scopes": list(meta.get("ever_affected_scopes") or []),
                    "ever_affected_published": list(meta.get("ever_affected_published") or []),
                    "ever_affected_consumers": list(meta.get("ever_affected_consumers") or []),
                    "clean_scans": [],
                    "last_run_time": meta.get("last_run_time"),
                },
            )

            out_of_order, newer_ts = _check_out_of_order(report_run_dt, destination, new_state, meta)
            if out_of_order:
                actions.append(
                    {
                        "action": "skip",
                        "executed": False,
                        "reason": "out_of_order_run",
                        "incident_id": inc_id,
                        "incident_key": ikey,
                        "destination": destination,
                        "issue_number": issue["number"],
                        "details": {"report_time": report_run_str, "latest_seen_time": newer_ts},
                    }
                )
                continue

            req_locked = sorted(set(inc_state.get("ever_affected_scopes") or []) | set(meta.get("ever_affected_scopes") or []))
            req_pub = sorted(set(inc_state.get("ever_affected_published") or []) | set(meta.get("ever_affected_published") or []))
            req_consumers = sorted(set(inc_state.get("ever_affected_consumers") or []) | set(meta.get("ever_affected_consumers") or []))
            inc_pkg = meta.get("canonical_package")

            is_scheduled = (report_run.get("trigger") or "") in scheduled_triggers
            clean_ok, clean_blockers = _report_proves_scopes_clean(
                scoped_report, req_locked, req_pub, inc_pkg, req_consumers
            )

            if not clean_ok:
                # Incomplete / missing / skipped / excepted scan breaks the clean streak; never close.
                inc_state["clean_scans"] = []
                actions.append(
                    {
                        "action": "hold",
                        "executed": False,
                        "reason": "recovery_unproven_incomplete_or_uncovered",
                        "incident_id": inc_id,
                        "incident_key": ikey,
                        "destination": destination,
                        "issue_number": issue["number"],
                        "details": {"blockers": clean_blockers},
                    }
                )
                continue

            if not is_scheduled:
                # Manual clean runs do not satisfy scheduled-scan auto-closure requirement.
                actions.append(
                    {
                        "action": "hold",
                        "executed": False,
                        "reason": "clean_scan_not_scheduled",
                        "incident_id": inc_id,
                        "incident_key": ikey,
                        "destination": destination,
                        "issue_number": issue["number"],
                        "details": {"trigger": report_run.get("trigger")},
                    }
                )
                continue

            # Record consecutive complete clean scheduled scan in reconciler state.
            streak = list(inc_state.get("clean_scans") or [])
            if not streak or streak[-1].get("run_time") != report_run_str:
                streak.append(
                    {
                        "run_time": report_run_str,
                        "run_url": report_run.get("url"),
                        "trigger": report_run.get("trigger"),
                    }
                )
            inc_state["clean_scans"] = streak

            first_dt = parse_utc(streak[0]["run_time"])
            latest_dt = parse_utc(streak[-1]["run_time"])
            elapsed_hours = (latest_dt - first_dt).total_seconds() / 3600.0
            if len(streak) < req_clean_scans or elapsed_hours < min_interval_hours:
                actions.append(
                    {
                        "action": "hold",
                        "executed": False,
                        "reason": "awaiting_second_clean_scan_24h",
                        "incident_id": inc_id,
                        "incident_key": ikey,
                        "destination": destination,
                        "issue_number": issue["number"],
                        "details": {
                            "clean_scans_recorded": len(streak),
                            "required_clean_scans": req_clean_scans,
                            "elapsed_hours": round(elapsed_hours, 2),
                            "min_interval_hours": min_interval_hours,
                        },
                    }
                )
                continue

            # Re-read comments & verify untouched bot-owned status BEFORE closing.
            try:
                comments = active_client.list_issue_comments(destination, int(issue["number"]))
            except GitHubError:
                comments = [{"author": "unknown", "body": "comments unreadable"}]
            untouched, touch_reasons = inspect_issue_touch_status(issue, comments, automation_author, ikey)
            if not untouched:
                actions.append(
                    {
                        "action": "skip",
                        "executed": False,
                        "reason": "recovery_verified_needs_manual_close_touched",
                        "incident_id": inc_id,
                        "incident_key": ikey,
                        "destination": destination,
                        "issue_number": issue["number"],
                        "details": {"touch_reasons": touch_reasons, "clean_scans": streak},
                    }
                )
                continue

            # Verify default-branch SHAs are still fresh before closing.
            frozen_shas = {
                c["id"]: c["sha"]
                for c in (scoped_report.get("frozen") or {}).get("consumers", [])
                if c.get("id") and c.get("sha")
            }
            shas_fresh, sha_mismatches = _verify_fresh_shas(
                req_consumers, frozen_shas, scope_cfg, scoped_report, active_client
            )
            if not shas_fresh:
                actions.append(
                    {
                        "action": "skip",
                        "executed": False,
                        "reason": "stale_consumer_sha",
                        "incident_id": inc_id,
                        "incident_key": ikey,
                        "destination": destination,
                        "issue_number": issue["number"],
                        "details": {"mismatches": sha_mismatches},
                    }
                )
                continue

            # Verified recovery on untouched bot-owned issue -> record recovery evidence & close!
            recovery_ev = {
                "clean_scans": list(streak),
                "min_interval_hours": min_interval_hours,
                "verified_scopes": req_locked,
                "verified_published": req_pub,
            }
            synthetic_inc = {
                "incident_key": ikey,
                "incident_id": inc_id,
                "incident_class": meta.get("incident_class") or "split",
                "visibility": scope_vis,
                "canonical_package": inc_pkg,
                "policy_id": None,
                "decisions": [],
                "consumers": req_consumers,
                "consumer_shas": frozen_shas,
                "related_trackers": [],
                "affected_scopes": req_locked,
                "affected_published": req_pub,
            }
            close_md = render_incident_body(
                synthetic_inc,
                scoped_report,
                scope_cfg,
                destination,
                provenance_cfg,
                target_issue_url=issue.get("html_url"),
                recovery_evidence=recovery_ev,
                private_terms=private_terms,
            )
            close_meta = dict(meta)
            close_meta.update(
                {
                    "schema": SCHEMA,
                    "incident_id": inc_id,
                    "incident_key": ikey,
                    "last_run_time": report_run_str,
                    "ever_affected_scopes": req_locked,
                    "ever_affected_published": req_pub,
                    "ever_affected_consumers": req_consumers,
                    "auto_closed": True,
                    "recovery_evidence": recovery_ev,
                    "bot_title": meta.get("bot_title") or issue.get("title"),
                }
            )
            closed_body, ok = compose_issue_body(close_meta, close_md, existing_body=issue.get("body") or "")
            if not ok:
                actions.append(
                    {
                        "action": "skip",
                        "executed": False,
                        "reason": "human_edited_bot_section",
                        "incident_id": inc_id,
                        "incident_key": ikey,
                        "destination": destination,
                        "issue_number": issue["number"],
                    }
                )
                continue
            plan_entry = {
                "action": "close",
                "executed": False,
                "reason": "verified_recovery_two_clean_scans_24h",
                "incident_id": inc_id,
                "incident_key": ikey,
                "destination": destination,
                "issue_number": issue["number"],
                "recovery_evidence": recovery_ev,
                "rendered_body": closed_body,
            }
            if writes_allowed:
                try:
                    updated = active_client.update_issue(
                        destination,
                        int(issue["number"]),
                        body=closed_body,
                        state="closed",
                        state_reason="completed",
                    )
                    plan_entry["executed"] = True
                    plan_entry["issue_url"] = updated.get("html_url")
                    writes_executed += 1
                except GitHubPermissionError as exc:
                    plan_entry["action"] = "error"
                    plan_entry["reason"] = "permission_denied"
                    plan_entry["error"] = str(exc)
                    permission_errors.append({"destination": destination, "error": str(exc)})
            else:
                plan_entry["blocked_reasons"] = list(write_block_reasons)
            actions.append(plan_entry)

        # Advance destination last_run_time only if this run wasn't older than previously seen.
        prev_dest_ts = (new_state.get("last_run_time_by_destination") or {}).get(destination)
        if not prev_dest_ts or report_run_dt >= parse_utc(prev_dest_ts):
            new_state.setdefault("last_run_time_by_destination", {})[destination] = report_run_str

    status = "ok"
    if permission_errors:
        status = "permission_error"
    elif any(a.get("action") == "error" for a in actions):
        status = "error"

    plan = {
        "schema": SCHEMA,
        "kind": "stack-reconcile-plan",
        "mode": "apply" if writes_allowed else "dry-run",
        "writes_allowed": writes_allowed,
        "write_block_reasons": sorted(set(write_block_reasons)),
        "scope": scope_key,
        "visibility": scope_vis,
        "destination": destination,
        "status": status,
        "scope_error": None,
        "withheld_from_public": False,
        "run": {
            "time": report_run_str,
            "trigger": report_run.get("trigger"),
            "url": redact_text(str(report_run["url"]), private_terms=private_terms) if report_run.get("url") else None,
        },
        "incomplete_run": incomplete_run,
        "monitoring_failures": monitoring_failures,
        "permission_errors": sanitize_value(permission_errors, private_terms=private_terms),
        "actions": actions,
        "report_only": report_only_items,
        "manual_closures": sanitize_value(manual_closures, private_terms=private_terms),
        "manual_triage": sanitize_value(manual_triage, private_terms=private_terms),
        "writes_executed": writes_executed,
    }
    return plan, new_state


# ---------------------------------------------------------------------------
# Markdown plan renderer


def render_plan_markdown(plan: dict, provenance_cfg: Optional[dict] = None) -> str:
    lines = [
        "# Stack dependency notification reconciliation",
        "",
        "- **Mode:** `{}` (`writes_allowed={}`)".format(plan["mode"], plan["writes_allowed"]),
        "- **Scope / Visibility:** `{}` / `{}`".format(plan["scope"], plan["visibility"]),
        "- **Destination:** `{}`".format(plan.get("destination") or "(withheld)"),
        "- **Status:** `{}`".format(plan["status"]),
        "- **Audit run time (UTC):** `{}` (trigger: `{}`)".format(
            plan["run"].get("time"), plan["run"].get("trigger")
        ),
        "- **Incomplete scan:** {}".format("yes (monitoring alert)" if plan["incomplete_run"] else "no"),
        "- **Writes executed:** {}".format(plan["writes_executed"]),
    ]
    if plan.get("write_block_reasons"):
        lines.append("- **Write gates active:** `{}`".format(", ".join(plan["write_block_reasons"])))
    if plan.get("scope_error"):
        lines.append("- **Scope failure:** `{}` (withheld from public output)".format(plan["scope_error"]))
    lines.append("")

    if plan.get("monitoring_failures"):
        lines.append("## Monitoring failures (incomplete scan — no dependency issue opened)")
        lines.append("")
        for mf in plan["monitoring_failures"]:
            lines.append("- `{kind}` `{c}:{cfg}` — `{r}`".format(
                kind=mf.get("kind"),
                c=mf.get("consumer"),
                cfg=mf.get("configuration"),
                r=mf.get("reason") or mf.get("reason_code"),
            ))
        lines.append("")

    if plan.get("permission_errors"):
        lines.append("## Permission errors")
        lines.append("")
        for pe in plan["permission_errors"]:
            lines.append("- `{}`: {}".format(pe.get("destination"), pe.get("error")))
        lines.append("")

    lines.append("## Proposed / executed actions")
    lines.append("")
    if not plan["actions"]:
        lines.append("- No incident actions (all checked scopes clean or report-only).")
    else:
        lines.append("| Action | Executed | Incident ID | Issue | Reason |")
        lines.append("| --- | --- | --- | --- | --- |")
        for act in plan["actions"]:
            issue_ref = "#{}".format(act["issue_number"]) if act.get("issue_number") else "-"
            if act.get("linked_tracker"):
                lt = act["linked_tracker"]
                issue_ref = "[{}#{}]({})".format(lt.get("repo"), lt.get("number"), lt.get("url"))
            lines.append("| `{a}` | `{ex}` | `{iid}` | {ir} | `{r}` |".format(
                a=act.get("action"),
                ex="yes" if act.get("executed") else "no",
                iid=act.get("incident_id") or "-",
                ir=issue_ref,
                r=act.get("reason"),
            ))
    lines.append("")

    if plan.get("manual_closures"):
        lines.append("## Manually closed incidents (not automatically reopened)")
        lines.append("")
        for mc in plan["manual_closures"]:
            lines.append(
                "- `{iid}` ({repo}#{num}, closed by `{by}` at `{at}`) — awaiting explicit maintainer reset.".format(
                    iid=mc.get("incident_id"),
                    repo=mc.get("repo"),
                    num=mc.get("number"),
                    by=mc.get("closed_by"),
                    at=mc.get("closed_at"),
                )
            )
        lines.append("")

    if plan.get("manual_triage"):
        lines.append("## Ambiguous matches requiring manual triage")
        lines.append("")
        for mt in plan["manual_triage"]:
            lines.append("- `{iid}` (`{r}`): {n} candidate(s)".format(
                iid=mt.get("incident_id") or mt.get("incident_key"),
                r=mt.get("reason"),
                n=len(mt.get("candidates") or []),
            ))
        lines.append("")

    if plan.get("report_only"):
        lines.append("## Report-only items (summary only, zero issue writes)")
        lines.append("")
        for ro in plan["report_only"]:
            links = ""
            if ro.get("related_trackers"):
                links = " (related: {})".format(", ".join(ro["related_trackers"]))
            lines.append(
                "- `{c}:{cfg}` `{pkg}` — `{r}`{links}".format(
                    c=ro.get("consumer"),
                    cfg=ro.get("configuration"),
                    pkg=ro.get("managed_name") or "-",
                    r=ro.get("reason_code"),
                    links=links,
                )
            )
        lines.append("")

    if provenance_cfg is not None and plan.get("destination"):
        lines.append("---")
        lines.append("")
        lines.append(
            render_provenance_footer(
                provenance_cfg,
                plan["run"],
                plan["destination"],
            )
        )
    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# CLI


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reconcile #198 read-only stack audit reports into GitHub issues (#199). Defaults to --dry-run."
    )
    parser.add_argument("--report", required=True, help="Path to #198 stack-audit JSON report")
    parser.add_argument(
        "--config",
        default="stack/notifications.json",
        help="Path to maintainer notification config JSON (default: stack/notifications.json)",
    )
    parser.add_argument("--scope", default=None, help="Override reporting scope name from config")
    parser.add_argument("--state-in", default=None, help="Prior reconciler state JSON path")
    parser.add_argument("--state-out", default=None, help="Output path for updated reconciler state JSON")
    parser.add_argument("--plan-out", default=None, help="Write JSON action plan to this file (default: stdout)")
    parser.add_argument("--markdown-out", default=None, help="Write rendered Markdown report to this file")
    parser.add_argument(
        "--github-state",
        default=None,
        help="Offline read-only GitHub snapshot JSON (avoids all network calls during rehearsals)",
    )
    parser.add_argument("--lock-dir", default=None, help="Directory for per-destination advisory lock files")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="Compute action plan and Markdown without writing to GitHub (default)",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        default=False,
        help="Execute GitHub issue writes for enrolled scopes when config enabled=true",
    )
    parser.add_argument(
        "--disable",
        action="store_true",
        default=False,
        help="Force-disable all writes regardless of config or --apply (emergency kill switch)",
    )
    parser.add_argument(
        "--github-api-base",
        default=os.environ.get("GITHUB_API_URL", "https://api.github.com"),
        help="GitHub REST API base URL",
    )
    parser.add_argument(
        "--token-env",
        default="GITHUB_TOKEN",
        help="Environment variable holding GitHub token (default: GITHUB_TOKEN)",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report_path = pathlib.Path(args.report)
        config_path = pathlib.Path(args.config)
        report = read_json_file(report_path, "audit report")
        config = read_json_file(config_path, "notification config")
        state = load_state(pathlib.Path(args.state_in) if args.state_in else None)
        dry_run = not bool(args.apply)

        if args.github_state:
            snap_data = read_json_file(pathlib.Path(args.github_state), "GitHub state snapshot")
            client: GitHubClient = SnapshotGitHubClient(snap_data)
        else:
            token = os.environ.get(args.token_env)
            client = RestGitHubClient(
                token=token,
                api_base=args.github_api_base,
                allow_writes=(not dry_run and not args.disable and not _env_notifications_disabled()),
            )

        plan, new_state = reconcile(
            report,
            config,
            client,
            dry_run=dry_run,
            disabled=bool(args.disable),
            scope_name=args.scope,
            state=state,
            config_reloader=lambda: read_json_file(config_path, "notification config"),
            lock_dir=pathlib.Path(args.lock_dir) if args.lock_dir else None,
        )

        if args.state_out:
            write_json_file(pathlib.Path(args.state_out), new_state)
        md_text = render_plan_markdown(plan, provenance_cfg=config.get("provenance"))
        if args.markdown_out:
            md_path = pathlib.Path(args.markdown_out)
            md_path.parent.mkdir(parents=True, exist_ok=True)
            md_path.write_text(md_text, encoding="utf-8")
        plan_json = json.dumps(plan, sort_keys=True, indent=2) + "\n"
        if args.plan_out:
            write_json_file(pathlib.Path(args.plan_out), plan)
        else:
            sys.stdout.write(plan_json)

        if plan["status"] in ("scope_failed", "permission_error", "error"):
            return 1
        return 0
    except ReconcileError as exc:
        sys.stderr.write("error ({}): {}\n".format(exc.reason_code, exc))
        return 2


if __name__ == "__main__":
    sys.exit(main())
