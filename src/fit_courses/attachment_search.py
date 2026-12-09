"""Search the text of PDF and text attachments linked from one course site."""

import asyncio
import posixpath
import time
from urllib.parse import urlsplit

from .auth import CoursesError
from .http import MAX_FILE
from .materials import MAX_TEXT_FILE, TEXT_EXTENSIONS, batch, fold, snippet_from_text

INDEX_TTL = 900
CALL_BUDGET_SECONDS = 40
MAX_NEW_FILES_PER_CALL = 40
WORKERS = 2
PAGES_PER_FILE = 5


def _extension(url):
    return posixpath.splitext(urlsplit(url).path)[1].lower()


def searchable(url):
    ext = _extension(url)
    return ext == ".pdf" or ext in TEXT_EXTENSIONS


class AttachmentIndex:
    """Per-connection cache of extracted attachment text, keyed by course root and URL."""

    def __init__(self, materials):
        self.materials = materials
        self.texts = {}
        self.generation = 0

    def clear(self):
        self.texts.clear()

    def _sync_identity(self):
        generation = self.materials.portal.auth.generation
        if generation != self.generation:
            self.texts.clear()
            self.generation = generation

    def _cached(self, root, url):
        entry = self.texts.get((root, url))
        if entry and time.monotonic() < entry[0]:
            return entry[1]
        return None

    async def _extract(self, root, url, ctx):
        materials = self.materials
        doc = materials._get_cached_attachment(root, url)
        if doc is None:
            limit = MAX_FILE if _extension(url) == ".pdf" else MAX_TEXT_FILE
            # Never start an interactive sign-in from a bulk search.
            doc = await materials.portal.fetch(
                url, root, ctx, limit=limit, allow_sign_in=False
            )
        if doc.content.startswith(b"%PDF-"):
            extracted = await materials._run_pdf_worker(doc.content, "text")
            return {"pages": extracted["pages"], "truncated": extracted["truncated"]}
        if b"\x00" in doc.content or doc.media_type in ("text/html", "application/pdf"):
            return {"pages": [], "truncated": False}
        text = " ".join(doc.content.decode("utf-8", errors="replace").split())
        return {"pages": [{"page": None, "label": None, "text": text}], "truncated": False}

    async def _index(self, root, pending, ctx, deadline):
        queue = list(pending)
        stats = {"failed": 0, "rate_limited": False}

        async def worker():
            while queue and time.monotonic() < deadline and not stats["rate_limited"]:
                url = queue.pop(0)
                try:
                    async with asyncio.timeout(max(0.01, deadline - time.monotonic())):
                        entry = await self._extract(root, url, ctx)
                except TimeoutError:
                    queue.insert(0, url)
                    return
                except CoursesError as error:
                    if str(error).startswith("RATE_LIMITED:"):
                        queue.insert(0, url)
                        stats["rate_limited"] = True
                        return
                    stats["failed"] += 1
                    entry = {"pages": [], "truncated": False, "failed": True}
                except ValueError:
                    stats["failed"] += 1
                    entry = {"pages": [], "truncated": False, "failed": True}
                self.texts[(root, url)] = (time.monotonic() + INDEX_TTL, entry)

        await asyncio.gather(*(worker() for _ in range(WORKERS)))
        return stats

    async def search(self, code, snapshot, query, extension, cursor, ctx):
        needle = fold(" ".join(query.split()))
        if not needle:
            raise CoursesError("INVALID_QUERY: Supply a keyword or phrase to search for.")
        if cursor < 0:
            raise CoursesError("INVALID_CURSOR: Use a nonnegative cursor.")
        ext = extension.strip().lower().lstrip(".")
        materials = self.materials
        root = await materials.home(snapshot, code)
        crawl = await materials.pages(code, snapshot, "", 0, ctx)
        self._sync_identity()
        candidates = [
            row
            for row in materials.found_attachments.get(root, [])
            if searchable(row["url"])
            and (not ext or _extension(row["url"]) == "." + ext)
        ]
        pending = [
            row["url"] for row in candidates if self._cached(root, row["url"]) is None
        ]
        stats = {"failed": 0}
        if pending:
            deadline = time.monotonic() + CALL_BUDGET_SECONDS
            stats = await self._index(
                root, pending[:MAX_NEW_FILES_PER_CALL], ctx, deadline
            )

        matches = []
        indexed = failed = truncated = 0
        for row in candidates:
            entry = self._cached(root, row["url"])
            if entry is None:
                continue
            indexed += 1
            failed += bool(entry.get("failed"))
            truncated += bool(entry["truncated"])
            hits = []
            for page in entry["pages"]:
                if snippet := snippet_from_text(page["text"], needle):
                    hits.append(
                        {"page": page["page"], "label": page["label"], "snippet": snippet}
                    )
            if hits:
                matches.append(
                    {
                        "title": row["title"],
                        "url": row["url"],
                        "filename": row["filename"],
                        "found_on": row["found_on"],
                        "matching_pages": [hit["page"] for hit in hits],
                        "pages": hits[:PAGES_PER_FILE],
                    }
                )
        remaining = len(candidates) - indexed
        return {
            "source": root,
            "complete": crawl["complete"] and remaining == 0 and failed == 0,
            "files_searched": indexed - failed,
            "files_pending": remaining,
            "files_failed": failed,
            "files_truncated": truncated,
            **batch(matches, cursor, 20),
        }
