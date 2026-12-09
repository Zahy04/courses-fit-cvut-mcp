"""Save discovered attachments into folders the user approves once per session."""

import asyncio
import os
import secrets
from pathlib import Path
from urllib.parse import unquote, urlsplit

from pydantic import BaseModel

from .auth import CoursesError


class AllowDownloads(BaseModel):
    approve: bool


def supports_form_elicitation(ctx):
    try:
        capabilities = ctx.session.client_params.capabilities
    except AttributeError:
        return False
    elicitation = getattr(capabilities, "elicitation", None)
    return elicitation is not None and (
        getattr(elicitation, "form", None) is not None
        or getattr(elicitation, "url", None) is None
    )


def safe_filename(name):
    name = (name or "").strip()
    if (
        not name
        or name in (".", "..")
        or any(c in name for c in "/\\\x00")
        or len(name.encode("utf-8", errors="replace")) > 255
    ):
        raise CoursesError("INVALID_FILENAME: Use a plain file name without folders.")
    return name


def _inside(path, folder):
    return path == folder or path.is_relative_to(folder)


class Downloads:
    """Per-connection download approvals. Nothing is written outside approved folders."""

    def __init__(self, preapproved=None):
        self.approved = []
        self.declined = set()
        self.lock = asyncio.Lock()
        self.default = None
        if preapproved:
            folder = Path(preapproved).expanduser()
            if not folder.is_absolute():
                raise CoursesError("The download folder must be an absolute path.")
            self.default = folder.resolve()
            self.approved.append(self.default)

    def clear(self):
        self.approved.clear()
        self.declined.clear()

    def folder(self, directory):
        if not directory:
            if self.default is None:
                raise CoursesError(
                    "DOWNLOAD_DIR_REQUIRED: Supply an absolute directory to save into."
                )
            return self.default
        folder = Path(directory).expanduser()
        if not folder.is_absolute():
            raise CoursesError("INVALID_DIRECTORY: Use an absolute directory path.")
        return folder.resolve()

    async def approve(self, folder, ctx):
        async with self.lock:
            if any(_inside(folder, ok) for ok in self.approved):
                return
            if folder in self.declined:
                raise CoursesError(
                    "DOWNLOAD_DECLINED: Saving into this folder was declined for this session."
                )
            if ctx is None or not supports_form_elicitation(ctx):
                raise CoursesError(
                    "DOWNLOAD_NOT_APPROVED: This MCP client cannot show approval prompts. "
                    "Restart the server with --download-dir /absolute/folder to pre-approve a folder."
                )
            result = await ctx.elicit(
                f"May FIT Courses save course files into {folder} (including its subfolders) for this session?",
                AllowDownloads,
            )
            if result.action == "accept" and result.data.approve:
                self.approved.append(folder)
                return
            self.declined.add(folder)
            raise CoursesError(
                "DOWNLOAD_DECLINED: Saving into this folder was declined for this session."
            )

    def write(self, folder, filename, content, overwrite):
        folder.mkdir(parents=True, exist_ok=True)
        real = folder.resolve()
        if not any(_inside(real, ok) for ok in self.approved):
            raise CoursesError("INVALID_DIRECTORY: The folder resolves outside the approved one.")
        target = real / filename
        if target.is_symlink() or (target.exists() and not target.is_file()):
            raise CoursesError("INVALID_FILENAME: The target exists and is not a regular file.")
        existed = target.exists()
        if existed and not overwrite:
            raise CoursesError(
                "FILE_EXISTS: The file already exists. Pass overwrite=true or another filename."
            )
        temp = real / f".{filename[:200]}.{secrets.token_hex(4)}.part"
        fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(content)
            os.replace(temp, target)
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
        return target, existed


async def download(materials, downloads, code, snapshot, url, directory, filename, overwrite, ctx):
    root, target = await materials.reference(snapshot, code, url, "attachment")
    folder = downloads.folder(directory)
    if filename:
        filename = safe_filename(filename)
    await downloads.approve(folder, ctx)
    doc = await materials._fetch_attachment_doc(root, target, ctx, force_full=True)
    name = filename or safe_filename(unquote(urlsplit(doc.url).path.rsplit("/", 1)[-1]))
    try:
        path, existed = await asyncio.to_thread(
            downloads.write, folder, name, doc.content, overwrite
        )
    except OSError:
        raise CoursesError("WRITE_FAILED: Could not save the file into the folder.") from None
    return {
        "source": doc.url,
        "path": str(path),
        "filename": name,
        "media_type": doc.media_type or None,
        "bytes": len(doc.content),
        "overwritten": existed,
    }
