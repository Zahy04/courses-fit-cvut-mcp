import asyncio
import io
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from pypdf import PdfWriter

from fit_courses import auth as auth_module
from fit_courses.auth import IDP, ORIGIN, Authentication, CoursesError
from fit_courses.http import Document, Portal, within
from fit_courses.materials import Materials, extract_heading_section, parse
from fit_courses.pdf import extract
from fit_courses.server import create_server

ROOT = ORIGIN + "/BI-DEMO/@B232/"


def test_course_boundaries():
    assert within(ROOT + "lecture/a.html", ROOT)
    assert within(ROOT.rstrip("/"), ROOT)
    for url in (
        ORIGIN + "/BI-DEMO/",
        ROOT + "%2e%2e/file",
        "https://outside.example/a",
        ROOT + "@B241/index.html",
        ROOT + "%252e%252e/secret",
    ):
        assert not within(url, ROOT)
    assert not within(ORIGIN + "/other/", ORIGIN + "/demo")


def test_parse_navigation_and_fallback():
    page = b"""<html><title>Title</title><body><nav id="nav"><ul><li><a href="unit/">Unit</a>
    <ul><li><a href="unit/week.html#top">Week</a></li></ul></li></ul></nav>
    <h1>Overview</h1><p><a href="lab.pdf">Lab</a> <a href="https://example.org/">Moodle</a></p>
    <script>hidden()</script></body></html>"""
    title, nav, links, main = parse(Document(ROOT, page, "text/html", len(page)), ROOT)
    assert title == "Overview"
    assert nav[-1]["breadcrumb"] == ["Unit", "Week"]
    assert nav[-1]["url"].endswith("/week.html")
    assert [r["kind"] for r in links] == ["attachment", "link"]
    assert not main.select("nav,script")


@pytest.mark.asyncio
async def test_catalogue_metadata_and_reference_provenance():
    site = Materials(None)
    site.catalogue = AsyncMock(
        return_value={
            "courses": {
                "BI-X.1": {"nameCs": "Přednášky", "homepage": ROOT},
                "BI-Y": {
                    "homepage": "https://moodle.example/",
                    "classesLang": "cs",
                    "active": True,
                },
                "BI-Z": {},
            }
        }
    )
    rows = (await site.find("", "all", None, None, 0))["results"]
    assert [r["homepage_state"] for r in rows] == ["courses", "external", "absent"]
    assert (await site.find("prednasky", "all", None, None, 0))["results"] == [rows[0]]
    assert (await site.find("", "all", True, "cs", 0))["results"] == [rows[1]]
    with pytest.raises(CoursesError, match="UNKNOWN_REFERENCE"):
        await site.reference("all", "BI-X.1", ROOT + "private.pdf", "attachment")


def context(action="accept"):
    capability = SimpleNamespace(form={}, url=None)
    ctx = SimpleNamespace(
        session=SimpleNamespace(
            client_params=SimpleNamespace(
                capabilities=SimpleNamespace(elicitation=capability)
            )
        )
    )
    ctx.elicit = AsyncMock(
        return_value=SimpleNamespace(action=action, data=SimpleNamespace(approve=True))
    )
    return ctx


@pytest.mark.asyncio
@pytest.mark.parametrize("decision", ["accept", "decline", "cancel"])
async def test_cookie_expiry_and_session_consent(monkeypatch, decision):
    config = {"COURSES_OAUTH_ACCESS_TOKEN": "expired"}
    auth = Authentication(config)
    ctx = context(decision)
    login = AsyncMock(side_effect=["fresh1", "fresh2"])
    monkeypatch.setattr(auth_module, "browser_login", login)
    if decision == "accept":
        await asyncio.gather(auth.sign_in(ctx, 0), auth.sign_in(ctx, 0))
        await auth.sign_in(ctx, 1)
        assert login.await_count == 2 and auth.token == "fresh2"
    else:
        for _ in range(2):
            with pytest.raises(CoursesError, match="DECLINED"):
                await auth.sign_in(ctx, 0)
        login.assert_not_awaited()
    ctx.elicit.assert_awaited_once()
    assert Authentication(config).approval == "unasked"


@pytest.mark.asyncio
async def test_failed_login_and_public_read(monkeypatch):
    auth = Authentication({"COURSES_USERNAME": "test", "COURSES_PASSWORD": "fixture"})
    login = AsyncMock(side_effect=CoursesError("AUTH_FAILED: fixture"))
    monkeypatch.setattr(auth_module, "browser_login", login)
    for _ in range(2):
        with pytest.raises(CoursesError, match="AUTH_FAILED"):
            await auth.sign_in(context(), 0)
    login.assert_awaited_once()


@pytest.mark.asyncio
async def test_redirect_status_limits_and_cookie_scope():
    auth = Authentication({"COURSES_OAUTH_ACCESS_TOKEN": "fixture"})
    portal = Portal(auth)
    await portal.client.aclose()

    def respond(request):
        assert request.url.host == "courses.fit.cvut.cz"
        cookie = request.headers.get("cookie")
        path = request.url.path
        if path.endswith("/public"):
            assert not cookie
            return httpx.Response(200, text="public")
        if path.endswith("/protected"):
            if not cookie:
                return httpx.Response(303, headers={"location": IDP + "/login.html"})
            assert cookie == "oauth_access_token=fixture"
            return httpx.Response(200, text="protected")
        if path.endswith("/outside"):
            return httpx.Response(302, headers={"location": "https://outside.example/"})
        if path.endswith("/large"):
            return httpx.Response(200, content=b"1234")
        if path.endswith("/missing"):
            return httpx.Response(404)
        return httpx.Response(403)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        portal.client = client
        assert (
            await portal.fetch(ROOT + "protected", ROOT, context())
        ).content == b"protected"
        assert auth.outcome == "verified"
        assert (
            await portal.fetch(ROOT + "public", ROOT, context())
        ).content == b"public"
        for path, error in [
            ("outside", "OUTSIDE_COURSE"),
            ("large", "TOO_LARGE"),
            ("missing", "NOT_FOUND"),
            ("denied", "FORBIDDEN"),
        ]:
            with pytest.raises(CoursesError, match=error):
                await portal.fetch(ROOT + path, ROOT, context(), limit=3)


def test_pdf_range_and_scan():
    writer = PdfWriter()
    for _ in range(35):
        writer.add_blank_page(width=100, height=100)
    buf = io.BytesIO()
    writer.write(buf)
    data = buf.getvalue()
    result = extract(data, 1, 35, 0)
    assert len(result["pages"]) == 30 and result["next_page"] == 31
    assert result["pages"][0]["has_text"] is False
    assert result["pages"][0]["image_count"] == 0
    assert extract(data, 36, 36, 0)["error"].startswith("INVALID_RANGE")


@pytest.mark.asyncio
async def test_retry_after_blocks_immediate_retry():
    portal = Portal(Authentication({}))
    await portal.client.aclose()
    calls = []

    def cooldown(request):
        calls.append(request.url)
        return httpx.Response(429, headers={"Retry-After": "30"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(cooldown)) as client:
        portal.client = client
        for _ in range(2):
            with pytest.raises(CoursesError, match="RATE_LIMITED"):
                await portal.fetch(ROOT, ROOT)
        assert len(calls) == 1


@pytest.mark.asyncio
async def test_heading_and_page_continuation():
    raw = (
        "<title>Syllabus</title><main><h1>Start</h1><h2 id='week'>Week 1</h2>"
        "<p>" + "a" * 16500 + "</p><h2>Week 2</h2><p>Stop</p></main>"
    ).encode()
    doc = Document(ROOT + "index.html", raw, "text/html", len(raw))
    site = Materials(
        SimpleNamespace(auth=Authentication({}), fetch=AsyncMock(return_value=doc))
    )
    site.home = AsyncMock(return_value=ROOT)
    first = await site.read("X", "B232", "", "week", 0, None)
    second = await site.read(
        "X", "B232", first["source"], "week", first["next_offset"], None
    )
    assert first["source"] == doc.url and first["text"].startswith("## Week 1")
    assert second["next_offset"] is None and second["text"].rstrip().endswith("a")


@pytest.mark.asyncio
async def test_course_search_finds_page_text_after_inaccessible_links(monkeypatch):
    auth = Authentication({"COURSES_OAUTH_ACCESS_TOKEN": "fixture"})
    portal = Portal(auth)
    await portal.client.aclose()
    sign_in = AsyncMock()
    monkeypatch.setattr(auth, "sign_in", sign_in)
    calls = []

    def respond(request):
        calls.append(str(request.url))
        path = request.url.path
        if path.endswith("/old.html"):
            return httpx.Response(404)
        if path.endswith("/restricted.html"):
            return httpx.Response(303, headers={"Location": IDP + "/login.html"})
        if path.endswith("/week/"):
            return httpx.Response(302, headers={"Location": "index.html"})
        if path.endswith("/week/index.html"):
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                text="<main><h1>Week 1</h1><p>Počítačová grafika</p></main>",
            )
        assert str(request.url) == ROOT
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            text="""<header><nav><a href="other/">Other</a></nav></header>
            <div id="sidebar"><a href="old.html">Old</a>
            <a href="restricted.html">Restricted</a>
            <a href="week/">Week 1</a><a href="week/index.html">Week 1</a></div>
            <div id="content"><h1>Overview</h1><a href="https://example.org/">External</a></div>""",
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        portal.client = client
        site = Materials(portal)
        site.home = AsyncMock(return_value=ROOT)
        result = await site.search_content(
            "BI-DEMO", "B232", "  pocitacova  grafika ", 0, context()
        )
        assert result["complete"] is False
        assert result["results"] == [
            {
                "title": "Week 1",
                "url": ROOT + "week/index.html",
                "snippet": "Week 1 Počítačová grafika",
            }
        ]
        sign_in.assert_not_awaited()
        assert calls.count(ROOT + "week/index.html") == 1
        assert ROOT + "other/" not in calls
        page = await site.read(
            "BI-DEMO", "B232", result["results"][0]["url"], "", 0, context()
        )
        assert "Počítačová grafika" in page["text"]
        with pytest.raises(CoursesError, match="INVALID_QUERY"):
            await site.search_content("BI-DEMO", "B232", " ", 0, context())


def test_heading_extraction_ignores_code_block_comments():
    md = (
        "# Top\n\n## Setup\n\n```python\n# not a heading\nx = 1\n```\n\n"
        "Still inside setup.\n\n## Next\n\nDone.\n"
    )
    section = extract_heading_section(md, "Setup")
    assert section is not None
    assert "# not a heading" in section
    assert "Still inside setup." in section
    assert "## Next" not in section


@pytest.mark.asyncio
async def test_szz_portal_entries_in_all_catalogue():
    portal = SimpleNamespace(
        auth=Authentication({}),
        fetch=AsyncMock(
            return_value=Document(
                ORIGIN + "/data/courses-all.json",
                b'{"semester": "B261", "courses": {"BI-X": {"nameCs": "Test", "homepage": "https://courses.fit.cvut.cz/BI-X/"}}}',
                "application/json",
                120,
            )
        ),
    )
    site = Materials(portal)
    found = await site.find("SZZ", "all", None, None, 0)
    assert found["results"][0]["code"] == "SZZ"
    assert found["results"][0]["homepage"] == ORIGIN + "/SZZ/"
    assert await site.home("all", "SFE") == ORIGIN + "/SFE/"


@pytest.mark.asyncio
async def test_protected_url_skips_redundant_anonymous_fetch_while_public_stays_anonymous():
    auth = Authentication({"COURSES_OAUTH_ACCESS_TOKEN": "fixture"})
    portal = Portal(auth)
    await portal.client.aclose()
    seen = []

    def respond(request):
        cookie = request.headers.get("cookie")
        seen.append((request.method, request.url.path, bool(cookie)))
        if request.url.path.endswith("/public.html"):
            return httpx.Response(200, text="public")
        if not cookie:
            return httpx.Response(303, headers={"location": IDP + "/login.html"})
        return httpx.Response(200, text="ok")

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        portal.client = client
        await portal.fetch(ROOT + "a.html", ROOT, context(), method="HEAD")
        await portal.fetch(ROOT + "a.html", ROOT, context(), method="GET")
        await portal.fetch(ROOT + "public.html", ROOT, context(), method="GET")
    # First fetch tried anonymous then cookie; second fetch of same URL went straight with cookie;
    # sibling public URL still went anonymously without leaking the cookie.
    assert seen == [
        ("HEAD", "/BI-DEMO/@B232/a.html", False),
        ("HEAD", "/BI-DEMO/@B232/a.html", True),
        ("GET", "/BI-DEMO/@B232/a.html", True),
        ("GET", "/BI-DEMO/@B232/public.html", False),
    ]


@pytest.mark.asyncio
async def test_search_pagination_reuses_crawl_cache():
    calls = 0

    def respond(request):
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            text="<main><h1>Intro</h1><p>Security topic</p></main>",
        )

    portal = Portal(Authentication({}))
    await portal.client.aclose()
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        portal.client = client
        site = Materials(portal)
        site.home = AsyncMock(return_value=ROOT)
        r1 = await site.search_content("BI-DEMO", "B232", "security", 0, context())
        r2 = await site.search_content("BI-DEMO", "B232", "intro", 0, context())
        assert len(r1["results"]) == 1 and len(r2["results"]) == 1
        assert calls == 1


@pytest.mark.asyncio
async def test_attachment_pdf_cache_text_file_and_image_render():
    writer = PdfWriter()
    for _ in range(3):
        writer.add_blank_page(width=200, height=150)
    pdf_buf = io.BytesIO()
    writer.write(pdf_buf)
    pdf_bytes = pdf_buf.getvalue()
    json_bytes = b'{"news": ["exam on monday"]}'
    bin_bytes = b"\x89PNG\r\n\x1a\n\x00\x00"
    pdf_fetches = 0

    def respond(request):
        nonlocal pdf_fetches
        path = request.url.path
        if path.endswith("/slides.pdf"):
            pdf_fetches += 1
            return httpx.Response(
                200, headers={"Content-Type": "application/pdf"}, content=pdf_bytes
            )
        if path.endswith("/news.json"):
            if request.method == "HEAD":
                return httpx.Response(
                    200,
                    headers={
                        "Content-Type": "application/json",
                        "Content-Length": str(len(json_bytes)),
                    },
                )
            return httpx.Response(
                200, headers={"Content-Type": "application/json"}, content=json_bytes
            )
        if path.endswith("/archive.zip"):
            return httpx.Response(
                200,
                headers={
                    "Content-Type": "application/zip",
                    "Content-Length": str(len(bin_bytes)),
                },
            )
        return httpx.Response(404)

    portal = Portal(Authentication({}))
    await portal.client.aclose()
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        portal.client = client
        site = Materials(portal)
        site.home = AsyncMock(return_value=ROOT)
        site.refs[ROOT] = {
            ROOT + "slides.pdf": "attachment",
            ROOT + "news.json": "attachment",
            ROOT + "archive.zip": "attachment",
        }
        # Two paginated PDF calls + image render should fetch the PDF only ONCE.
        p1 = await site.attachment("BI-DEMO", "B232", ROOT + "slides.pdf", 1, 1, 0, context())
        p2 = await site.attachment("BI-DEMO", "B232", ROOT + "slides.pdf", 2, 3, 0, context())
        assert p1["total_pages"] == 3 and len(p2["pages"]) == 2
        assert p1["pages"][0]["image_count"] == 0
        meta, jpeg = await site.attachment_image(
            "BI-DEMO", "B232", ROOT + "slides.pdf", 2, 100, context()
        )
        assert meta["page"] == 2 and meta["total_pages"] == 3
        assert jpeg.startswith(b"\xff\xd8")
        assert pdf_fetches == 1

        # Text/JSON attachment returns bounded text content.
        js = await site.attachment("BI-DEMO", "B232", ROOT + "news.json", 1, None, 0, context())
        assert '"exam on monday"' in js["text"] and js["next_offset"] is None

        # Binary non-PDF attachment returns metadata only (no text key).
        zp = await site.attachment("BI-DEMO", "B232", ROOT + "archive.zip", 1, None, 0, context())
        assert "text" not in zp and zp["media_type"] == "application/zip"

        # Out-of-range page for image render fails cleanly.
        with pytest.raises(CoursesError, match="INVALID_RANGE"):
            await site.attachment_image(
                "BI-DEMO", "B232", ROOT + "slides.pdf", 9, 100, context()
            )


@pytest.mark.asyncio
async def test_server_exposes_read_only_tool_annotations():
    server = create_server({})
    tools = await server.list_tools()
    by_name = {t.name: t for t in tools}
    assert "get_attachment_image" in by_name
    for tool in tools:
        assert tool.annotations is not None
        assert tool.annotations.readOnlyHint is True
        assert tool.annotations.destructiveHint is False
