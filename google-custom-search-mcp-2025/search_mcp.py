#!/usr/bin/env python3
# pip install fastmcp playwright trafilatura aiohttp pydantic
# playwright install chromium

"""
Google Custom Search + 본문 크롤링을 FastMCP 서버로 제공

크롤링은 브라우저 풀(단일 chromium 재사용) 위에서 동작하며,
안티 디텍션 설정을 적용한 컨텍스트를 사용한다.
"""
import asyncio
import os
import random
import sys
from typing import Optional

import aiohttp
import trafilatura
from fastmcp import FastMCP
from playwright.async_api import Browser, BrowserContext, Route, async_playwright
from pydantic import Field

# --------------------------------------------------------------------------
# 우회 설정
# --------------------------------------------------------------------------

VIEWPORTS = (
    {"width": 1920, "height": 1080},
    {"width": 1366, "height": 768},
    {"width": 1536, "height": 864},
    {"width": 1440, "height": 900},
    {"width": 1280, "height": 720},
)

USER_AGENTS = (
    # Chrome - Windows
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    # Chrome - Mac
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    # Firefox
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:123.0) Gecko/20100101 Firefox/123.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10.15; rv:123.0) Gecko/20100101 Firefox/123.0",
    # Safari
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.3 Safari/605.1.15",
)

EXTRA_HTTP_HEADERS = {
    "Accept-Language": "ko-KR,ko;q=0.9,en-US;q=0.8,en;q=0.7",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    "DNT": "1",
    "Upgrade-Insecure-Requests": "1",
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "none",
    "Sec-Fetch-User": "?1",
    "Cache-Control": "max-age=0",
    "Referer": "https://www.google.com/",
}

ANTI_DETECTION_SCRIPT = """
// Override navigator.webdriver
Object.defineProperty(navigator, 'webdriver', {
    get: () => false,
});

// Remove automation fingerprints
delete window.cdc_adoQpoasnfa76pfcZLmcfl_Array;
delete window.cdc_adoQpoasnfa76pfcZLmcfl_Promise;
delete window.cdc_adoQpoasnfa76pfcZLmcfl_Symbol;

// Add Chrome object for fingerprinting evasion
window.chrome = { runtime: {} };

// Modify screen and navigator properties
Object.defineProperty(screen, 'width', { value: window.innerWidth });
Object.defineProperty(screen, 'height', { value: window.innerHeight });
Object.defineProperty(screen, 'availWidth', { value: window.innerWidth });
Object.defineProperty(screen, 'availHeight', { value: window.innerHeight });

// Add language features
Object.defineProperty(navigator, 'languages', {
    get: () => ['en-US', 'en'],
});

// Simulate random number of plugins
Object.defineProperty(navigator, 'plugins', {
    get: () => {
        const plugins = [];
        for (let i = 0; i < 5 + Math.floor(Math.random() * 5); i++) {
            plugins.push({
                name: 'Plugin ' + i,
                description: 'Description ' + i,
                filename: 'plugin' + i + '.dll',
            });
        }
        return plugins;
    },
});
"""

BLOCKED_RESOURCE_TYPES = frozenset({"image", "stylesheet", "font", "media"})
PAGE_TIMEOUT_MS = 20000
MAX_CONCURRENT_CRAWLS = 5


def get_random_viewport() -> dict[str, int]:
    """뷰포트 크기를 무작위로 하나 고른다."""
    return random.choice(VIEWPORTS)


def get_random_user_agent() -> str:
    """User-Agent를 무작위로 하나 고른다."""
    return random.choice(USER_AGENTS)


def get_playwright_args(viewport: dict[str, int]) -> list[str]:
    """chromium 실행 인자를 만든다."""
    return [
        # 필수 보안/안정성 설정
        "--no-sandbox",
        "--disable-setuid-sandbox",
        "--disable-dev-shm-usage",
        # 성능 최적화
        "--disable-gpu",
        "--disable-webgl",
        "--disable-accelerated-2d-canvas",
        "--memory-pressure-off",
        "--max_old_space_size=4096",
        # 불필요한 기능 비활성화
        "--disable-extensions",
        "--disable-default-apps",
        "--disable-sync",
        "--no-first-run",
        "--disable-infobars",
        "--disable-background-timer-throttling",
        "--disable-backgrounding-occluded-windows",
        # 탐지 회피
        "--disable-blink-features=AutomationControlled",
        "--disable-features=IsolateOrigins,site-per-process",
        # 뷰포트 설정
        f"--window-size={viewport['width']},{viewport['height']}",
    ]


async def _block_heavy_resources(route: Route) -> None:
    """이미지/폰트/스타일시트/미디어 요청을 끊어 로딩을 가볍게 한다."""
    if route.request.resource_type in BLOCKED_RESOURCE_TYPES:
        await route.abort()
    else:
        await route.continue_()


# --------------------------------------------------------------------------
# 브라우저 프로세스 관리
# --------------------------------------------------------------------------


class BrowserPool:
    """chromium 프로세스를 한 번만 띄워 재사용한다.

    매 호출마다 브라우저를 새로 실행하면 수 초가 그냥 나가므로,
    프로세스와 컨텍스트는 유지하고 페이지만 만들었다 닫는다.
    """

    def __init__(self) -> None:
        self._playwright = None
        self._browser: Optional[Browser] = None
        self._context: Optional[BrowserContext] = None
        self._lock = asyncio.Lock()
        self._initialized = False

    async def initialize(self) -> None:
        """브라우저와 컨텍스트를 한 번만 생성한다."""
        async with self._lock:
            if self._initialized:
                return
            try:
                self._playwright = await async_playwright().start()
                viewport = get_random_viewport()
                self._browser = await self._playwright.chromium.launch(
                    headless=True,
                    args=get_playwright_args(viewport),
                )
                self._context = await self._browser.new_context(
                    user_agent=get_random_user_agent(),
                    viewport=viewport,
                    extra_http_headers=EXTRA_HTTP_HEADERS,
                    java_script_enabled=True,
                    ignore_https_errors=True,
                    locale="en-US",
                )
                self._context.set_default_timeout(PAGE_TIMEOUT_MS)
                await self._context.add_init_script(ANTI_DETECTION_SCRIPT)
                await self._context.route("**/*", _block_heavy_resources)
                self._initialized = True
            except Exception:
                await self._cleanup_unlocked()
                raise

    async def is_healthy(self) -> bool:
        """브라우저가 살아 있는지 확인한다."""
        if not self._initialized or self._browser is None or self._context is None:
            return False
        try:
            return self._browser.is_connected()
        except Exception:
            return False

    async def get_page(self):
        """새 페이지를 얻는다. 브라우저가 죽어 있으면 되살린 뒤 준다."""
        await self.initialize()
        if not await self.is_healthy():
            await self.restart()
        return await self._context.new_page()

    async def restart(self) -> None:
        """브라우저를 정리하고 다시 띄운다."""
        await self.cleanup()
        await self.initialize()

    async def cleanup(self) -> None:
        """브라우저와 playwright 드라이버를 정리한다."""
        async with self._lock:
            await self._cleanup_unlocked()

    async def _cleanup_unlocked(self) -> None:
        for closer in (
            getattr(self._context, "close", None),
            getattr(self._browser, "close", None),
            getattr(self._playwright, "stop", None),
        ):
            if closer is None:
                continue
            try:
                await closer()
            except Exception as e:
                print(f"브라우저 정리 중 오류: {e}", file=sys.stderr)
        self._context = None
        self._browser = None
        self._playwright = None
        self._initialized = False


_pool = BrowserPool()


# --------------------------------------------------------------------------
# MCP 툴
# --------------------------------------------------------------------------

mcp = FastMCP("Search MCP")


@mcp.tool()
async def url_crawl(
    urls: list[str] = Field(description="크롤링할 웹 페이지 주소 리스트")
) -> dict[str, str]:
    """
    playwright를 사용하여 웹 페이지 주소 리스트를 크롤링하여 html 전문을 추출합니다.
    trafilatura를 사용하여 html 전문에서 본문을 추출합니다.
    추출된 본문을 반환합니다.
    """
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_CRAWLS)

    async def crawl_one(url: str) -> tuple[str, str]:
        async with semaphore:
            page = None
            try:
                page = await _pool.get_page()
                await page.goto(url, timeout=PAGE_TIMEOUT_MS, wait_until="domcontentloaded")
                html = await page.content()
                text = trafilatura.extract(html)
                return url, text if text else "(본문 추출 실패)"
            except Exception as e:
                return url, f"(크롤링 실패: {e})"
            finally:
                if page is not None:
                    try:
                        await page.close()
                    except Exception:
                        pass

    results = await asyncio.gather(*(crawl_one(url) for url in urls))
    return dict(results)


@mcp.tool()
async def google_search(
    query: str = Field(description="검색할 키워드 또는 질문"),
    count: int = Field(5, description="검색 결과 개수 (5-10)", ge=5, le=10),
    language: str = Field("en", description="검색 언어 코드 (ko, en, ja, ...)", pattern="^(ko|en|ja|zh|zh-cn|zh-tw|es|fr|de|ru|pt|it|ar|hi|th|vi|tr|nl|sv|da|no|fi|pl|cs|hu|ro|bg|hr|sk|sl|et|lv|lt)$"),
    date_restrict: str = Field(None, description="검색 날짜 범위 (d1: 1일, w1: 1주, m1: 1개월, m3: 3개월, m6: 6개월, y1: 1년)", pattern="^(d1|w1|m1|m3|m6|y1)?$")
) -> str:
    """Google Custom Search API를 사용하여 웹 검색을 수행합니다."""
    api_key = os.getenv("GOOGLE_API_KEY")
    search_engine_id = os.getenv("SEARCH_ENGINE_KEY")
    if not api_key or not search_engine_id:
        return "환경변수 GOOGLE_API_KEY, SEARCH_ENGINE_KEY가 필요합니다."
    if not query.strip():
        return "검색어가 비어있습니다."
    params = {
        'key': api_key,
        'cx': search_engine_id,
        'q': query,
        'num': min(count, 10),
    }
    if language:
        params['lr'] = f'lang_{language}'
    if date_restrict:
        params['dateRestrict'] = date_restrict
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as session:
            async with session.get('https://www.googleapis.com/customsearch/v1', params=params) as resp:
                if resp.status != 200:
                    return f"Google API 오류: status {resp.status}"
                data = await resp.json()
                if 'error' in data:
                    return f"Google API error: {data['error'].get('message', 'Unknown error')}"
    except Exception as e:
        return f"검색 중 오류 발생: {str(e)}"
    items = data.get('items', [])
    if not items:
        return f"'{query}' 검색 결과가 없습니다."
    result_text = f"검색어: {query}\n검색 결과 {len(items)}개:\n\n"
    for i, item in enumerate(items, 1):
        result_text += f"{i}. {item.get('title', '제목 없음')}\n"
        result_text += f"   URL: {item.get('link', '')}\n"
        result_text += f"   요약: {item.get('snippet', '요약 없음')}\n\n"
    return result_text


if __name__ == "__main__":
    # stdio transport는 stdout으로 JSON-RPC를 주고받으므로 로그는 stderr로만 낸다.
    print("🌐 구글 검색 FastMCP 서버 시작", file=sys.stderr)
    print("지원 기능: google_search, url_crawl", file=sys.stderr)
    try:
        mcp.run(transport="stdio")
    finally:
        try:
            asyncio.run(_pool.cleanup())
        except Exception as e:
            print(f"종료 시 브라우저 정리 실패: {e}", file=sys.stderr)
