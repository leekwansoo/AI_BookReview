# book_review_graph.py
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
import os
import sys
from typing import TypedDict

from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from ollama import Client, ChatResponse
from langchain_tavily import TavilySearch
from langgraph.graph import END, START, StateGraph

load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY", "")
os.environ["OLLAMA_API_KEY"] = os.getenv("OLLAMA_API_KEY", "")

llm = ChatOllama(model ="gemma4", temperature=0.2)

class NewsGraphState(TypedDict):
    query: str
    search_results: str
    curated_news: str
    final_digest: str

OLLAMA_TIMEOUT_SECONDS = int(os.getenv("OLLAMA_TIMEOUT_SECONDS", "30"))
OLLAMA_RETRIES = int(os.getenv("OLLAMA_RETRIES", "2"))

_raw_ollama_api_key = os.getenv("OLLAMA_API_KEY", "").strip()
_ollama_headers = (
    {"Authorization": f"Bearer {_raw_ollama_api_key}"}
    if _raw_ollama_api_key
    else None
)

OLLAMA_CLIENT = Client(
    host="https://ollama.com",
    headers=_ollama_headers,
)

MAX_SEARCH_CHARS = 12000
MAX_CURATED_CHARS = 8000


def _trim_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n\n[truncated for runtime stability]"


def _coerce_message_content(response: object) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, list):
        return "\n".join(str(part) for part in content if part is not None).strip()
    return str(content).strip()


def _invoke_llm_with_timeout(prompt: str) -> object:
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(OLLAMA_CLIENT.chat, model="gemma3:4b", messages=[{"role": "user", "content": prompt}], stream=False)
    try:
        return future.result(timeout=OLLAMA_TIMEOUT_SECONDS)
    except FuturesTimeoutError as exc:
        future.cancel()
        raise TimeoutError(
            f"model call exceeded {OLLAMA_TIMEOUT_SECONDS}s hard timeout"
        ) from exc
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def _invoke_llm_with_retries(prompt: str, stage: str) -> str:
    last_error: Exception | None = None
    for attempt in range(1, OLLAMA_RETRIES + 1):
        try:
            response = _invoke_llm_with_timeout(prompt)
            text = _coerce_message_content(response)
            if text:
                return text
            raise RuntimeError("model returned empty content")
        except Exception as exc:
            last_error = exc
            print(
                f"[{stage}] model attempt {attempt}/{OLLAMA_RETRIES} failed: "
                f"{type(exc).__name__}: {exc}"
            )
    raise RuntimeError(f"model invocation failed after {OLLAMA_RETRIES} attempts") from last_error


def _fallback_curated_news(search_results: str, max_items: int = 8) -> str:
    items: list[tuple[str, str]] = []
    current_title = ""
    current_url = ""

    for line in search_results.splitlines():
        line = line.strip()
        if line.startswith("Title: "):
            current_title = line.removeprefix("Title: ").strip()
        elif line.startswith("URL: "):
            current_url = line.removeprefix("URL: ").strip()
            if current_title:
                items.append((current_title, current_url))
                current_title = ""
                current_url = ""
        if len(items) >= max_items:
            break

    if not items:
        return "## Curated Tech Updates\n\nNo high-confidence items were extracted from the search results."

    lines = [
        "## Curated Tech Updates",
        "",
        "Fallback mode was used because the local model call timed out or failed.",
        "",
    ]
    for idx, (title, url) in enumerate(items, start=1):
        lines.append(f"### {idx}. {title}")
        lines.append("Why it matters: Relevant update for IT/AI monitoring.")
        lines.append(f"Source: {url or 'N/A'}")
        lines.append("")
    return "\n".join(lines).strip()


def _fallback_digest(curated_news: str) -> str:
    preview = _trim_text(curated_news, 1800)
    return (
        "## Executive Summary\n"
        "Model summarization was unavailable, so this digest includes a direct curated-news preview.\n\n"
        "## Top Updates\n"
        f"{preview}\n\n"
        "## Watchlist\n"
        "1. AI model release cadence and benchmark reliability\n"
        "2. Enterprise adoption signals for AI agents and copilots\n"
        "3. Semiconductor supply, cloud spend, and valuation pressure"
    )


def _tavily_search(query: str, max_results: int = 10) -> str:
    if not os.getenv("TAVILY_API_KEY"):
        raise ValueError("TAVILY_API_KEY is not set. Add it to your .env file.")

    tool = TavilySearch(max_results=max_results, topic="news")
    raw = tool.invoke(query)

    if isinstance(raw, dict):
        items = raw.get("results", [])
    elif isinstance(raw, list):
        items = raw
    else:
        items = []

    lines: list[str] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title", "")).strip()
        url = str(item.get("url", "")).strip()
        body = str(item.get("content", item.get("snippet", ""))).strip()
        lines.append(f"Title: {title}\nURL: {url}\nSnippet: {body}")

    if not lines:
        return "No search results found."
    return "\n\n".join(lines)

def collect_book_reviews_node(state: NewsGraphState) -> NewsGraphState:
    print("[collect_book_reviews] searching web...")

    query = state["query"]
    search_results = _tavily_search(query=query, max_results=10)
    search_results = _trim_text(search_results, MAX_SEARCH_CHARS)
    print(f"[collect_book_reviews] search complete ({len(search_results)} chars), calling model...")

    curation_prompt = f"""
[IMPORTANT] You MUST write ALL output in Korean. Only URLs and source names may remain in their original language. Do NOT use English anywhere else.

당신은 '한국에서 출간된 도서'의 서평만 수집하는 큐레이터입니다.
해외 원서라도 한국어 번역본이 한국에서 정식 출간되었다면 포함하세요.

Use ONLY the search results below and produce a curated report in markdown.

[Hard Filtering Rules]
- 반드시 아래 조건을 모두 만족하는 항목만 포함:
    1) 한국 내 정식 출간 정보가 명확함
    2) 한국 출판사 정보 또는 국내 출간/유통 정보가 확인됨
    3) 서평/리뷰 대상이 국내 출간본(한국어 번역본 포함)임이 본문에서 확인 가능
- 아래 조건 중 하나라도 해당하면 제외:
    - 해외 원서 중심 리뷰로, 한국 출간본 정보가 없는 경우
    - 해외 베스트셀러 소개 기사로, 국내 출간 여부가 확인되지 않는 경우
    - 한국어 기사라도 도서 출간/판매 기준이 해외판으로만 확인되는 경우
- 한국 출간 여부를 확인할 수 없으면 보수적으로 제외.

Requirements:
- 최근 4주 이내 자료를 우선하되, 부족하면 가장 최근의 신뢰 가능한 자료로 보완.
- 신뢰 가능한 출처를 우선.
- 각 항목에 반드시 포함:
    1) headline (Korean)
    2) why it matters (1-2 lines, Korean)
    3) source name + URL
    4) 한국 출간 근거 한 줄 (예: 한국 출판사명, 국내 출간 표기)
- Return 5-10 items.
- 모든 내용은 한국어로 작성되어야 합니다.

Search query:
{query}

Search results:
{search_results}
"""

    try:
        curated_news = _invoke_llm_with_retries(curation_prompt, "collect_book_reviews")
    except Exception as exc:
        print(f"[collect_book_reviews] model unavailable, using fallback curation: {exc}")
        curated_news = _fallback_curated_news(search_results)

    curated_news = _trim_text(curated_news, MAX_CURATED_CHARS)
    print(f"[collect_book_reviews] model complete ({len(curated_news)} chars)")
    return {
        "query": query,
        "search_results": search_results,
        "curated_news": curated_news,
        "final_digest": "",
    }


def summarize_news_node(state: NewsGraphState) -> NewsGraphState:
    print("[summarize_news] generating final digest...")
    summary_prompt = f"""
[IMPORTANT] 모든 내용은 한국어로 작성되어야 합니다. Only URLs and source names may remain in their original language. Do NOT use English anywhere else.

You are preparing a daily book_review digest for professionals.

Using the curated news below, create:
- A short executive summary (4-6 lines, Korean)
- top 5 list of book_reviews referenced in the curated news (Korean)
- Top 5 updates with concise takeaways (Korean)
- A final section called '주목할 트렌드' with 3 trends to monitor (Korean)
- 모든 내용은 한국어로 작성되어야 합니다.

Curated news:
{state['curated_news']}
"""

    try:
        final_digest = _invoke_llm_with_retries(summary_prompt, "summarize_news")
    except Exception as exc:
        print(f"[summarize_news] model unavailable, using fallback summary: {exc}")
        final_digest = _fallback_digest(state["curated_news"])

    print("[summarize_news] complete")
    return {
        "query": state["query"],
        "search_results": state["search_results"],
        "curated_news": state["curated_news"],
        "final_digest": final_digest,
    }


def build_graph():
    graph_builder = StateGraph(NewsGraphState)

    graph_builder.add_node("collect_book_reviews", collect_book_reviews_node)
    graph_builder.add_node("summarize_news", summarize_news_node)

    graph_builder.add_edge(START, "collect_book_reviews")
    graph_builder.add_edge("collect_book_reviews", "summarize_news")
    graph_builder.add_edge("summarize_news", END)

    return graph_builder.compile()


def run_news_graph(query: str | None = None) -> NewsGraphState:
    default_query = (
        "latest IT industry developments AI advancements AI agents frameworks "
        "tech market news past 48 hours"
    )

    workflow = build_graph()

    initial_state: NewsGraphState = {
        "query": query or default_query,
        "search_results": "",
        "curated_news": "",
        "final_digest": "",
    }

    return workflow.invoke(initial_state)