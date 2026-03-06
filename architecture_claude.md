# Article-Finding Web Search Agent
## Architecture Document

**Version:** 1.0
**Date:** 2026-03-06
**Stack:** Python · LangChain · LangGraph · Tavily API · Perplexity API

---

## 1. Overview

This agent accepts a **topic** and a **list of sources** from the user, then autonomously
constructs optimized search queries, executes them against Tavily and Perplexity APIs,
filters and deduplicates results, and returns a structured list of articles with titles,
URLs, source labels, and snippets.

The orchestration layer is built on **LangGraph** (a directed stateful graph), with
**LangChain** providing prompt templates and tool wrappers. All APIs used are on
**free tiers**, making this zero-cost to run at modest volume.

---

## 2. Tech Stack

| Layer              | Tool / Library             | Role                                              |
|--------------------|----------------------------|---------------------------------------------------|
| Orchestration      | LangGraph 0.2+             | Stateful workflow graph with conditional routing  |
| Tool Wrappers      | LangChain 0.3+             | Prompt templates, tool abstractions               |
| Primary Search     | Tavily Search API (free)   | Structured web search with domain filtering       |
| Secondary Search   | Perplexity AI API (free)   | Fallback search + topic enrichment/summarization  |
| Language           | Python 3.11+               | Runtime                                           |
| Config Management  | python-dotenv              | API key loading from .env                         |
| Output             | Rich / Plain JSON          | Terminal display + structured output              |

### API Free Tier Constraints

| API        | Free Limit          | Strategy                                         |
|------------|---------------------|--------------------------------------------------|
| Tavily     | 1,000 searches/mo   | Primary engine; 1 call per source per topic      |
| Perplexity | ~5 RPM (free tier)  | Fallback only when Tavily results < threshold    |

---

## 3. Project File Structure

```
agents_architecture/
├── agent/
│   ├── __init__.py           # Package marker
│   ├── state.py              # AgentState TypedDict schema
│   ├── nodes.py              # All LangGraph node functions
│   ├── graph.py              # LangGraph graph assembly + compilation
│   └── tools.py              # Tavily + Perplexity tool wrappers
├── config.py                 # API keys, source-to-domain map, thresholds
├── main.py                   # CLI entry point
├── requirements.txt          # Pinned dependencies
├── generate_diagram.py       # Script to regenerate architecture_claude.png
├── architecture_claude.md    # This document
└── architecture_claude.png   # Workflow diagram
```

---

## 4. State Schema (`agent/state.py`)

The entire graph communicates through a single `AgentState` object — a LangGraph-managed
`TypedDict`. Every node reads from and writes to this shared state.

```python
from typing import TypedDict, List, Optional
from dataclasses import dataclass

@dataclass
class ArticleResult:
    title: str
    url: str
    source: str          # e.g. "substack", "reddit"
    snippet: str
    relevance_score: float

class AgentState(TypedDict):
    # --- Input Layer ---
    topic: str                          # Raw user topic, e.g. "AI agents"
    selected_sources: List[str]         # e.g. ["substack", "reddit", "arxiv"]

    # --- Query Layer ---
    queries: List[str]                  # Constructed search strings, one per source

    # --- Search Layer ---
    raw_results: List[dict]             # Unprocessed API responses

    # --- Filter Layer ---
    filtered_results: List[dict]        # Domain-validated results
    deduplicated_results: List[dict]    # After URL deduplication

    # --- Control Flow ---
    retry_count: int                    # Tracks retry attempts (max 2)
    search_engine_used: str             # "tavily" | "perplexity" | "both"

    # --- Output Layer ---
    final_output: List[ArticleResult]   # Structured, formatted articles
    error_message: Optional[str]        # Set if agent hits a hard failure
```

---

## 5. Source-to-Query Mapping (`config.py`)

```python
SOURCE_CONFIG = {
    "substack":   {"domain": "substack.com",         "site_prefix": "site:substack.com"},
    "reddit":     {"domain": "reddit.com",           "site_prefix": "site:reddit.com"},
    "medium":     {"domain": "medium.com",           "site_prefix": "site:medium.com"},
    "arxiv":      {"domain": "arxiv.org",            "site_prefix": "site:arxiv.org"},
    "hackernews": {"domain": "news.ycombinator.com", "site_prefix": "site:news.ycombinator.com"},
    "devto":      {"domain": "dev.to",               "site_prefix": "site:dev.to"},
    "twitter":    {"domain": "x.com",                "site_prefix": "site:x.com OR site:twitter.com"},
}

RESULTS_THRESHOLD = 3     # Minimum articles per source before retry triggers
MAX_RETRIES = 2           # Maximum retry attempts before falling back to Perplexity
TAVILY_MAX_RESULTS = 5    # Per-query result cap (conserves free tier quota)
```

---

## 6. LangGraph Node Definitions (`agent/nodes.py`)

### Node 1: `input_parser`

**Purpose:** Validates and normalizes user input. Ensures sources are in the supported
source map. Initializes retry counter.

```python
def input_parser(state: AgentState) -> AgentState:
    """
    Input:  state.topic, state.selected_sources (raw user input)
    Output: state.selected_sources (normalized), state.retry_count = 0
    """
    valid_sources = [s.lower() for s in state["selected_sources"]
                     if s.lower() in SOURCE_CONFIG]
    return {
        **state,
        "selected_sources": valid_sources,
        "retry_count": 0,
        "queries": [],
        "raw_results": [],
        "filtered_results": [],
        "deduplicated_results": [],
        "final_output": [],
        "error_message": None,
    }
```

---

### Node 2: `query_builder`

**Purpose:** Constructs one optimized search query per selected source. On retry,
applies alternative query strategies (broader terms, synonyms, date-scoped queries).

```python
def query_builder(state: AgentState) -> AgentState:
    """
    Input:  state.topic, state.selected_sources, state.retry_count
    Output: state.queries — one query string per source
    """
    queries = []
    for source in state["selected_sources"]:
        config = SOURCE_CONFIG[source]
        if state["retry_count"] == 0:
            # Standard strategy: site-scoped exact topic
            query = f"{config['site_prefix']} {state['topic']}"
        elif state["retry_count"] == 1:
            # Retry strategy 1: broaden with related terms
            query = f"{config['site_prefix']} {state['topic']} guide OR tutorial OR overview"
        else:
            # Retry strategy 2: drop site filter, rely on domain filter in post-processing
            query = f"{state['topic']} {config['domain']}"
        queries.append(query)
    return {**state, "queries": queries}
```

---

### Node 3: `search_executor`

**Purpose:** Calls the Tavily API for each constructed query. On retry or if Tavily
returns no results, delegates to Perplexity. Aggregates raw results.

```python
def search_executor(state: AgentState) -> AgentState:
    """
    Input:  state.queries, state.retry_count
    Output: state.raw_results, state.search_engine_used
    """
    from agent.tools import tavily_search, perplexity_search

    all_results = []
    engine = "tavily"

    for query in state["queries"]:
        try:
            results = tavily_search(query, max_results=TAVILY_MAX_RESULTS)
            if not results and state["retry_count"] >= 1:
                results = perplexity_search(query)
                engine = "perplexity"
            all_results.extend(results)
        except Exception:
            pass  # Graceful degradation: log and continue

    return {**state, "raw_results": all_results, "search_engine_used": engine}
```

---

### Node 4: `result_filter`

**Purpose:** Removes results whose URLs do not belong to any selected source domain.
This is the primary quality gate.

```python
def result_filter(state: AgentState) -> AgentState:
    """
    Input:  state.raw_results, state.selected_sources
    Output: state.filtered_results
    """
    allowed_domains = {SOURCE_CONFIG[s]["domain"] for s in state["selected_sources"]}
    filtered = [
        r for r in state["raw_results"]
        if any(domain in r.get("url", "") for domain in allowed_domains)
    ]
    return {**state, "filtered_results": filtered}
```

---

### Node 5: `deduplicator`

**Purpose:** Removes duplicate articles. Normalizes URLs (strips tracking params,
trailing slashes) before comparing. Preserves the result with the highest relevance score.

```python
from urllib.parse import urlparse, urlunparse

def normalize_url(url: str) -> str:
    parsed = urlparse(url)
    return urlunparse((parsed.scheme, parsed.netloc, parsed.path, "", "", ""))

def deduplicator(state: AgentState) -> AgentState:
    """
    Input:  state.filtered_results
    Output: state.deduplicated_results
    """
    seen_urls = {}
    for result in state["filtered_results"]:
        normalized = normalize_url(result.get("url", ""))
        if normalized not in seen_urls:
            seen_urls[normalized] = result
        else:
            existing_score = seen_urls[normalized].get("score", 0)
            new_score = result.get("score", 0)
            if new_score > existing_score:
                seen_urls[normalized] = result

    return {**state, "deduplicated_results": list(seen_urls.values())}
```

---

### Node 6: `output_formatter`

**Purpose:** Maps deduplicated raw results into `ArticleResult` dataclasses. Tags each
result with its source label. Sorts by relevance score descending.

```python
def output_formatter(state: AgentState) -> AgentState:
    """
    Input:  state.deduplicated_results, state.selected_sources
    Output: state.final_output
    """
    domain_to_source = {v["domain"]: k for k, v in SOURCE_CONFIG.items()}
    articles = []

    for r in state["deduplicated_results"]:
        url = r.get("url", "")
        source_label = next(
            (label for domain, label in domain_to_source.items() if domain in url),
            "unknown"
        )
        articles.append(ArticleResult(
            title=r.get("title", "Untitled"),
            url=url,
            source=source_label,
            snippet=r.get("content", r.get("snippet", ""))[:300],
            relevance_score=r.get("score", 0.0),
        ))

    articles.sort(key=lambda a: a.relevance_score, reverse=True)
    return {**state, "final_output": articles}
```

---

## 7. Conditional Edge Logic

```python
def should_retry(state: AgentState) -> str:
    """
    Routing function for the conditional edge after result_filter.

    Returns:
        "retry"       — fewer results than threshold AND retries remaining
        "deduplicate" — sufficient results, proceed normally
        "give_up"     — max retries hit, proceed with whatever we have
    """
    result_count = len(state["filtered_results"])
    retry_count  = state["retry_count"]

    if result_count >= RESULTS_THRESHOLD:
        return "deduplicate"
    elif retry_count < MAX_RETRIES:
        return "retry"
    else:
        return "give_up"
```

---

## 8. LangGraph Graph Definition (`agent/graph.py`)

```python
from langgraph.graph import StateGraph, END
from agent.state import AgentState
from agent.nodes import (
    input_parser, query_builder, search_executor,
    result_filter, deduplicator, output_formatter
)

def increment_retry(state: AgentState) -> AgentState:
    return {**state, "retry_count": state["retry_count"] + 1}

def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)

    # Register Nodes
    graph.add_node("input_parser",     input_parser)
    graph.add_node("query_builder",    query_builder)
    graph.add_node("search_executor",  search_executor)
    graph.add_node("result_filter",    result_filter)
    graph.add_node("increment_retry",  increment_retry)
    graph.add_node("deduplicator",     deduplicator)
    graph.add_node("output_formatter", output_formatter)

    # Define Edges
    graph.set_entry_point("input_parser")
    graph.add_edge("input_parser",    "query_builder")
    graph.add_edge("query_builder",   "search_executor")
    graph.add_edge("search_executor", "result_filter")

    # Conditional branching after filter
    graph.add_conditional_edges(
        "result_filter",
        should_retry,
        {
            "retry":       "increment_retry",
            "deduplicate": "deduplicator",
            "give_up":     "deduplicator",   # proceed with partial results
        }
    )

    # Retry loop: increment counter then rebuild queries with new strategy
    graph.add_edge("increment_retry", "query_builder")

    # Happy path
    graph.add_edge("deduplicator",     "output_formatter")
    graph.add_edge("output_formatter", END)

    return graph.compile()
```

---

## 9. Tool Wrappers (`agent/tools.py`)

```python
import os, json, re
from tavily import TavilyClient
from langchain_community.chat_models import ChatPerplexity
from langchain_core.messages import HumanMessage

_tavily = None
_perplexity = None

def tavily_search(query: str, max_results: int = 5) -> list[dict]:
    global _tavily
    if _tavily is None:
        _tavily = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
    response = _tavily.search(query=query, max_results=max_results, search_depth="basic")
    return response.get("results", [])

def perplexity_search(query: str) -> list[dict]:
    """
    Uses Perplexity as a fallback. Prompts it to return structured JSON
    because the free API does not return structured results natively.
    """
    global _perplexity
    if _perplexity is None:
        _perplexity = ChatPerplexity(
            pplx_api_key=os.environ["PERPLEXITY_API_KEY"],
            model="llama-3.1-sonar-small-128k-online",  # free tier model
        )
    prompt = (
        f"Find articles about: {query}. "
        "Return results as a JSON array where each item has: "
        "'title', 'url', 'snippet'. Return ONLY the JSON array."
    )
    response = _perplexity.invoke([HumanMessage(content=prompt)])
    match = re.search(r'\[.*\]', response.content, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            return []
    return []
```

---

## 10. Entry Point (`main.py`)

```python
import os
from dotenv import load_dotenv
from agent.graph import build_graph

load_dotenv()

def run_agent(topic: str, sources: list[str]) -> None:
    graph = build_graph()
    initial_state = {
        "topic": topic,
        "selected_sources": sources,
        "queries": [],
        "raw_results": [],
        "filtered_results": [],
        "deduplicated_results": [],
        "retry_count": 0,
        "search_engine_used": "tavily",
        "final_output": [],
        "error_message": None,
    }
    result = graph.invoke(initial_state)

    print(f"\n=== Results for: '{topic}' ===\n")
    for i, article in enumerate(result["final_output"], 1):
        print(f"{i}. [{article.source.upper()}] {article.title}")
        print(f"   URL:     {article.url}")
        print(f"   Snippet: {article.snippet[:150]}...")
        print(f"   Score:   {article.relevance_score:.2f}\n")

if __name__ == "__main__":
    import sys
    topic   = sys.argv[1] if len(sys.argv) > 1 else "AI agents"
    sources = sys.argv[2].split(",") if len(sys.argv) > 2 else ["substack", "reddit", "arxiv"]
    run_agent(topic, sources)
```

---

## 11. `requirements.txt`

```
langgraph>=0.2.0
langchain>=0.3.0
langchain-community>=0.3.0
langchain-core>=0.3.0
tavily-python>=0.3.0
python-dotenv>=1.0.0
openai>=1.0.0
httpx>=0.27.0
matplotlib>=3.8.0
```

---

## 12. Workflow Summary

```
User Input (topic + sources)
        │
        ▼
[ input_parser ]        — validates sources, initializes state
        │
        ▼
[ query_builder ]       — builds site:domain query per source
        │                 (strategy changes on retry)
        ▼
[ search_executor ]     — calls Tavily (primary) or Perplexity (fallback)
        │
        ▼
[ result_filter ]       — keeps only URLs from selected domains
        │
    ┌───┴──────────────────────────┐
    │                              │
results >= threshold        results < threshold
    │                              │
    ▼                      retry_count < MAX?
[ deduplicator ]                   │
    │                    Yes ──► [increment_retry]
    │                                   │
    │                            [query_builder]  (retry loop)
    │
    ▼                    No  ──► [deduplicator]  (give_up path)
[ output_formatter ]
    │
    ▼
Final ArticleResult list
  (title · URL · source · snippet · score)
```

---

## 13. Key Design Decisions

| Decision | Rationale |
|---|---|
| One Tavily call per source | `site:` filtering is more precise; avoids cross-source result pollution |
| Perplexity as fallback only | Rate-limited free tier; preserve quota for low-result recovery cases |
| URL normalization before dedup | Tavily returns same article with different tracking query params |
| Max 2 retries | Balances Tavily quota consumption against result quality improvement |
| `give_up` routes to `deduplicator`, not `END` | Partial results are always better than returning nothing |
| Template-based query building (no LLM) | Deterministic `site:` queries don't need LLM reasoning; saves tokens and latency |
