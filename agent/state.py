from typing import Optional
from pydantic import BaseModel, Field


class ArticleResult(BaseModel):
    title: str
    url: str
    source: str
    snippet: str
    relevance_score: float = 0.0


class AgentState(BaseModel):
    # Input
    topic: str
    selected_sources: list[str] = Field(default_factory=list)

    # Query layer
    queries: list[str] = Field(default_factory=list)

    # Search layer
    raw_results: list[dict] = Field(default_factory=list)

    # Filter layer
    filtered_results: list[dict] = Field(default_factory=list)
    deduplicated_results: list[dict] = Field(default_factory=list)

    # Control flow
    retry_count: int = 0
    search_engine_used: str = "tavily"

    # Output
    final_output: list[ArticleResult] = Field(default_factory=list)
    error_message: Optional[str] = None
