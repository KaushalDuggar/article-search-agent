from config import SOURCE_CONFIG, MAX_RETRIES
from agent.state import AgentState
from agent.logger import node_logger


@node_logger
def input_parser(state: AgentState) -> AgentState:
    """
    Node 1 — Input Parser

    Validates and normalises the user-supplied sources against SOURCE_CONFIG.
    Unsupported source names are dropped with a warning.
    Resets all downstream state fields so retries start clean.
    """
    from agent.logger import logger

    valid_sources = []
    for s in state.selected_sources:
        key = s.strip().lower()
        if key in SOURCE_CONFIG:
            valid_sources.append(key)
        else:
            logger.warning("input_parser: unknown source %r — skipping", s)

    if not valid_sources:
        logger.error("input_parser: no valid sources found; defaulting to substack + reddit")
        valid_sources = ["substack", "reddit"]

    return state.model_copy(update={
        "selected_sources": valid_sources,
        "queries": [],
        "raw_results": [],
        "filtered_results": [],
        "deduplicated_results": [],
        "retry_count": 0,
        "final_output": [],
        "error_message": None,
    })


@node_logger
def query_builder(state: AgentState) -> AgentState:
    """
    Node 2 — Query Builder

    Constructs one search query per selected source.

    Strategy escalates with each retry:
      retry 0 → exact site-scoped query          e.g. site:substack.com AI agents
      retry 1 → broadened with related terms     e.g. site:substack.com AI agents guide OR tutorial
      retry 2 → drop site filter, use domain     e.g. AI agents substack.com
    """
    queries = []

    for source in state.selected_sources:
        cfg = SOURCE_CONFIG[source]
        topic = state.topic.strip()

        if state.retry_count == 0:
            query = f"{cfg['site_prefix']} {topic}"
        elif state.retry_count == 1:
            query = f"{cfg['site_prefix']} {topic} guide OR tutorial OR overview"
        else:
            query = f"{topic} {cfg['domain']}"

        queries.append(query)

    return state.model_copy(update={"queries": queries})
