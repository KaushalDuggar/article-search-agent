import logging
import time
import functools
from datetime import datetime

# Configure a single logger for the entire agent
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("article_agent")


def node_logger(func):
    """
    Decorator for LangGraph node functions.

    Logs:
      - Node entry: timestamp + node name + incoming state summary
      - Node exit:  timestamp + node name + duration in ms
    """
    node_name = func.__name__

    @functools.wraps(func)
    def wrapper(state):
        enter_time = time.perf_counter()
        logger.info(
            ">>> ENTER  [%s]  topic=%r  sources=%s  retry=%s",
            node_name,
            getattr(state, "topic", "?"),
            getattr(state, "selected_sources", []),
            getattr(state, "retry_count", 0),
        )

        result = func(state)

        duration_ms = (time.perf_counter() - enter_time) * 1000
        logger.info(
            "<<< EXIT   [%s]  duration=%.1f ms",
            node_name,
            duration_ms,
        )
        return result

    return wrapper
