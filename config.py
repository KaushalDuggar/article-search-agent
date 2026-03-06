from dotenv import load_dotenv

load_dotenv()

SOURCE_CONFIG: dict[str, dict[str, str]] = {
    "substack":   {"domain": "substack.com",         "site_prefix": "site:substack.com"},
    "reddit":     {"domain": "reddit.com",           "site_prefix": "site:reddit.com"},
    "medium":     {"domain": "medium.com",           "site_prefix": "site:medium.com"},
    "arxiv":      {"domain": "arxiv.org",            "site_prefix": "site:arxiv.org"},
    "hackernews": {"domain": "news.ycombinator.com", "site_prefix": "site:news.ycombinator.com"},
    "devto":      {"domain": "dev.to",               "site_prefix": "site:dev.to"},
    "twitter":    {"domain": "x.com",                "site_prefix": "site:x.com OR site:twitter.com"},
}

RESULTS_THRESHOLD: int = 3
MAX_RETRIES: int = 2
TAVILY_MAX_RESULTS: int = 5
