"""
Generate architecture_claude.png — Article-Finding Web Search Agent Workflow Diagram
Run: python generate_diagram.py
Requires: matplotlib
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(1, 1, figsize=(14, 20))
ax.set_xlim(0, 14)
ax.set_ylim(0, 20)
ax.axis('off')
fig.patch.set_facecolor('#F8FAFC')

# Color Palette
C_INPUT   = '#3B82F6'   # Blue   — Input layer
C_PROCESS = '#10B981'   # Green  — Query layer
C_SEARCH  = '#F59E0B'   # Amber  — Search layer
C_FILTER  = '#8B5CF6'   # Violet — Filter layer
C_RETRY   = '#EF4444'   # Red    — Retry node
C_OUTPUT  = '#F43F5E'   # Rose   — Output layer
C_DARK    = '#1E293B'
C_WHITE   = '#FFFFFF'


def draw_box(ax, x, y, w, h, color, label, sublabel=None, fontsize=11):
    box = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.12",
        facecolor=color, edgecolor='white',
        linewidth=2, zorder=3
    )
    ax.add_patch(box)
    ax.text(x, y + (0.18 if sublabel else 0), label,
            ha='center', va='center', fontsize=fontsize,
            fontweight='bold', color=C_WHITE, zorder=4)
    if sublabel:
        ax.text(x, y - 0.28, sublabel,
                ha='center', va='center', fontsize=8,
                color=C_WHITE, alpha=0.88, zorder=4)


def draw_diamond(ax, x, y, w, h, color, label, fontsize=9):
    diamond = plt.Polygon(
        [[x, y + h / 2], [x + w / 2, y], [x, y - h / 2], [x - w / 2, y]],
        facecolor=color, edgecolor='white', linewidth=2, zorder=3
    )
    ax.add_patch(diamond)
    ax.text(x, y, label, ha='center', va='center', fontsize=fontsize,
            fontweight='bold', color=C_WHITE, zorder=4, multialignment='center')


def arrow(ax, x1, y1, x2, y2, color=C_DARK, lw=2, dashed=False):
    ls = '--' if dashed else '-'
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color,
                                lw=lw, linestyle=ls), zorder=2)


def label_arrow(ax, x, y, text, color=C_DARK, fontsize=8):
    ax.text(x, y, text, ha='center', va='center', fontsize=fontsize,
            color=color, style='italic',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                      edgecolor='none', alpha=0.85))


# Layer background bands
layer_bands = [
    (18.55, 17.35, '#EFF6FF', 'INPUT LAYER'),
    (16.90, 15.85, '#ECFDF5', 'QUERY LAYER'),
    (15.45, 13.50, '#FFFBEB', 'SEARCH LAYER'),
    (13.10,  9.60, '#F5F3FF', 'FILTER LAYER'),
    ( 9.20,  7.25, '#FFF1F2', 'OUTPUT LAYER'),
]
for y_top, y_bot, color, label in layer_bands:
    rect = mpatches.FancyBboxPatch(
        (0.3, y_bot), 13.4, y_top - y_bot,
        boxstyle="round,pad=0.1",
        facecolor=color, edgecolor='#E2E8F0', linewidth=1, zorder=0
    )
    ax.add_patch(rect)
    ax.text(0.65, (y_top + y_bot) / 2, label,
            ha='left', va='center', fontsize=7, color='#94A3B8',
            fontweight='bold', rotation=90, zorder=1)

# Title
ax.text(7, 19.35, 'Article-Finding Web Search Agent',
        ha='center', va='center', fontsize=16, fontweight='bold', color=C_DARK)
ax.text(7, 18.90, 'LangGraph  ·  LangChain  ·  Tavily API  ·  Perplexity API',
        ha='center', va='center', fontsize=10, color='#64748B')

# Nodes
draw_box(ax, 7, 18.05, 5.8, 0.68, C_INPUT,   'User Input',
         'topic  +  selected sources  (substack, reddit, arxiv …)')
draw_box(ax, 7, 17.05, 5.8, 0.68, C_INPUT,   'input_parser',
         'validates sources  ·  initializes state')
draw_box(ax, 7, 16.20, 5.8, 0.68, C_PROCESS, 'query_builder',
         'builds  site:domain {topic}  ·  strategy shifts on retry')
draw_box(ax, 7, 14.90, 5.8, 0.68, C_SEARCH,  'search_executor',
         'dispatches queries to search APIs')

# Tavily + Perplexity side by side
draw_box(ax, 4.2, 13.85, 3.8, 0.62, C_SEARCH, 'Tavily API',
         'primary  ·  site: filter  ·  5 results/query', fontsize=9)
draw_box(ax, 9.8, 13.85, 3.8, 0.62, C_SEARCH, 'Perplexity API',
         'fallback  ·  topic enrichment  ·  free tier', fontsize=9)

draw_box(ax, 7, 12.65, 5.8, 0.68, C_FILTER,  'result_filter',
         'domain validation  ·  removes off-source URLs')
draw_diamond(ax, 7, 11.45, 4.2, 1.05, C_FILTER, 'Results ≥\nThreshold?', fontsize=9)
draw_box(ax, 11.2, 11.45, 3.2, 0.68, C_RETRY,  'increment_retry',
         'retry_count += 1  ·  max 2', fontsize=9)
draw_box(ax, 7, 10.25, 5.8, 0.68, C_FILTER,  'deduplicator',
         'URL normalization  ·  remove duplicates')
draw_box(ax, 7,  9.05, 5.8, 0.68, C_OUTPUT,  'output_formatter',
         'maps to ArticleResult  ·  sorts by score')
draw_box(ax, 7,  7.85, 5.8, 0.68, C_OUTPUT,  'Final Output',
         'title  ·  URL  ·  source  ·  snippet  ·  relevance score')

# Arrows — main flow
arrow(ax, 7, 17.71, 7, 17.39)           # user_input → input_parser
arrow(ax, 7, 16.71, 7, 16.54)           # input_parser → query_builder
arrow(ax, 7, 15.86, 7, 15.24)           # query_builder → search_executor

# search_executor → Tavily / Perplexity
arrow(ax, 5.70, 14.56, 4.80, 14.17)
arrow(ax, 8.30, 14.56, 8.70, 14.17)

# Tavily / Perplexity → result_filter
arrow(ax, 4.2, 13.54, 5.4, 12.99)
arrow(ax, 9.8, 13.54, 8.6, 12.99)

# result_filter → decision diamond
arrow(ax, 7, 12.31, 7, 11.975)

# Decision: Yes → deduplicator (straight down)
arrow(ax, 7, 10.925, 7, 10.59)
label_arrow(ax, 5.5, 10.75, 'Yes / enough results', color='#10B981')

# Decision: No → increment_retry (right)
arrow(ax, 9.1, 11.45, 9.6, 11.45)
label_arrow(ax, 9.3, 11.72, 'No / retry', color=C_RETRY)

# give_up label on same downward arrow
label_arrow(ax, 8.3, 10.75, 'or max retries hit', color='#8B5CF6', fontsize=7)

# Retry loop: increment_retry → query_builder (dashed curved)
ax.annotate('', xy=(8.85, 16.20), xytext=(11.2, 11.79),
            arrowprops=dict(
                arrowstyle='->', color=C_RETRY, lw=2,
                linestyle='--',
                connectionstyle='arc3,rad=-0.38'
            ), zorder=2)
label_arrow(ax, 11.55, 14.0, 'retry loop\n(new query\nstrategy)',
            color=C_RETRY, fontsize=7)

# Continue main flow
arrow(ax, 7, 9.91, 7, 9.39)             # deduplicator → output_formatter
arrow(ax, 7, 8.71, 7, 8.19)             # output_formatter → final_output

# Legend
legend_items = [
    (C_INPUT,   'Input Layer'),
    (C_PROCESS, 'Query Layer'),
    (C_SEARCH,  'Search Layer'),
    (C_FILTER,  'Filter Layer'),
    (C_RETRY,   'Retry Control'),
    (C_OUTPUT,  'Output Layer'),
]
lx, ly = 0.55, 6.9
ax.text(lx, ly + 0.45, 'Legend', fontsize=9, fontweight='bold', color=C_DARK)
for i, (color, lbl) in enumerate(legend_items):
    rect = FancyBboxPatch((lx, ly - i * 0.52 - 0.16), 0.5, 0.32,
                          boxstyle='round,pad=0.05',
                          facecolor=color, edgecolor='none', zorder=3)
    ax.add_patch(rect)
    ax.text(lx + 0.65, ly - i * 0.52, lbl,
            fontsize=8, va='center', color=C_DARK)

# Footer
ax.text(7, 0.35,
        'Free tier only: Tavily 1,000 searches/mo  ·  Perplexity fallback  ·  '
        'LangGraph orchestration  ·  LangChain tools',
        ha='center', va='center', fontsize=8, color='#94A3B8', style='italic')

plt.tight_layout(pad=0.4)
plt.savefig('architecture_claude.png', dpi=180, bbox_inches='tight',
            facecolor=fig.get_facecolor())
print("Saved: architecture_claude.png")
