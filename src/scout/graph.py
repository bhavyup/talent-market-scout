"""Graph wiring: nodes, the two conditional edges, checkpointer.

    intake -> assess_clarity --clarify-or-skip--> clarify -> assess_clarity
                            \\-> plan_search -> fetch_postings
    fetch_postings --enough-postings-or-broaden--> analyse_batches
                                                 \\-> broaden -> fetch_postings
    analyse_batches -> write_brief -> END

Exactly two conditional edges, the two the brief asks for. The
MemorySaver checkpointer is what makes the clarify pause resumable:
state is saved under the run's thread id at interrupt() and restored
when Command(resume=answers) arrives on the same thread.
"""

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from . import nodes
from .state import ScoutState

# Smallest sample where a median and skill shares stop swinging wildly
# with each new posting. Below this, broadening is worth two retries.
ENOUGH_POSTINGS = 30
MAX_BROADEN_RETRIES = 2


def clarify_or_skip(state: ScoutState) -> str:
    """Conditional edge 1: pause for a human, or go straight to search."""
    clarity = state.get("clarity", {})
    if clarity.get("verdict") == "needs_clarification" and clarity.get("rounds", 0) < 1:
        return "clarify"
    return "plan_search"


def enough_postings_or_broaden(state: ScoutState) -> str:
    """Conditional edge 2: analyse what we have, or widen and retry."""
    if len(state.get("postings", [])) >= ENOUGH_POSTINGS:
        return "analyse_batches"
    if state.get("broaden_count", 0) < MAX_BROADEN_RETRIES:
        return "broaden"
    # Retries exhausted. Continue with what exists and say so in the
    # brief, rather than failing the run.
    return "analyse_batches"


def build_graph(checkpointer=None):
    """Compile the scout graph. One thread id per run at invoke time."""
    builder = StateGraph(ScoutState)
    builder.add_node("intake", nodes.intake)
    builder.add_node("assess_clarity", nodes.assess_clarity)
    builder.add_node("clarify", nodes.clarify)
    builder.add_node("plan_search", nodes.plan_search)
    builder.add_node("fetch_postings", nodes.fetch_postings)
    builder.add_node("broaden", nodes.broaden)
    builder.add_node("analyse_batches", nodes.analyse_batches)
    builder.add_node("write_brief", nodes.write_brief)

    builder.add_edge(START, "intake")
    builder.add_edge("intake", "assess_clarity")
    builder.add_conditional_edges(
        "assess_clarity",
        clarify_or_skip,
        {"clarify": "clarify", "plan_search": "plan_search"},
    )
    # After the pause, clarity is assessed once more. The rounds cap in
    # assess_clarity guarantees this loop runs at most once.
    builder.add_edge("clarify", "assess_clarity")
    builder.add_edge("plan_search", "fetch_postings")
    builder.add_conditional_edges(
        "fetch_postings",
        enough_postings_or_broaden,
        {"analyse_batches": "analyse_batches", "broaden": "broaden"},
    )
    builder.add_edge("broaden", "fetch_postings")
    builder.add_edge("analyse_batches", "write_brief")
    builder.add_edge("write_brief", END)

    return builder.compile(checkpointer=checkpointer or MemorySaver())
