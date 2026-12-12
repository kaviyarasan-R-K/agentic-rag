import operator
from typing import Annotated

from typing_extensions import TypedDict

from .spec import END, GraphSpec


class RagState(TypedDict, total=False):
    question: str
    principal: object
    history: list
    use_cache: bool
    k: int
    standalone: str
    queries: list
    hits: list
    loops: int
    answer_text: str
    refused: bool
    refusal_reason: str
    cached: str
    flags: dict
    completion: object
    verify: dict
    grade: str
    usage: dict
    citations: list
    events: Annotated[list, operator.add]
    timings: dict
    steps: int


def to_langgraph(spec: GraphSpec, state_schema=RagState):
    from langgraph.graph import END as LG_END
    from langgraph.graph import START, StateGraph

    spec.validate()
    builder = StateGraph(state_schema)
    for name, fn in spec.nodes.items():
        builder.add_node(name, fn)
    builder.add_edge(START, spec.entry)
    for a, b in spec.edges:
        builder.add_edge(a, LG_END if b == END else b)
    for a, (router, mapping) in spec.conditionals.items():
        builder.add_conditional_edges(a, router, {label: (LG_END if t == END else t) for label, t in mapping.items()})
    return builder.compile()


class LangGraphRunner:
    """Same `.run(state)` interface as SimpleGraph."""

    def __init__(self, spec: GraphSpec):
        self._graph = to_langgraph(spec)

    def run(self, state: dict, recursion_limit: int = 25) -> dict:
        return self._graph.invoke(state, {"recursion_limit": recursion_limit})
