"""A graph described as DATA: nodes (plain functions state -> partial state), edges, and conditional edges.

Because the description is plain data, ONE definition can be run by our own small runner (tested here, no dependencies)
or compiled into a LangGraph StateGraph (graph/lg.py). Nodes never import either library.
"""
from dataclasses import dataclass, field
from typing import Callable

END = "__end__"
APPEND_KEYS = frozenset({"events"})      # state keys whose updates are APPENDED instead of replaced (a 'reducer')


@dataclass
class GraphSpec:
    entry: str
    nodes: dict = field(default_factory=dict)          # name -> fn(state) -> dict
    edges: list = field(default_factory=list)          # (from, to)
    conditionals: dict = field(default_factory=dict)   # from -> (router_fn(state) -> label, {label: node or END})

    def node(self, name: str, fn: Callable) -> "GraphSpec":
        self.nodes[name] = fn
        return self

    def edge(self, a: str, b: str) -> "GraphSpec":
        self.edges.append((a, b))
        return self

    def branch(self, a: str, router: Callable, mapping: dict) -> "GraphSpec":
        self.conditionals[a] = (router, mapping)
        return self

    def validate(self) -> None:
        names = set(self.nodes)
        if self.entry not in names:
            raise ValueError(f"entry node '{self.entry}' is not defined")
        targets = [b for _, b in self.edges] + [t for _, m in self.conditionals.values() for t in m.values()]
        for t in targets:
            if t != END and t not in names:
                raise ValueError(f"edge points at unknown node '{t}'")
        for name in names:
            outgoing = [a for a, _ in self.edges if a == name] + ([name] if name in self.conditionals else [])
            if len(outgoing) != 1:
                raise ValueError(f"node '{name}' must have exactly one outgoing edge or branch (has {len(outgoing)})")
