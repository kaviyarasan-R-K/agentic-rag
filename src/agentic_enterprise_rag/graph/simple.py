import time

from .spec import APPEND_KEYS, END, GraphSpec


class GraphRecursionError(Exception):
    pass


class NodeError(Exception):
    def __init__(self, node: str, original: Exception):
        super().__init__(f"node '{node}' failed: {type(original).__name__}: {original}")
        self.node, self.original = node, original


def merge(state: dict, update: dict) -> None:
    for key, value in (update or {}).items():
        if key in APPEND_KEYS:
            state[key] = list(state.get(key, [])) + list(value)
        else:
            state[key] = value


class SimpleGraph:
    def __init__(self, spec: GraphSpec):
        spec.validate()
        self.spec = spec
        self._next = dict(spec.edges)

    def run(self, state: dict, recursion_limit: int = 25) -> dict:
        state = dict(state)
        current, steps = self.spec.entry, 0
        while current != END:
            steps += 1
            if steps > recursion_limit:
                raise GraphRecursionError(f"stopped after {recursion_limit} steps (a loop that never ends?)")
            started = time.perf_counter()
            try:
                update = self.spec.nodes[current](state)
            except Exception as exc:                       # noqa: BLE001  tell the caller WHICH node broke
                raise NodeError(current, exc) from exc
            merge(state, update)
            state["steps"] = steps
            state.setdefault("timings", {})[current] = state.get("timings", {}).get(current, 0.0) + (time.perf_counter() - started) * 1000
            if current in self.spec.conditionals:
                router, mapping = self.spec.conditionals[current]
                label = router(state)
                if label not in mapping:
                    raise ValueError(f"router after '{current}' returned unknown label '{label}'")
                current = mapping[label]
            else:
                current = self._next[current]
        return state
