def to_ragas_rows(rows: list[dict], items: list[dict], contexts_by_item: dict) -> list[dict]:
    """RAGAS single-turn samples: user_input, retrieved_contexts, response, and `reference` when the golden item has one."""
    by_id = {i["id"]: i for i in items}
    out = []
    for r in rows:
        if r.get("error") or not r["answer"]:
            continue
        item = by_id[r["item_key"]]
        sample = {"user_input": item["question"], "retrieved_contexts": list(contexts_by_item.get(r["item_key"], [])),
                  "response": r["answer"]}
        if item.get("reference"):
            sample["reference"] = item["reference"]
        out.append(sample)
    return out