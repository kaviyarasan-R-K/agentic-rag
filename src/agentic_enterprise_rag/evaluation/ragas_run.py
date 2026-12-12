import argparse


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", default="sample/golden.json")
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--model", default="gemini-3.5-flash-lite")
    a = ap.parse_args(argv)

    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, LLMContextRecall, ResponseRelevancy

    from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

    from ..config import Settings
    from ..service import RagApp
    from .offline import evaluate as run_pipeline
    from .offline import load_golden
    from .ragas_export import to_ragas_rows

    app = RagApp(Settings.from_env())
    admin = app.admin_principal()
    items = [i for i in load_golden(a.golden) if i.get("answerable", True)][: a.limit]
    rows = run_pipeline(app, admin, items)
    contexts = {}
    for item in items:
        contexts[item["id"]] = [h.text for h in app.search(admin, item["question"], k=app.settings.top_k)]
    samples = to_ragas_rows(rows, items, contexts)
    metrics = [Faithfulness(), ResponseRelevancy()]
    if all("reference" in s for s in samples):
        metrics.append(LLMContextRecall())            # needs a reference answer per question
    llm = LangchainLLMWrapper(ChatGoogleGenerativeAI(model=a.model))
    emb = LangchainEmbeddingsWrapper(GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001"))
    result = evaluate(dataset=EvaluationDataset.from_list(samples), metrics=metrics, llm=llm, embeddings=emb)
    print(result)


if __name__ == "__main__":
    main()
