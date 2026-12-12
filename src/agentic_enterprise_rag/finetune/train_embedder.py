import argparse

from .pairs import read_jsonl


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="sentence-transformers/all-MiniLM-L6-v2")      # 384 dimensions, small, CPU friendly
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    a = ap.parse_args(argv)

    from datasets import Dataset
    from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                       SentenceTransformerTrainingArguments)
    from sentence_transformers.evaluation import InformationRetrievalEvaluator
    from sentence_transformers.losses import MultipleNegativesRankingLoss
    from sentence_transformers.training_args import BatchSamplers

    train, val = read_jsonl(a.train), read_jsonl(a.val)
    model = SentenceTransformer(a.base)
    columns = {"anchor": [p["query"] for p in train], "positive": [p["positive"] for p in train]}
    if all(p.get("negative") for p in train):
        columns["negative"] = [p["negative"] for p in train]
    dataset = Dataset.from_dict(columns)

    corpus = {p["chunk_id"]: p["positive"] for p in train + val}
    queries = {f"v{i}": p["query"] for i, p in enumerate(val)}
    relevant = {f"v{i}": {p["chunk_id"]} for i, p in enumerate(val)}
    evaluator = InformationRetrievalEvaluator(queries, corpus, relevant, name="kb-val")

    args = SentenceTransformerTrainingArguments(
        output_dir=a.out, num_train_epochs=a.epochs, per_device_train_batch_size=a.batch, learning_rate=a.lr,
        warmup_ratio=0.1, batch_sampler=BatchSamplers.NO_DUPLICATES,      # a duplicate passage in a batch would be a FALSE negative
        eval_strategy="epoch", save_strategy="no", logging_steps=10, seed=7)
    trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=dataset,
                                         loss=MultipleNegativesRankingLoss(model), evaluator=evaluator)
    trainer.train()
    model.save_pretrained(a.out)
    print(f"saved to {a.out}; embedding dimension = {model.get_sentence_embedding_dimension()}")


if __name__ == "__main__":
    main()
