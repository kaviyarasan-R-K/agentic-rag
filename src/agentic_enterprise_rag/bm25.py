"""BM25 keyword ranking, written from scratch (no libraries) so you can read every line.

score(query, doc) = sum over query words t of  idf(t) * tf*(k1+1) / (tf + k1*(1 - b + b*len(doc)/avg_len))
"""
import math
from collections import Counter


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n = len(docs)
        self.lengths = [len(d) for d in docs]
        self.avg_len = (sum(self.lengths) / self.n) if self.n else 0.0
        self.postings: dict[str, list[tuple[int, int]]] = {}   # word -> [(doc index, count)]
        for i, doc in enumerate(docs):
            for word, count in Counter(doc).items():
                self.postings.setdefault(word, []).append((i, count))
        self.idf = {
            w: math.log(1 + (self.n - len(p) + 0.5) / (len(p) + 0.5)) for w, p in self.postings.items()
        }
        # a word the corpus has never seen is as rare as a word can be
        self.unseen_idf = math.log(1 + (self.n + 0.5) / 0.5) if self.n else 0.0

    def idf_of(self, word: str) -> float:
        return self.idf.get(word, self.unseen_idf)

    def scores(self, query_tokens: list[str]) -> list[float]:
        out = [0.0] * self.n
        for word in set(query_tokens):
            for i, tf in self.postings.get(word, ()):
                norm = tf + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_len)
                out[i] += self.idf[word] * tf * (self.k1 + 1) / norm
        return out
