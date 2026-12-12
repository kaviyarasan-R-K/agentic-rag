import re

STOPWORDS = frozenset(
    "a an the and or of to in on for with by is are was were be been it its this that these those "
    "do does did how what which who when where why can could should would i my me we you your our "
    "from at as if then than so into about there their they them".split()
)
_WORD = re.compile(r"[a-z0-9]+")


def stem(token: str) -> str:
    """A deliberately tiny stemmer: good enough to match 'retries'/'retry' and 'batches'/'batch'."""
    n = len(token)
    if n > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if n > 4 and token.endswith("ied"):
        return token[:-3] + "y"
    if n > 5 and token.endswith("ing"):
        base = token[:-3]
        return base[:-1] if len(base) > 2 and base[-1] == base[-2] and base[-1] not in "ls" else base
    if n > 4 and token.endswith("ed"):
        return token[:-2]
    if n > 4 and token.endswith(("sses", "ches", "shes", "xes", "zes")):
        return token[:-2]
    if n > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str, drop_stop: bool = True) -> list[str]:
    words = _WORD.findall(text.lower())
    if drop_stop:
        words = [w for w in words if w not in STOPWORDS]
    return [stem(w) for w in words]
