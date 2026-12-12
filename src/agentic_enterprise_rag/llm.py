
import json
import re
import time
from dataclasses import dataclass, field

from .pricing import cost_usd
from .textutil import STOPWORDS, tokenize


class ProviderError(Exception):
    pass


@dataclass
class Prompt:
    system: str
    user: str
    task: str = "answer"                    # answer | rewrite | expand | plan | critique | judge
    payload: dict = field(default_factory=dict)


@dataclass
class Completion:
    text: str
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    provider: str = ""
    model: str = ""


def estimate_tokens(text: str) -> int:
    """About 1.3 tokens per word. Used for budgets when a provider does not report usage."""
    return max(1, int(len(text.split()) * 1.3))


_SENT = re.compile(r"(?<=[.!?])\s+|\n+")
_WORDS = re.compile(r"[A-Za-z0-9_]+")
_PRONOUN = {"it", "its", "that", "this", "they", "them", "those", "these", "there", "one", "ones", "he", "she"}
_WH = re.compile(r"^(how (do|can|should|would|to) (i|we|you)|what is|what are|what's|where is|where can i|can i|how)\s+", re.I)


def content_words(text: str) -> list[str]:
    return [w for w in _WORDS.findall(text) if w.lower() not in STOPWORDS]


def condense_heuristic(question: str, history: list) -> str:
    """Make a follow-up question stand alone ("and how long does it wait?" -> add what 'it' is about)."""
    prev = [text for role, text in history if role == "user"]
    if not prev:
        return question
    words = _WORDS.findall(question.lower())
    if len(words) <= 6 or any(w in _PRONOUN for w in words):
        topic = " ".join(content_words(prev[-1])[:6])
        if topic:
            return f"{question} (about: {topic})"
    return question


def expand_heuristic(question: str) -> list[str]:
    """Cheap multi-query: keyword-only form, and the question without its wh-phrase."""
    out = []
    kw = " ".join(content_words(question))
    if kw and kw.lower() != question.lower():
        out.append(kw)
    stripped = _WH.sub("", question).strip(" ?")
    if stripped and stripped.lower() != question.lower().strip(" ?"):
        out.append(stripped)
    return out[:2]


def _best_sentence(question_tokens: set, text: str):
    best, best_score = "", 0.0
    for sentence in _SENT.split(text):
        sentence = sentence.strip(" -*#>`")
        toks = tokenize(sentence)
        if len(toks) < 3:
            continue
        score = len(question_tokens & set(toks)) / (1.0 + 0.05 * len(toks))
        if score > best_score:
            best, best_score = sentence, score
    return best, best_score


class FakeLLM:
    """Extractive stand-in. fail_times / delay let tests simulate an unreliable model."""

    def __init__(self, name: str = "fake", model: str = "extractive-v1", fail_times: int = 0, delay: float = 0.0):
        self.name, self.model, self.fail_times, self.delay = name, model, fail_times, delay
        self.calls = 0
        self.last_prompt: Prompt | None = None

    def generate(self, prompt: Prompt) -> Completion:
        self.calls += 1
        self.last_prompt = prompt
        if self.delay:
            time.sleep(self.delay)
        if self.calls <= self.fail_times:
            raise ProviderError(f"{self.name} simulated failure #{self.calls}")
        if prompt.task == "rewrite":
            text = condense_heuristic(prompt.payload.get("question", ""), prompt.payload.get("history", []))
        elif prompt.task == "expand":
            text = json.dumps(expand_heuristic(prompt.payload.get("question", "")))
        else:
            text = self._answer(prompt)
        return Completion(text, estimate_tokens(prompt.system + prompt.user), estimate_tokens(text),
                          cost_usd(self.model, 1, 1) or 0.0, self.name, self.model)

    @staticmethod
    def _answer(prompt: Prompt) -> str:
        q = set(tokenize(prompt.payload.get("question", prompt.user)))
        picks = []
        for n, _label, text in prompt.payload.get("contexts", [])[:3]:
            sentence, score = _best_sentence(q, text)
            if sentence:
                picks.append((score, n, sentence))
        if not picks:
            return "I could not find this in the documentation."
        picks.sort(key=lambda p: -p[0])
        top = picks[0][0]
        return " ".join(f"{s} [{n}]" for score, n, s in picks if score >= 0.8 * top)


class LocalLLM:
    """OpenAI-compatible /chat/completions (Ollama, vLLM, llama.cpp). UNVERIFIED against a live server."""

    def __init__(self, base_url: str, model: str, name: str = "local", api_key: str = "", timeout: float = 30.0):
        self.base_url, self.model, self.name, self.api_key, self.timeout = base_url.rstrip("/"), model, name, api_key, timeout

    def generate(self, prompt: Prompt) -> Completion:
        import requests

        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        body = {"model": self.model, "temperature": 0.1, "max_tokens": 500,
                "messages": [{"role": "system", "content": prompt.system}, {"role": "user", "content": prompt.user}]}
        try:
            resp = requests.post(f"{self.base_url}/chat/completions", json=body, headers=headers, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
            text = data["choices"][0]["message"]["content"]
        except Exception as exc:
            raise ProviderError(f"local model call failed: {exc}") from exc
        usage = data.get("usage") or {}
        return Completion(text.strip(), usage.get("prompt_tokens") or estimate_tokens(prompt.user),
                          usage.get("completion_tokens") or estimate_tokens(text), 0.0, self.name, self.model)


class GeminiLLM:
    """UNVERIFIED API: written from the google-genai docs; not run by the author. Reads GEMINI_API_KEY."""

    def __init__(self, model: str = "gemini-3.8-flash", name: str = "gemini", json_mode: bool = False):
        from google import genai  # lazy import
        from google.genai import types

        self._client, self._types = genai.Client(), types
        self.model, self.name, self.json_mode = model, name, json_mode

    def generate(self, prompt: Prompt) -> Completion:
        cfg = {"system_instruction": prompt.system, "temperature": 0.1}
        if prompt.task in ("expand", "plan", "judge"):
            cfg["response_mime_type"] = "application/json"
        try:
            response = self._client.models.generate_content(
                model=self.model, contents=prompt.user, config=self._types.GenerateContentConfig(**cfg))
            text = response.text or ""
        except Exception as exc:                                  # noqa: BLE001
            raise ProviderError(f"gemini call failed: {exc}") from exc
        usage = getattr(response, "usage_metadata", None)
        tin = getattr(usage, "prompt_token_count", None) or estimate_tokens(prompt.user)
        tout = getattr(usage, "candidates_token_count", None) or estimate_tokens(text)
        return Completion(text.strip(), tin, tout, cost_usd(self.model, tin, tout) or 0.0, self.name, self.model)
