"""
Few-shot example retrieval for SQL synthesis.

Keeps a library of solved (question, SQL) pairs and, for a new question, returns the most
similar ones so they can be shown to the model as worked patterns. Similarity is TF-IDF
cosine over the question with literal values masked (numbers and quoted strings become
placeholders), the approach used by DAIL-SQL: it matches on the shape of the question
("how many ... for each ...", "... more than N ...") rather than on its database.

The library is a JSONL file of {"q", "sql", "prev_q", "prev_sql"} records; examples with a
previous question are multi-turn follow-ups and are preferred when the current question is
itself a follow-up.
Zero emojis used in this file.
"""

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional

DEFAULT_LIBRARY = Path(__file__).resolve().parent / "examples" / "text2sql_examples.jsonl"

_STOP = {"the", "a", "an", "of", "in", "on", "for", "to", "and", "is", "are", "was", "were", "be", "with",
         "by", "at", "as", "that", "this", "it", "its", "or", "from", "do", "does", "did", "please", "me",
         "show", "list", "give", "tell", "find", "return", "can", "you", "i", "what", "which", "who"}


def _mask(text: str) -> str:
    text = text.lower()
    text = re.sub(r"'[^']*'|\"[^\"]*\"", " _str_ ", text)
    text = re.sub(r"\b\d+(\.\d+)?\b", " _num_ ", text)
    return text


def _tokens(text: str) -> List[str]:
    words = [w for w in re.findall(r"[a-z_]+", _mask(text)) if w not in _STOP]
    return words + [f"{a} {b}" for a, b in zip(words, words[1:])]


class ExampleRetriever:
    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path else DEFAULT_LIBRARY
        self.examples: List[Dict[str, str]] = []
        self.vectors: List[Dict[str, float]] = []
        self.index: Dict[str, List[int]] = defaultdict(list)
        self.idf: Dict[str, float] = {}
        if self.path.exists():
            self._load()

    def _load(self) -> None:
        with open(self.path) as f:
            for line in f:
                try:
                    self.examples.append(json.loads(line))
                except Exception:
                    continue
        docs = [Counter(_tokens(e["q"])) for e in self.examples]
        df = Counter(t for d in docs for t in d)
        n = len(docs)
        self.idf = {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}
        for i, d in enumerate(docs):
            vec = {t: (1 + math.log(c)) * self.idf[t] for t, c in d.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            vec = {t: v / norm for t, v in vec.items()}
            self.vectors.append(vec)
            for t in vec:
                self.index[t].append(i)

    def __len__(self) -> int:
        return len(self.examples)

    def retrieve(self, question: str, k: int = 4, follow_up: bool = False) -> List[Dict[str, str]]:
        if not self.examples or k <= 0:
            return []
        q = Counter(_tokens(question))
        qv = {t: (1 + math.log(c)) * self.idf[t] for t, c in q.items() if t in self.idf}
        norm = math.sqrt(sum(v * v for v in qv.values())) or 1.0
        scores: Dict[int, float] = defaultdict(float)
        for t, w in qv.items():
            for i in self.index[t]:
                scores[i] += (w / norm) * self.vectors[i][t]
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        picked, seen_sql = [], set()
        # Follow-up questions get mostly follow-up examples (they show how a turn builds on the
        # previous one); a fresh question gets single-question examples
        want_follow = follow_up
        for i, _ in ranked:
            e = self.examples[i]
            if bool(e.get("prev_q")) != want_follow:
                continue
            sig = re.sub(r"\s+", " ", e["sql"].lower())
            if sig in seen_sql:
                continue
            seen_sql.add(sig)
            picked.append(e)
            if len(picked) >= k:
                break
        return picked

    @staticmethod
    def format_for_prompt(examples: List[Dict[str, str]]) -> str:
        blocks = []
        for i, e in enumerate(examples, 1):
            if e.get("prev_q"):
                blocks.append(f"Example {i}\nPrevious question: {e['prev_q']}\nPrevious SQL: {e['prev_sql']}\n"
                              f"Follow-up question: {e['q']}\nSQL: {e['sql']}")
            else:
                blocks.append(f"Example {i}\nQuestion: {e['q']}\nSQL: {e['sql']}")
        return "\n\n".join(blocks)
