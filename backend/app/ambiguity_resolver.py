"""
Ambiguity resolution for natural-language questions.

Runs after schema linking and before SQL generation. It finds wording that a model can easily
get wrong and turns it into explicit interpretation notes for the prompt, plus plain-English
assumptions that are shown to the user next to the answer:

1. Value typos and aliases: "Enginering" -> 'Engineering', "Bangalore" -> 'Bengaluru'
   (fuzzy match against the real values of categorical columns).
2. Synonyms: "pay" -> salary, "boss" -> manager, "headcount" -> COUNT of employees,
   "ongoing" -> status 'Active'.
3. Column-owner ambiguity: "salary" exists in employees and managers and the question names
   neither; the main table is used (or both, for "people" / "everyone"), and the user is told.
4. Vague quantities: "high earners", "big projects", "recent joiners", "small departments"
   get a stated, reproducible default (above / below the average, most recent year...).
Zero emojis used in this file.
"""

import re
from typing import Any, Dict, List, Optional, Tuple

from rapidfuzz import fuzz

_STOP = {"the", "a", "an", "of", "in", "on", "for", "to", "and", "is", "are", "was", "were", "be", "with", "by",
         "at", "as", "that", "this", "it", "its", "or", "from", "do", "does", "did", "show", "list", "give", "what",
         "which", "who", "whom", "how", "many", "much", "all", "each", "every", "per", "me", "their", "them", "those",
         "these", "there", "have", "has", "had", "than", "more", "less", "most", "least", "top", "name", "names"}

# concept -> (column name stems it maps to, words users use for it)
COLUMN_SYNONYMS = {
    "salary": (("salar", "pay", "wage", "income", "compensation", "ctc"),
               ("pay", "paid", "wage", "wages", "earn", "earns", "earning", "earnings", "income", "compensation",
                "ctc", "package", "makes", "raise", "hike", "increment", "bonus", "appraisal")),
    "budget": (("budget", "cost", "spend", "amount"), ("spend", "spending", "cost", "costs", "funding", "allocation", "allocated")),
    "joining": (("joining", "join", "hire", "hired", "start"), ("join", "joined", "joiners", "joining", "hired", "hire",
                                                                 "hires", "started", "start", "tenure")),
    "designation": (("designation", "role", "title", "position", "job"), ("role", "title", "position", "job", "post")),
    "location": (("location", "city", "office"), ("city", "office", "based", "located", "location", "where")),
}

ENTITY_SYNONYMS = {
    "employee": ("employee", "employees", "staff", "worker", "workers", "personnel", "people", "person", "team member",
                 "team members", "colleague", "colleagues", "engineer", "engineers"),
    "manager": ("manager", "managers", "boss", "bosses", "head", "heads", "lead", "leads", "supervisor", "supervisors"),
    "department": ("department", "departments", "dept", "depts", "team", "teams", "division", "divisions", "unit", "units"),
    "project": ("project", "projects", "initiative", "initiatives"),
}

VALUE_SYNONYMS = {
    "active": ("ongoing", "running", "in progress", "live", "current", "open"),
    "completed": ("finished", "done", "closed", "delivered", "complete"),
    "pending": ("upcoming", "not started", "planned", "on hold", "waiting"),
}

PLACE_ALIASES = [("bangalore", "bengaluru"), ("bombay", "mumbai"), ("madras", "chennai"), ("calcutta", "kolkata"),
                 ("gurgaon", "gurugram"), ("poona", "pune"), ("mysore", "mysuru")]

COMBINE_WORDS = re.compile(r"\b(people|anyone|everyone|everybody|all staff including|including managers|whole company|in total across)\b")

VAGUE_RULES = [
    (re.compile(r"\b(high|top|big|well)[ -]?(earners?|paid|salaried)\b|\bhighly paid\b|\brich\b"),
     "salary", "above", "earning more than the average {col} of {table}"),
    (re.compile(r"\b(low|poorly|badly|under)[ -]?(earners?|paid)\b|\bunderpaid\b"),
     "salary", "below", "earning less than the average {col} of {table}"),
    (re.compile(r"\b(big|large|major|expensive|costly|high[- ]budget)\s+projects?\b"),
     "budget", "above", "with {col} above the average {col} of {table}"),
    (re.compile(r"\b(small|cheap|minor|low[- ]budget)\s+projects?\b"),
     "budget", "below", "with {col} below the average {col} of {table}"),
]
RECENT_RE = re.compile(r"\b(recent|newest|latest|new)\s+(joiners?|hires?|employees?|staff|recruits?)\b|\b(joined|hired) recently\b")
OLDEST_RE = re.compile(r"\b(oldest|earliest|longest[- ]serving|most senior)\s+(joiners?|hires?|employees?|staff)\b")
SMALL_GROUP_RE = re.compile(r"\b(small|smallest|tiny)\s+(departments?|teams?|divisions?)\b|\b(departments?|teams?|divisions?)\s+(that are |which are |are |is )?(small|tiny)\b")
LARGE_GROUP_RE = re.compile(r"\b(big|large|largest|biggest)\s+(departments?|teams?|divisions?)\b|\b(departments?|teams?|divisions?)\s+(that are |which are |are |is )?(big|large)\b")


# Endings that turn one real word into another ("engineer" -> "engineering"); a gram that differs
# from a value only by one of these is a different word form, not a misspelling
_SUFFIXES = {"s", "es", "ed", "er", "ers", "ing", "ings", "ment", "ments", "ion", "ions", "al", "ly", "ity"}


def _words(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())


class AmbiguityResolver:
    def __init__(self, entity_base=None):
        self.entity_base = entity_base or (lambda t: t.lower().rstrip("s"))

    def analyse(self, question: str, tables: List[str], table_meta: Dict[str, Dict[str, Any]],
                possible_values: Dict[str, Dict[str, List[Any]]]) -> Dict[str, List[str]]:
        q = question.lower()
        words = _words(question)
        notes: List[str] = []
        assumptions: List[str] = []
        tables = [t for t in tables if t in table_meta]

        self._value_notes(q, words, tables, possible_values, notes, assumptions)
        self._column_typo_notes(words, tables, table_meta, notes, assumptions)
        self._synonym_notes(q, words, tables, table_meta, possible_values, notes, assumptions)
        self._vague_notes(q, tables, table_meta, notes, assumptions)
        return {"notes": list(dict.fromkeys(notes)), "assumptions": list(dict.fromkeys(assumptions))}

    # ------------------------------------------------------------------ 1. values

    def _value_notes(self, q, words, tables, possible_values, notes, assumptions):
        ngrams = []
        for n in (3, 2, 1):
            for i in range(len(words) - n + 1):
                gram = " ".join(words[i:i + n])
                if n == 1 and (gram in _STOP or len(gram) < 4 or gram.isdigit()):
                    continue
                ngrams.append(gram)
        for t in tables:
            for col, vals in (possible_values.get(t) or {}).items():
                texts = [v for v in vals if isinstance(v, str) and 2 < len(v) <= 40]
                if not texts or len(texts) > 60:
                    continue
                lower_vals = {v.lower(): v for v in texts}
                for alias_a, alias_b in PLACE_ALIASES:
                    for said, real in ((alias_a, alias_b), (alias_b, alias_a)):
                        if re.search(rf"\b{said}\b", q) and real in lower_vals and said not in lower_vals:
                            v = lower_vals[real]
                            notes.append(f'"{said.title()}" is another name for the value \'{v}\' in {t}.{col}; filter on \'{v}\'.')
                            assumptions.append(f'Read "{said.title()}" as "{v}".')
                for gram in ngrams:
                    if gram in lower_vals or any(re.search(rf"\b{re.escape(gram)}\b", lv) for lv in lower_vals):
                        continue
                    best, score = None, 0.0
                    for lv, v in lower_vals.items():
                        s = fuzz.ratio(gram, lv)
                        if s > score:
                            best, score = v, s
                    # A shorter or longer form of the same word ("engineer" vs "Engineering") is a
                    # different word, not a misspelling
                    word_form = False
                    if best:
                        longer, shorter = (best.lower(), gram) if len(best) >= len(gram) else (gram, best.lower())
                        word_form = longer.startswith(shorter) and longer[len(shorter):] in _SUFFIXES
                    if best and score >= 84 and abs(len(gram) - len(best)) <= 3 and not word_form:
                        if re.search(rf"\b{re.escape(best.lower())}\b", q):
                            continue
                        notes.append(f'"{gram}" in the question is a misspelling of the value \'{best}\' in {t}.{col}; '
                                     f"filter on '{best}'.")
                        assumptions.append(f'Read "{gram}" as "{best}".')

    def _column_typo_notes(self, words, tables, table_meta, notes, assumptions):
        columns = {}
        for t in tables:
            for c in table_meta[t].get("columns", []):
                for part in [c.lower()] + c.lower().split("_"):
                    if len(part) >= 4 and (t, c) not in columns.get(part, []):
                        columns.setdefault(part, []).append((t, c))
        vocab = set(columns)
        for w in words:
            if len(w) < 4 or w in _STOP or w in vocab or w.rstrip("s") in vocab or w + "s" in vocab:
                continue
            best, score = None, 0.0
            for part in vocab:
                sc = fuzz.ratio(w, part)
                if sc > score:
                    best, score = part, sc
            if best and score >= 85 and abs(len(w) - len(best)) <= 2:
                owners = columns[best]
                cols = " / ".join(f"{t}.{c}" for t, c in owners)
                notes.append(f'"{w}" in the question is a misspelling of the column {cols}.')
                assumptions.append(f'Read "{w}" as "{best}".')

    # ------------------------------------------------------------------ 2. synonyms and column owners

    def _columns_for(self, concept, tables, table_meta):
        stems = COLUMN_SYNONYMS[concept][0]
        hits = []
        for t in tables:
            for c in table_meta[t].get("columns", []):
                cl = c.lower()
                if any(s in cl for s in stems) and not cl.endswith("_id"):
                    hits.append((t, c))
                    break
        return hits

    def _mentions_entity(self, q, table):
        base = self.entity_base(table)
        names = {base, base + "s"}
        for key, syns in ENTITY_SYNONYMS.items():
            if key in base:
                names.update(syns)
        return any(re.search(rf"\b{re.escape(n)}\b", q) for n in names)

    def _synonym_notes(self, q, words, tables, table_meta, possible_values, notes, assumptions):
        for concept, (_, user_words) in COLUMN_SYNONYMS.items():
            said = next((w for w in user_words if re.search(rf"\b{re.escape(w)}\b", q)), None)
            stems = COLUMN_SYNONYMS[concept][0]
            direct = any(re.search(rf"\b{re.escape(st)}", q) for st in stems[:1])
            if not said and not direct:
                continue
            owners = self._columns_for(concept, tables, table_meta)
            if not owners:
                continue
            combine = bool(COMBINE_WORDS.search(q))
            named = [(t, c) for t, c in owners if self._mentions_entity(q, t)]
            relevant = owners if (combine or len(named) != 1) else named
            if said and not direct and not any(re.search(rf"\b{re.escape(c.lower())}\b", q) for _, c in owners):
                cols = " / ".join(f"{t}.{c}" for t, c in relevant)
                notes.append(f'"{said}" refers to the column {cols}.')
            if len(owners) > 1:
                if len(named) == 1 and not combine:
                    continue
                if combine or len(named) > 1:
                    cols = " and ".join(f"{t}.{c}" for t, c in owners)
                    notes.append(f"Both {cols} hold {concept} values and the question covers everyone, so combine "
                                 f"the rows of both tables (UNION ALL) before filtering or aggregating.")
                    assumptions.append(f"{concept.title()} includes every table that has it ({', '.join(t for t, _ in owners)}).")
                else:
                    main = max(owners, key=lambda tc: table_meta[tc[0]].get("row_count", 0))
                    others = ", ".join(t for t, _ in owners if t != main[0])
                    notes.append(f'"{concept}" exists in several tables ({", ".join(t for t, _ in owners)}) and the '
                                 f"question does not say which; use {main[0]}.{main[1]} only.")
                    assumptions.append(f"Used {main[0]}.{main[1]} ({others} also has a {concept} column; "
                                       f"name it in the question to use that instead).")

        # Entity synonyms ("boss" -> manager table) and status-value synonyms ("ongoing" -> 'Active')
        for key, syns in ENTITY_SYNONYMS.items():
            said = next((s for s in syns if s not in (key, key + "s") and re.search(rf"\b{re.escape(s)}\b", q)), None)
            if not said or said in ("people", "person", "engineer", "engineers"):
                continue
            target = [t for t in tables if key in self.entity_base(t)]
            if target:
                notes.append(f'"{said}" means a {key} (table {target[0]}).')
        for t in tables:
            for col, vals in (possible_values.get(t) or {}).items():
                lower_vals = {str(v).lower(): v for v in vals if isinstance(v, str)}
                for value, syns in VALUE_SYNONYMS.items():
                    said = next((s for s in syns if re.search(rf"\b{re.escape(s)}\b", q)), None)
                    if said and value in lower_vals and value not in q:
                        notes.append(f'"{said}" means {t}.{col} = \'{lower_vals[value]}\'.')
                        assumptions.append(f'Read "{said}" as {col} = "{lower_vals[value]}".')
        if re.search(r"\bhead ?count\b", q):
            notes.append('"headcount" means the number of employees (COUNT of employee rows).')

    # ------------------------------------------------------------------ 3. vague quantities

    def _vague_notes(self, q, tables, table_meta, notes, assumptions):
        for pattern, concept, direction, phrase in VAGUE_RULES:
            if not pattern.search(q):
                continue
            owners = self._columns_for(concept, tables, table_meta)
            if not owners:
                continue
            named = [(t, c) for t, c in owners if self._mentions_entity(q, t)]
            t, c = named[0] if named else max(owners, key=lambda tc: table_meta[tc[0]].get("row_count", 0))
            text = phrase.format(col=c, table=t)
            notes.append(f'No threshold was given, so "{pattern.search(q).group(0)}" means rows {text} '
                         f"(compare with a subquery: {c} {'>' if direction == 'above' else '<'} (SELECT AVG({c}) FROM {t})).")
            assumptions.append(f'"{pattern.search(q).group(0)}" was taken to mean {text}.')
        for regex, func, word in ((RECENT_RE, "MAX", "most recent"), (OLDEST_RE, "MIN", "earliest")):
            m = regex.search(q)
            if m:
                owners = self._columns_for("joining", tables, table_meta)
                if owners:
                    t, c = owners[0]
                    notes.append(f'"{m.group(0)}" means the rows whose {c} equals the {word} value in the data '
                                 f"({c} = (SELECT {func}({c}) FROM {t})).")
                    assumptions.append(f'"{m.group(0)}" was taken to mean {c} = the {word} {c} in the data.')
        for regex, op in ((SMALL_GROUP_RE, "below"), (LARGE_GROUP_RE, "above")):
            m = regex.search(q)
            if m and "budget" not in q:
                notes.append(f'"{m.group(0)}" means departments whose number of employees is {op} the average '
                             f"number of employees per department.")
                assumptions.append(f'"{m.group(0)}" was measured by number of employees ({op} average).')

    def locked_column_needed(self, question: str, tables: List[str], table_meta: Dict[str, Dict[str, Any]],
                             locks) -> Optional[Tuple[str, str]]:
        """
        Returns the (table, column) of a locked column that the question asks about, by name,
        synonym or misspelling ("salary", "pay", "earns", "salry"), or None. A question that
        clearly names another table holding an unlocked column of the same kind is allowed
        (employees.salary locked, "What do managers earn?" is fine).
        """
        if locks is None or not locks.has_locks():
            return None
        q = question.lower()
        words = _words(question)
        for t in list(table_meta):
            for c in locks.locked_columns(t):
                if t not in table_meta:
                    continue
                terms = {c.lower(), c.lower().replace("_", " ")} | {p for p in c.lower().split("_") if len(p) >= 4}
                for concept, (stems, user_words) in COLUMN_SYNONYMS.items():
                    if any(st in c.lower() for st in stems):
                        terms |= set(user_words) | {s for s in stems if len(s) >= 4}
                hit = any(re.search(rf"\b{re.escape(term)}", q) for term in terms) or any(
                    fuzz.ratio(w, term) >= 85 for w in words if len(w) >= 4 for term in terms if len(term) >= 4)
                if not hit:
                    continue
                # Another table with an unlocked column of the same kind, named in the question?
                same_kind = []
                for t2 in table_meta:
                    if t2 == t:
                        continue
                    for c2 in table_meta[t2].get("columns", []):
                        if not locks.is_locked(t2, c2) and (c2.lower() == c.lower() or any(
                                st in c2.lower() and st in c.lower() for st, _ in [(s, 0) for s in
                                COLUMN_SYNONYMS.get("salary", ((),))[0]])):
                            same_kind.append(t2)
                if any(self._mentions_entity(q, t2) for t2 in same_kind) and not self._mentions_entity(q, t):
                    continue
                return t, c
        return None

    @staticmethod
    def format_for_prompt(notes: List[str]) -> str:
        return "\n".join(f"- {n}" for n in notes)
