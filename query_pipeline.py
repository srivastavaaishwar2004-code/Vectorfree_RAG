"""Local PageIndex query pipeline: select papers, retrieve nodes, rerank, answer."""

import json
import argparse
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Optional
import requests

CrossEncoder = None
_RERANKER = None


# Config

TREE_STORE_DIR     = Path("tree_store")
GLOBAL_INDEX_PATH  = Path("db/global_index.json")
CHAT_HISTORY_PATH  = Path("rag_chat_history.json")

OLLAMA_URL         = "http://localhost:11434"
REASONING_MODEL    = "qwen2-math:7b"
GENERATION_MODEL   = "qwen2-math:7b"
RERANKER_MODEL     = "BAAI/bge-reranker-large"

TOP_K_NODES        = 16   # how many nodes to pass to reranker
TOP_K_RERANKED     = 6    # how many to keep after reranking
TOP_K_PAPERS       = 8    # how many papers to search after fast prefiltering
PAPER_PREFILTER    = 40   # how many paper summaries to consider before final selection
MAX_CONTEXT_CHARS  = 12000
MAX_NODE_CHARS     = 2500
USE_CROSS_ENCODER  = os.getenv("USE_CROSS_ENCODER", "1").lower() in {"1", "true", "yes"}
USE_CHAT_HISTORY   = os.getenv("USE_CHAT_HISTORY", "0").lower() in {"1", "true", "yes"}
USE_LLM_PAPER_SELECTOR = os.getenv("USE_LLM_PAPER_SELECTOR", "0").lower() in {"1", "true", "yes"}
USE_LLM_TREE_SEARCH = os.getenv("USE_LLM_TREE_SEARCH", "0").lower() in {"1", "true", "yes"}
MIN_RERANK_SCORE   = float(os.getenv("MIN_RERANK_SCORE", "0.05"))
MIN_LEXICAL_SCORE  = float(os.getenv("MIN_LEXICAL_SCORE", "8.0"))

ANSWER_HEADINGS = ("## Abstract", "## Exact Answer", "## Introduction", "## Research Gap")
ANSWER_BOILERPLATE = {
    "A concise 2-3 sentence summary of the answer.",
    "The direct answer to the user's question, with specific points, lists, or steps when helpful.",
    "Background and context relevant to the question, drawn from the retrieved sections.",
    "What the retrieved papers leave unanswered, or what open problems remain in this area.",
}


# Helpers

def load_json(path: Path, default):
    if path.exists() and path.stat().st_size > 0:
        with open(path, encoding="utf-8") as f:
            try:
                return json.load(f)
            except json.JSONDecodeError:
                backup = path.with_suffix(path.suffix + ".bad")
                path.replace(backup)
                print(f"[warn] Invalid JSON in {path}; moved it to {backup}")
    return default


def save_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def _tokenize(text: str) -> set[str]:
    stopwords = {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
        "how", "in", "is", "it", "of", "on", "or", "the", "to", "used",
        "using", "what", "which", "with",
    }
    return {
        token
        for token in re.findall(r"[a-zA-Z0-9]+", text.lower())
        if len(token) > 2 and token not in stopwords
    }


def _lexical_score(query: str, text: str) -> float:
    query_terms = _tokenize(query)
    if not query_terms:
        return 0.0

    text_lower = text.lower()
    text_terms = _tokenize(text_lower)
    overlap = len(query_terms & text_terms)
    phrase_bonus = sum(1 for term in query_terms if term in text_lower)
    return overlap * 3.0 + phrase_bonus * 0.25


def _phrase_score(query: str, text: str) -> float:
    words = re.findall(r"[a-zA-Z0-9]+", query.lower())
    text_lower = " ".join(re.findall(r"[a-zA-Z0-9]+", text.lower()))
    score = 0.0
    for size in range(2, min(6, len(words) + 1)):
        for i in range(len(words) - size + 1):
            phrase = " ".join(words[i:i + size])
            if phrase in text_lower:
                score += size * 4.0
    return score


def _retrieval_score(query: str, text: str) -> float:
    return _lexical_score(query, text) + _phrase_score(query, text)


def _searchable(text: str) -> str:
    return f"{text} {' '.join(re.findall(r'[a-zA-Z0-9]+', text.lower()))}"


def _normalize_id(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def _json_from_model(raw: str) -> dict:
    clean = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
    return json.loads(clean)


def _resolve_paper_id(candidate: str, global_index: dict) -> Optional[str]:
    """Resolve LLM-returned paper aliases/case variants to stored paper IDs."""
    if candidate in global_index:
        return candidate

    normalized_candidate = _normalize_id(candidate)
    for paper_id, meta in global_index.items():
        options = [
            _normalize_id(paper_id),
            _normalize_id(meta.get("source_file", "")),
        ]
        if normalized_candidate in options:
            return paper_id
        if any(normalized_candidate and normalized_candidate in option for option in options):
            return paper_id
        if any(option and option in normalized_candidate for option in options):
            return paper_id

    return None


def _resolve_selected_papers(selected: list[str], fallback: list[str], global_index: dict, top_k: int) -> list[str]:
    valid = []
    for paper_id in selected + fallback:
        resolved = _resolve_paper_id(paper_id, global_index)
        if resolved and resolved not in valid:
            valid.append(resolved)
        if len(valid) >= top_k:
            break
    return valid or fallback[:top_k]


def _paper_search_text(paper_id: str, meta: dict) -> str:
    """
    Build a compact, retrieval-friendly representation of a paper.
    Titles and summaries are much faster to scan than full paper text, but
    they are far more accurate than filenames alone.
    """
    parts = [paper_id, meta.get("source_file", "")]
    tree = load_tree(paper_id)
    if tree:
        for node in tree.get("nodes", []):
            parts.append(node.get("title", ""))
            parts.append(node.get("summary", ""))
    return " ".join(parts)


def _node_search_text(node: dict, include_text: bool = False) -> str:
    parts = [node.get("title", ""), node.get("summary", "")]
    if include_text:
        parts.append(node.get("text", "")[:MAX_NODE_CHARS])
    return " ".join(parts)


def _compact_text(text: str, query: str, max_chars: int = MAX_NODE_CHARS) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_chars:
        return text

    sentences = re.split(r"(?<=[.!?])\s+", text)
    scored = [
        (_lexical_score(query, sentence), i, sentence)
        for i, sentence in enumerate(sentences)
        if sentence.strip()
    ]
    scored.sort(key=lambda item: (item[0], -item[1]), reverse=True)

    selected = []
    used = 0
    for score, _, sentence in scored:
        if score <= 0 and selected:
            break
        if used + len(sentence) + 1 > max_chars:
            continue
        selected.append(sentence)
        used += len(sentence) + 1
        if used >= max_chars * 0.85:
            break

    if selected:
        return " ".join(selected)

    return text[:max_chars].rsplit(" ", 1)[0] + "..."


def _clean_generated_answer(answer: str) -> str:
    return "\n".join(
        line.rstrip()
        for line in answer.strip().splitlines()
        if line.strip() != ":" and line.strip() not in ANSWER_BOILERPLATE
    ).strip()


def _has_required_answer_sections(answer: str) -> bool:
    return all(heading in answer for heading in ANSWER_HEADINGS)


def _question_requests_gap(query: str) -> bool:
    return bool(re.search(r"\b(gap|future|limitation|challenge|open problem|unanswered|future work)\b", query.lower()))


def _guard_research_gap(query: str, answer: str) -> str:
    if _question_requests_gap(query) or "## Research Gap" not in answer:
        return answer
    prefix = answer.split("## Research Gap", 1)[0].rstrip()
    return (
        f"{prefix}\n\n"
        "## Research Gap\n"
        "The user did not ask for a research gap. The retrieved context used for this answer "
        "does not need a separate research-gap claim."
    )


def _fallback_structured_answer(answer: str) -> str:
    exact_answer = answer.strip() or "The model did not generate an answer from the retrieved context."
    return (
        "## Abstract\n"
        f"{exact_answer}\n\n"
        "## Exact Answer\n"
        f"{exact_answer}\n\n"
        "## Introduction\n"
        "The retrieved context above is the only source used for this answer.\n\n"
        "## Research Gap\n"
        "The generated answer did not provide a source-grounded research gap. "
        "Use only future work or limitations explicitly present in retrieved context."
    )


def print_response(answer: str):
    print(f"\n{'='*60}")
    print("RESPONSE")
    print(f"{'='*60}")
    print(answer)
    print(f"{'='*60}\n")


def _ranked_candidates(scored, top_k: int, ranker: str) -> list[dict]:
    top = []
    for rank, (score, candidate) in enumerate(scored[:top_k], 1):
        item = dict(candidate)
        item.update(
            retrieval_score=float(score),
            retrieval_ranker=ranker,
            retrieval_rank=rank,
        )
        top.append(item)
    return top


def _print_scores(scored, top_k: int, score_fmt: str):
    for score, c in scored[:top_k]:
        print(f"  score={score:{score_fmt}}  [{c['paper_id']}] {c['title'][:60]}")


def ollama_generate(prompt: str, model: str = REASONING_MODEL) -> str:
    """Call Ollama /api/generate — used for tree search reasoning."""
    try:
        resp = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={"model": model, "prompt": prompt, "stream": False,
                  "options": {"temperature": 0.0}},
            timeout=600,
        )
        resp.raise_for_status()
        return resp.json().get("response", "").strip()
    except Exception as e:
        print(f"[error] Ollama generate error: {e}")
        return ""


# Step 1: Load global index

def load_global_index() -> dict:
    index = load_json(GLOBAL_INDEX_PATH, {})
    if not index:
        raise FileNotFoundError(
            f"Global index not found at {GLOBAL_INDEX_PATH}. "
            "Run tree_builder.py first."
        )
    return index


@lru_cache(maxsize=512)
def load_tree(paper_id: str) -> Optional[dict]:
    tree_path = TREE_STORE_DIR / f"{paper_id}.json"
    if not tree_path.exists():
        return None
    with open(tree_path, encoding="utf-8") as f:
        return json.load(f)


# Step 2: Tree selector - which papers to search

TREE_SELECT_PROMPT = """\
Select up to {top_k} papers likely to answer the question.

Question: {query}

Papers:
{paper_list}

Reply only as JSON:
{{"thinking": "<brief reason>", "selected_papers": ["paper_id"]}}"""


def select_relevant_papers(
    query: str,
    global_index: dict,
    top_k: int = TOP_K_PAPERS,
    prefilter: int = PAPER_PREFILTER,
    use_llm_selector: bool = USE_LLM_PAPER_SELECTOR,
) -> list[str]:
    """
    Fast feasibility pass over the library.
    Scores every paper using title/source plus tree titles and summaries, keeps a
    wider candidate set, then searches the best papers. This avoids the old
    behavior where only filenames decided which papers were even considered.
    """
    paper_ids = list(global_index.keys())

    if len(paper_ids) <= top_k:
        return paper_ids

    title_scores = {
        paper_id: _retrieval_score(query, _searchable(f"{paper_id} {meta.get('source_file', '')}"))
        for paper_id, meta in global_index.items()
    }
    quick_scored = sorted(
        ((score, paper_id) for paper_id, score in title_scores.items()),
        key=lambda item: item[0],
        reverse=True,
    )
    shortlist_size = min(len(quick_scored), max(prefilter * 3, top_k))
    shortlist = [paper_id for _, paper_id in quick_scored[:shortlist_size]]

    scored = []
    for paper_id in shortlist:
        meta = global_index.get(paper_id, {})
        haystack = _searchable(_paper_search_text(paper_id, meta))
        scored.append((_retrieval_score(query, haystack) + title_scores.get(paper_id, 0.0) * 2.0, paper_id))

    scored.sort(key=lambda item: item[0], reverse=True)
    candidate_ids = [paper_id for score, paper_id in scored[:prefilter] if score > 0]
    if not candidate_ids:
        candidate_ids = [paper_id for _, paper_id in scored[:prefilter]]

    if not use_llm_selector:
        selected = candidate_ids[:top_k]
        print(f"[paper select] lexical selected papers: {selected}")
        return selected

    paper_list = "\n".join(
        f"  {pid}: {global_index[pid].get('source_file', pid)}"
        for pid in candidate_ids[:min(prefilter, len(candidate_ids))]
    )

    prompt = TREE_SELECT_PROMPT.format(query=query, paper_list=paper_list, top_k=top_k)
    raw = ollama_generate(prompt)

    try:
        result = _json_from_model(raw)
        selected = result.get("selected_papers", candidate_ids[:top_k])
        print(f"[tree select] reasoning: {result.get('thinking', '')[:120]}")
        selected_resolved = _resolve_selected_papers(selected, candidate_ids, global_index, top_k)
        print(f"[tree select] selected papers: {selected_resolved}")
        return selected_resolved
    except Exception as e:
        selected = candidate_ids[:top_k]
        print(f"[warn] paper selection parsing failed ({e}), using lexical top {len(selected)} papers")
        print(f"[paper select] selected papers: {selected}")
        return selected


# Step 3: Tree search - fast lexical by default, optional LLM reasoning

TREE_SEARCH_PROMPT = """\
Select up to {top_k} relevant node IDs for the question.

Question: {query}
Paper: {paper_id}
Tree:
{tree_repr}

Reply only as JSON:
{{"thinking": "<brief reason>", "node_list": ["node_id"]}}"""


def lexical_tree_search(query: str, tree: dict, top_k: int) -> list[str]:
    """Fast node selection from titles, summaries, and a small text preview."""
    nodes = tree.get("nodes", [])
    if not nodes:
        return []

    if len(nodes) <= top_k:
        return [node["node_id"] for node in nodes]

    scored = sorted(
        (
            (_retrieval_score(query, _node_search_text(node, include_text=True)), node["node_id"])
            for node in nodes
        ),
        key=lambda item: item[0],
        reverse=True,
    )
    positive = [node_id for score, node_id in scored if score > 0]
    return (positive or [node_id for _, node_id in scored])[:top_k]


def llm_tree_search(query: str, paper_id: str, tree: dict, top_k: int) -> list[str]:
    """Ask the local LLM to select nodes from one paper tree."""
    nodes = tree.get("nodes", [])
    if not nodes:
        return []

    if len(nodes) <= top_k:
        return [node["node_id"] for node in nodes]

    # Build compact tree representation (no full text — summaries only)
    tree_repr_lines = []
    for node in nodes:
        indent = "  " * (node["depth"] - 1)
        summary_short = node["summary"][:120].replace("\n", " ")
        tree_repr_lines.append(
            f"{indent}[{node['node_id']}] (p.{node['page_index']}) {node['title']}\n"
            f"{indent}  Summary: {summary_short}"
        )
    tree_repr = "\n".join(tree_repr_lines)

    prompt = TREE_SEARCH_PROMPT.format(
        query=query,
        paper_id=paper_id,
        tree_repr=tree_repr,
        top_k=top_k,
    )

    raw = ollama_generate(prompt)

    try:
        result = _json_from_model(raw)
        print(f"  [{paper_id}] thinking: {result.get('thinking', '')[:100]}")
        return result.get("node_list", [])
    except Exception as e:
        print(f"  [warn] tree search parse failed for {paper_id}: {e}")
        return []


def tree_search_single_paper(
    query: str,
    paper_id: str,
    tree: dict,
    top_k: int,
    use_llm_tree_search: bool = USE_LLM_TREE_SEARCH,
) -> list[str]:
    if not use_llm_tree_search:
        return lexical_tree_search(query, tree, top_k)
    return llm_tree_search(query, paper_id, tree, top_k) or lexical_tree_search(query, tree, top_k)


def extract_node_texts(node_ids: list[str], tree: dict, paper_id: str) -> list[dict]:
    node_map = {n["node_id"]: n for n in tree.get("nodes", [])}
    return [
        {
            "paper_id": paper_id,
            "node_id": nid,
            "title": node_map[nid]["title"],
            "page_index": node_map[nid]["page_index"],
            "text": node_map[nid]["text"],
        }
        for nid in node_ids
        if nid in node_map
    ]


# Step 4: BGE reranker

def rerank_nodes(query: str, candidates: list[dict], top_k: int) -> list[dict]:
    """
    Score each candidate node against the query using BGE cross-encoder.
    Returns top_k nodes sorted by relevance score descending.
    """
    if not candidates:
        return []

    def lexical_rerank(reason: str) -> list[dict]:
        scored = sorted(
            ((_lexical_score(query, f"{c['title']} {c['text']}"), c) for c in candidates),
            key=lambda item: item[0],
            reverse=True,
        )
        top = _ranked_candidates(scored, top_k, "lexical")
        print(f"[rerank] lexical fallback ({reason}): {len(candidates)} candidates -> top {len(top)} kept")
        _print_scores(scored, top_k, ".2f")
        return top

    if not USE_CROSS_ENCODER:
        return lexical_rerank("USE_CROSS_ENCODER is disabled")

    global CrossEncoder, _RERANKER
    try:
        if CrossEncoder is None:
            from sentence_transformers import CrossEncoder as _CrossEncoder
            CrossEncoder = _CrossEncoder
        if _RERANKER is None:
            _RERANKER = CrossEncoder(RERANKER_MODEL)

        pairs = [[query, f"{c['title']}\n{c['text'][:MAX_NODE_CHARS]}"] for c in candidates]
        scores = _RERANKER.predict(pairs)
    except Exception as e:
        return lexical_rerank(f"BGE reranker unavailable: {e}")

    scored = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
    if scored and float(scored[0][0]) < MIN_RERANK_SCORE:
        return lexical_rerank(f"BGE scores below {MIN_RERANK_SCORE:.3f}")

    top = _ranked_candidates(scored, top_k, "bge-cross-encoder")

    print(f"[rerank] BGE cross-encoder {len(candidates)} candidates -> top {len(top)} kept")
    _print_scores(scored, top_k, ".3f")

    return top


# Step 5: Prompt assembly

SYSTEM_PROMPT = """\
Answer only from the provided paper context. If context is insufficient, say so.
Do not import generic robotics knowledge or phrases from unrelated papers.
Use exactly these sections:

## Abstract
Brief 2-3 sentence summary. Preserve precise definitions from the context.

## Exact Answer
Direct answer first. Use bullets/tables for lists, comparisons, steps, methods,
causes, or limitations. If the question asks "according to the authors", use
the authors' exact definition terms when available. Every point must be grounded
in retrieved context; do not replace force-control definitions with position
control unless the context explicitly says so.

## Introduction
Brief background from the retrieved sections. Mention why the authors consider
the topic important only if the context supports it.

## Research Gap
List only future work, open problems, or limitations explicitly present in the
retrieved context. If none are retrieved, write that the retrieved context does
not state a research gap. Never invent generic gaps."""


def insufficient_context_answer(query: str, reason: str) -> str:
    return (
        "## Abstract\n"
        f"The retrieved context is insufficient to answer: {query}\n\n"
        "## Exact Answer\n"
        "No exact answer can be given from the retrieved context. "
        f"{reason}\n\n"
        "## Introduction\n"
        f"{reason}\n\n"
        "## Research Gap\n"
        "The retrieved context does not state a research gap."
    )


def has_confident_context(top_nodes: list[dict]) -> tuple[bool, str]:
    if not top_nodes:
        return False, "No candidate context sections survived reranking."

    best = top_nodes[0]
    score = best.get("retrieval_score")
    ranker = best.get("retrieval_ranker")
    thresholds = {"bge-cross-encoder": ("BGE reranker", MIN_RERANK_SCORE, ".3f"), "lexical": ("lexical retrieval", MIN_LEXICAL_SCORE, ".2f")}
    if score is not None and ranker in thresholds:
        label, threshold, fmt = thresholds[ranker]
        if score >= threshold:
            return True, "Retrieved context passed the confidence check."
        return (
            False,
            f"The best {label} score was {score:{fmt}}, below the minimum "
            f"confidence threshold of {threshold:{fmt}}.",
        )

    return True, "Retrieved context passed the confidence check."


def assemble_prompt(
    query: str,
    top_nodes: list[dict],
    chat_history: list[dict] | None = None,
    use_history: bool = USE_CHAT_HISTORY,
) -> list[dict]:
    context_parts = []
    total_chars = 0
    for node in top_nodes:
        compact = _compact_text(node["text"], query)
        remaining = MAX_CONTEXT_CHARS - total_chars
        if remaining <= 0:
            break
        compact = compact[:remaining]
        total_chars += len(compact)
        context_parts.append(
            f"--- [{node['paper_id']}] {node['title']} (page {node['page_index']}) ---\n"
            f"{compact}"
        )
    context = "\n\n".join(context_parts)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if use_history and chat_history:
        messages.extend(chat_history[-8:])
    messages.append({"role": "user", "content": f"Context sections:\n\n{context}\n\nQuestion: {query}"})
    return messages


# Step 6: Generation

def generate_answer(query: str, messages: list[dict]) -> str:
    prompt_parts = []
    for message in messages:
        role = message["role"].upper()
        prompt_parts.append(f"{role}:\n{message['content']}")

    prompt = "\n\n".join(prompt_parts)
    heading_list = ", ".join(ANSWER_HEADINGS)
    prompt += (
        "\n\nASSISTANT:\n"
        f"Use exactly these markdown headings in this order: {heading_list}.\n"
        "Put the most direct, usable answer under ## Exact Answer.\n"
        "If the question does not ask for research gaps, do not invent one; say it was not requested.\n"
    )
    answer = ollama_generate(prompt, model=GENERATION_MODEL)
    answer = _clean_generated_answer(answer)

    if answer and _has_required_answer_sections(answer):
        return _guard_research_gap(query, answer)

    if not answer:
        return ""

    return _guard_research_gap(query, _fallback_structured_answer(answer))


# Step 7: Logging

def log_to_history(query: str, answer: str) -> list[dict]:
    history = load_json(CHAT_HISTORY_PATH, [])
    history.append({"role": "user",      "content": query})
    history.append({"role": "assistant", "content": answer})
    save_json(CHAT_HISTORY_PATH, history)
    return history


# Main query loop

def run_query(
    query: str,
    global_index: dict,
    top_k_papers: int = TOP_K_PAPERS,
    top_k_nodes: int = TOP_K_NODES,
    top_k_reranked: int = TOP_K_RERANKED,
    use_history: bool = USE_CHAT_HISTORY,
    use_llm_selector: bool = USE_LLM_PAPER_SELECTOR,
    use_llm_tree_search: bool = USE_LLM_TREE_SEARCH,
):
    print(f"\n{'='*60}")
    print(f"Query: {query}")
    print(f"{'='*60}\n")

    # 1. Select relevant papers
    print("[1/5] Selecting relevant papers...")
    selected_paper_ids = select_relevant_papers(
        query,
        global_index,
        top_k=top_k_papers,
        use_llm_selector=use_llm_selector,
    )

    # 2. Tree search across selected papers
    search_mode = "LLM" if use_llm_tree_search else "lexical"
    print(f"\n[2/5] Running {search_mode} tree search across {len(selected_paper_ids)} papers...")
    all_candidates: list[dict] = []
    per_paper_limit = max(2, top_k_nodes // max(len(selected_paper_ids), 1))

    for paper_id in selected_paper_ids:
        tree = load_tree(paper_id)
        if tree is None:
            print(f"  [warn] tree not found for {paper_id}, skipping")
            continue
        node_ids = tree_search_single_paper(
            query,
            paper_id,
            tree,
            top_k=per_paper_limit,
            use_llm_tree_search=use_llm_tree_search,
        )
        candidates = extract_node_texts(node_ids, tree, paper_id)
        all_candidates.extend(candidates)
        print(f"  [{paper_id}] retrieved {len(candidates)} nodes")

    if not all_candidates:
        print("\n[warn] No relevant nodes found across selected papers.")
        return "No relevant context found. Please try rephrasing your question."

    # 3. Rerank
    print(f"\n[3/5] Reranking {len(all_candidates)} candidates...")
    top_nodes = rerank_nodes(query, all_candidates, top_k=top_k_reranked)
    confident, reason = has_confident_context(top_nodes)
    if not confident:
        answer = insufficient_context_answer(query, reason)
        print(f"\n[warn] {reason}")
        log_to_history(query, answer)
        print_response(answer)
        return answer

    # 4. Assemble prompt
    print("\n[4/5] Assembling prompt...")
    chat_history = load_json(CHAT_HISTORY_PATH, [])
    messages = assemble_prompt(query, top_nodes, chat_history, use_history=use_history)

    # 5. Generate
    print("[5/5] Generating structured response via qwen2-math:7b...")
    answer = generate_answer(query, messages)

    # 6. Log
    log_to_history(query, answer)

    print_response(answer)

    return answer


def interactive_loop(
    global_index: dict,
    top_k_papers: int = TOP_K_PAPERS,
    top_k_nodes: int = TOP_K_NODES,
    top_k_reranked: int = TOP_K_RERANKED,
    use_history: bool = USE_CHAT_HISTORY,
    use_llm_selector: bool = USE_LLM_PAPER_SELECTOR,
    use_llm_tree_search: bool = USE_LLM_TREE_SEARCH,
):
    print("Local PageIndex RAG — interactive mode")
    print("Type 'exit' or 'quit' to stop.\n")

    while True:
        try:
            query = input("Question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not query:
            continue
        if query.lower() in ("exit", "quit"):
            break

        run_query(
            query,
            global_index,
            top_k_papers=top_k_papers,
            top_k_nodes=top_k_nodes,
            top_k_reranked=top_k_reranked,
            use_history=use_history,
            use_llm_selector=use_llm_selector,
            use_llm_tree_search=use_llm_tree_search,
        )


# Entry point

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Local PageIndex query pipeline")
    parser.add_argument("--query", type=str, default=None, help="Single query to run")
    parser.add_argument("--top_k_papers", type=int, default=TOP_K_PAPERS)
    parser.add_argument("--top_k_nodes", type=int, default=TOP_K_NODES)
    parser.add_argument("--top_k_reranked", type=int, default=TOP_K_RERANKED)
    parser.add_argument("--no_cross_encoder", action="store_true")
    parser.add_argument("--use_history", action="store_true")
    parser.add_argument("--use_llm_selector", action="store_true")
    parser.add_argument("--use_llm_tree_search", action="store_true")
    parser.add_argument("--min_rerank_score", type=float, default=MIN_RERANK_SCORE)
    parser.add_argument("--min_lexical_score", type=float, default=MIN_LEXICAL_SCORE)
    args = parser.parse_args()

    if args.no_cross_encoder:
        USE_CROSS_ENCODER = False
    MIN_RERANK_SCORE = args.min_rerank_score
    MIN_LEXICAL_SCORE = args.min_lexical_score

    global_index = load_global_index()
    print(f"Loaded global index: {len(global_index)} papers available\n")

    run_kwargs = dict(
        top_k_papers=args.top_k_papers,
        top_k_nodes=args.top_k_nodes,
        top_k_reranked=args.top_k_reranked,
        use_history=args.use_history,
        use_llm_selector=args.use_llm_selector,
        use_llm_tree_search=args.use_llm_tree_search,
    )

    if args.query:
        run_query(args.query, global_index, **run_kwargs)
    else:
        interactive_loop(global_index, **run_kwargs)

