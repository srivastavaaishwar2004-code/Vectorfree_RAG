"""
evaluator.py
============
LLM-as-judge evaluation for the Local PageIndex RAG pipeline.

For each question in the eval set:
  1. Run query_pipeline and collect retrieved nodes + structured response
  2. Ask qwen2-math:7b to score the response on three dimensions:
       - Faithfulness     (0-1): every claim traceable to retrieved nodes?
       - Answer relevance (0-1): does response address the question?
       - Gap quality      (0-1): is the Research Gap section specific and grounded?
  3. Save per-question scores to eval_results.json
  4. Print summary table

Usage:
    python evaluator.py --eval_set eval_questions.json
    python evaluator.py --eval_set eval_questions.json --output eval_results.json
"""

import json
import argparse
import time
import re
from pathlib import Path
import query_pipeline
from query_pipeline import (
    load_global_index, load_json, save_json,
    select_relevant_papers, load_tree, tree_search_single_paper,
    extract_node_texts, rerank_nodes, assemble_prompt, generate_answer,
    has_confident_context, insufficient_context_answer,
    TOP_K_PAPERS, TOP_K_NODES, TOP_K_RERANKED, CHAT_HISTORY_PATH,
)
import requests


OLLAMA_URL      = "http://localhost:11434"
JUDGE_MODEL     = "qwen2-math:7b"
EVAL_RESULTS    = Path("eval_results.json")


# Judge prompt

JUDGE_PROMPT = """\
You are an expert evaluator assessing the quality of a RAG system's response.
You will be given a question, the context sections retrieved by the system, and the system's response.
Score the response on three dimensions, each from 0.0 to 1.0.

Scoring criteria:
- Faithfulness (0-1): Are all claims in the response directly supported by the retrieved context?
  1.0 = every claim is verifiable in context. 0.0 = response contradicts or ignores context.
- Answer relevance (0-1): Does the Exact Answer section directly answer the question asked?
  1.0 = fully addresses the question. 0.0 = completely off-topic.
- Gap quality (0-1): Is the Research Gap section specific, grounded in the context, and non-trivial?
  1.0 = identifies a precise, evidence-backed gap. 0.0 = generic or fabricated gap.

Question:
{"Component in a UAV ?"}

Retrieved context sections:
{"_GENERIC CONTEXT SECTION"}

System response:
{"AUV (Unmanned Aerial Vehicle) typically has several key components including:

1. Propulsion System: This includes engines and propellers that provide the necessary thrust for lift and movement through the air.

2. Avionics: This refers to electronic systems such as flight computers, navigation systems, sensors, and communication equipment.

3. Structure: The physical structure of the无人机 includes the body, frame, and any additional components like cameras or sensors.

4. Control Surface: These are parts of the plane that can be moved by the pilot or controller to control the roll, pitch, and heading of the drone.

5. Power System: This includes batteries and other power sources used to operate the无人机.

6. Communication System: This allows the无人机 to communicate with its operators, other drones, or ground vehicles.

7. Navigation System: This helps the无人机 keep track of its position and orientation, usually using a combination of GPS, barometric altitude sensors, and possibly other types of sensors like magnetometers or Inertial Measurement Units (IMUs).

8. Landing gear: This is used for takeoff and landing, and may include undercarriage or skids depending on the design of the无人机.

9. Ancillary Systems: These can include systems for water or soil sampling, mapping, or other specialized tasks depending on the purpose of the无人机."}

Reply ONLY with a JSON object — no other text:
{{
    "faithfulness": <float 0.0-1.0>,
    "answer_relevance": <float 0.0-1.0>,
    "gap_quality": <float 0.0-1.0>,
    "faithfulness_reason": "<one sentence>",
    "answer_relevance_reason": "<one sentence>",
    "gap_quality_reason": "<one sentence>"
}}"""


# Judge call

JUDGE_PROMPT = """\
You are an expert evaluator assessing the quality of a RAG system's response.
You will be given a question, the context sections retrieved by the system, and the system's response.
Score the response on three dimensions, each from 0.0 to 1.0.

Scoring criteria:
- Faithfulness: every claim should be directly supported by the retrieved context.
- Answer relevance: the Exact Answer section should directly answer the question asked.
- Gap quality: the Research Gap section should be specific and grounded in the context.

Question:
{query}

Retrieved context sections:
{context}

System response:
{response}

Reply ONLY with a JSON object in this format:
{{
    "faithfulness": <float 0.0-1.0>,
    "answer_relevance": <float 0.0-1.0>,
    "gap_quality": <float 0.0-1.0>,
    "faithfulness_reason": "<one sentence>",
    "answer_relevance_reason": "<one sentence>",
    "gap_quality_reason": "<one sentence>"
}}"""


def judge_response(query: str, context: str, response: str) -> dict:
    prompt = JUDGE_PROMPT.format(query=query, context=context, response=response)
    try:
        resp = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={"model": JUDGE_MODEL, "prompt": prompt, "stream": False,
                  "options": {"temperature": 0.0}},
            timeout=180,
        )
        resp.raise_for_status()
        raw = resp.json().get("response", "").strip()
        clean = raw.lstrip("```json").lstrip("```").rstrip("```").strip()
        return json.loads(clean)
    except Exception as e:
        print(f"  [warn] judge call failed: {e}")
        return {
            "faithfulness": -1, "answer_relevance": -1, "gap_quality": -1,
            "faithfulness_reason": "error", "answer_relevance_reason": "error",
            "gap_quality_reason": "error",
        }


# Run eval

def _normalize_id(value: str | None) -> str:
    if not value:
        return ""
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def retrieval_metrics(expected_source: str | None, top_nodes: list[dict]) -> dict:
    """
    Measure retrieval accuracy when an eval item includes source_paper.
    Example: "e2coop" matches "$E^2Coop$_ Energy Efficient...".
    """
    expected = _normalize_id(expected_source)
    if not expected:
        return {"expected_source": None, "hit": None, "rank": None, "mrr": None}

    seen_papers = []
    for node in top_nodes:
        paper_id = node.get("paper_id", "")
        if paper_id not in seen_papers:
            seen_papers.append(paper_id)

    rank = None
    for i, paper_id in enumerate(seen_papers, 1):
        normalized = _normalize_id(paper_id)
        if expected in normalized or normalized in expected:
            rank = i
            break

    return {
        "expected_source": expected_source,
        "hit": rank is not None,
        "rank": rank,
        "mrr": 1.0 / rank if rank else 0.0,
    }


def run_evaluation(
    eval_set_path: Path,
    output_path: Path,
    top_k_papers: int = TOP_K_PAPERS,
    top_k_nodes: int = TOP_K_NODES,
    top_k_reranked: int = TOP_K_RERANKED,
    use_llm_selector: bool = query_pipeline.USE_LLM_PAPER_SELECTOR,
):
    eval_questions = load_json(eval_set_path, [])
    if not eval_questions:
        print(f"No questions found in {eval_set_path}")
        return

    global_index = load_global_index()
    results = []

    print(f"Evaluating {len(eval_questions)} questions...\n")

    for i, item in enumerate(eval_questions, 1):
        query = item.get("question", item.get("query", ""))
        if not query:
            continue

        print(f"[{i}/{len(eval_questions)}] {query[:80]}")

        # Run pipeline — capture nodes and response
        # We monkey-patch run_query to also return retrieved nodes
        answer, top_nodes = _run_query_with_nodes(
            query,
            global_index,
            top_k_papers=top_k_papers,
            top_k_nodes=top_k_nodes,
            top_k_reranked=top_k_reranked,
            use_llm_selector=use_llm_selector,
        )

        if not answer:
            print("  [warn] no answer generated, skipping\n")
            continue

        # Build context string for judge
        context = "\n\n".join(
            f"[{n['paper_id']}] {n['title']}:\n{n['text'][:600]}"
            for n in top_nodes
        )

        # Score with LLM judge
        scores = judge_response(query, context, answer)
        retrieval = retrieval_metrics(item.get("source_paper"), top_nodes)
        print(f"  faithfulness={scores.get('faithfulness', -1):.2f}  "
              f"relevance={scores.get('answer_relevance', -1):.2f}  "
              f"gap={scores.get('gap_quality', -1):.2f}\n")
        if retrieval["expected_source"]:
            print(f"  retrieval_hit={retrieval['hit']}  "
                  f"rank={retrieval['rank']}  mrr={retrieval['mrr']:.3f}\n")

        results.append({
            "question":          query,
            "answer":            answer,
            "retrieved_nodes":   [{"paper_id": n["paper_id"], "title": n["title"]} for n in top_nodes],
            "retrieval":         retrieval,
            "scores":            scores,
        })

        save_json(output_path, results)
        time.sleep(0.5)

    # Print summary
    valid = [r for r in results if r["scores"].get("faithfulness", -1) >= 0]
    if valid:
        avg_f = sum(r["scores"]["faithfulness"]    for r in valid) / len(valid)
        avg_r = sum(r["scores"]["answer_relevance"] for r in valid) / len(valid)
        avg_g = sum(r["scores"]["gap_quality"]      for r in valid) / len(valid)
        print("=" * 50)
        print(f"EVALUATION SUMMARY  ({len(valid)} questions)")
        print(f"  Faithfulness      : {avg_f:.3f}")
        print(f"  Answer relevance  : {avg_r:.3f}")
        print(f"  Gap quality       : {avg_g:.3f}")
        print(f"  Mean score        : {(avg_f+avg_r+avg_g)/3:.3f}")
        retrieval_valid = [r for r in results if r.get("retrieval", {}).get("hit") is not None]
        if retrieval_valid:
            hit_rate = sum(1 for r in retrieval_valid if r["retrieval"]["hit"]) / len(retrieval_valid)
            mrr = sum(r["retrieval"]["mrr"] for r in retrieval_valid) / len(retrieval_valid)
            print(f"  Retrieval hit rate: {hit_rate:.3f}")
            print(f"  Retrieval MRR     : {mrr:.3f}")
        print("=" * 50)
        print(f"Full results saved to {output_path}")


# Helper: run query and capture top_nodes

def _run_query_with_nodes(
    query: str,
    global_index: dict,
    top_k_papers: int = TOP_K_PAPERS,
    top_k_nodes: int = TOP_K_NODES,
    top_k_reranked: int = TOP_K_RERANKED,
    use_llm_selector: bool = query_pipeline.USE_LLM_PAPER_SELECTOR,
) -> tuple[str, list[dict]]:
    """Same as run_query but returns (answer, top_nodes) for judge scoring."""
    selected = select_relevant_papers(
        query,
        global_index,
        top_k=top_k_papers,
        use_llm_selector=use_llm_selector,
    )
    all_candidates = []
    per_paper_limit = max(2, top_k_nodes // max(len(selected), 1))

    for paper_id in selected:
        tree = load_tree(paper_id)
        if tree is None:
            continue
        node_ids = tree_search_single_paper(query, paper_id, tree, top_k=per_paper_limit)
        candidates = extract_node_texts(node_ids, tree, paper_id)
        all_candidates.extend(candidates)

    if not all_candidates:
        return "", []

    top_nodes = rerank_nodes(query, all_candidates, top_k=top_k_reranked)
    confident, reason = has_confident_context(top_nodes)
    if not confident:
        return insufficient_context_answer(query, reason), top_nodes

    chat_history = load_json(CHAT_HISTORY_PATH, [])
    messages = assemble_prompt(query, top_nodes, chat_history, use_history=False)
    answer = generate_answer(query, messages)
    return answer, top_nodes


# Entry point

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLM-as-judge evaluator")
    parser.add_argument("--eval_set", type=Path, default=Path("eval_questions.json"),
                        help="JSON file with list of {question: ...} objects")
    parser.add_argument("--output", type=Path, default=EVAL_RESULTS,
                        help="Output path for eval results JSON")
    parser.add_argument("--top_k_papers", type=int, default=TOP_K_PAPERS,
                        help="How many papers to search after fast feasibility prefiltering")
    parser.add_argument("--top_k_nodes", type=int, default=TOP_K_NODES,
                        help="How many candidate nodes to collect before reranking")
    parser.add_argument("--top_k_reranked", type=int, default=TOP_K_RERANKED,
                        help="How many reranked nodes to place in the final context")
    parser.add_argument("--no_cross_encoder", action="store_true",
                        help="Disable BGE cross-encoder reranking and use lexical fallback")
    parser.add_argument("--use_llm_selector", action="store_true",
                        help="Use the local LLM to refine paper selection after lexical prefiltering")
    parser.add_argument("--min_rerank_score", type=float, default=query_pipeline.MIN_RERANK_SCORE,
                        help="Minimum accepted BGE cross-encoder score before abstaining")
    parser.add_argument("--min_lexical_score", type=float, default=query_pipeline.MIN_LEXICAL_SCORE,
                        help="Minimum accepted lexical fallback score before abstaining")
    args = parser.parse_args()

    if args.no_cross_encoder:
        query_pipeline.USE_CROSS_ENCODER = False
    query_pipeline.MIN_RERANK_SCORE = args.min_rerank_score
    query_pipeline.MIN_LEXICAL_SCORE = args.min_lexical_score

    run_evaluation(
        args.eval_set,
        args.output,
        top_k_papers=args.top_k_papers,
        top_k_nodes=args.top_k_nodes,
        top_k_reranked=args.top_k_reranked,
        use_llm_selector=args.use_llm_selector,
    )
