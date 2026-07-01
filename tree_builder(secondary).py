"""
tree_builder.py
===============
Local PageIndex — ingestion pipeline.

For each PDF in research_papers/:
  1. Check MD5 against ingestion_tracker.json — skip if already done
  2. Extract structured Markdown via marker (subprocess call)
  3. Parse Markdown headers into a nested node tree
  4. Summarise each node using qwen2-math:7b via Ollama
  5. Save tree JSON to tree_store/<paper_id>.json
  6. Update global_index.json and ingestion_tracker.json

Usage:
    python tree_builder.py
    python tree_builder.py --papers_dir path/to/pdfs
"""

import os
import re
import json
import hashlib
import argparse
import subprocess
import time
from pathlib import Path
from typing import Optional
import requests


# ── Config ────────────────────────────────────────────────────────────────────

PAPERS_DIR       = Path("research_papers")
PARSED_MD_DIR    = Path("parsed_md_output")
TREE_STORE_DIR   = Path("tree_store")
TRACKER_PATH     = Path("db/ingestion_tracker.json")
GLOBAL_INDEX_PATH = Path("db/global_index.json")

OLLAMA_URL       = "http://localhost:11434"
SUMMARISER_MODEL = "qwen2-math:7b"

# Summariser prompt — keep it tight, context-only
SUMMARY_PROMPT = """\
You are summarising one section of an academic research paper.
Write a 2-3 sentence summary of what this section covers.
Be specific — mention key methods, findings, or concepts.
Do not add anything not present in the text.

Section title: {title}
Section text:
{text}

Summary:"""


# ── Helpers ───────────────────────────────────────────────────────────────────

def compute_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path, default):
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return default


def save_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def ollama_generate(prompt: str, model: str = SUMMARISER_MODEL) -> str:
    """Call Ollama /api/generate and return the response text."""
    try:
        resp = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={"model": model, "prompt": prompt, "stream": False, "options": {"temperature": 0.0}},
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json().get("response", "").strip()
    except Exception as e:
        print(f"  [warn] Ollama error: {e}")
        return ""


# ── Step 1: PDF → Markdown via marker ─────────────────────────────────────────

def extract_pdf_to_markdown(pdf_path: Path, out_dir: Path) -> Optional[Path]:
    """
    Run marker on a single PDF and return the path to the .md output.
    marker writes <stem>.md into out_dir/.
    Falls back to pdftext if marker is not installed.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / f"{pdf_path.stem}.md"

    if md_path.exists():
        print(f"  [skip] markdown already exists: {md_path.name}")
        return md_path

    # Try marker first
    try:
        result = subprocess.run(
            ["marker_single", str(pdf_path), "--output_dir", str(out_dir)],
            capture_output=True, text=True, timeout=300
        )
        if result.returncode == 0 and md_path.exists():
            print(f"  [ok] marker extracted: {md_path.name}")
            return md_path
        else:
            print(f"  [warn] marker failed: {result.stderr[:200]}")
    except FileNotFoundError:
        print("  [warn] marker_single not found, trying pdftext...")

    # Fallback: pdftext
    try:
        import pdftext
        from pdftext.extraction import plain_level_output
        pages = plain_level_output(str(pdf_path), sort=True)
        text = "\n\n".join(p["text"] for p in pages if p.get("text"))
        md_path.write_text(text, encoding="utf-8")
        print(f"  [ok] pdftext extracted: {md_path.name}")
        return md_path
    except Exception as e:
        print(f"  [error] pdftext also failed: {e}")
        return None


# ── Step 2: Markdown → node tree ──────────────────────────────────────────────

def parse_markdown_to_tree(md_path: Path) -> list[dict]:
    """
    Walk the Markdown file and build a nested list of nodes.
    Each node:
        node_id     : zero-padded integer string e.g. "0001"
        title       : section heading text
        depth       : 0=document root, 1=#, 2=##, 3=###
        page_index  : estimated from <!-- page N --> markers or chunk count
        parent_id   : node_id of parent, or None for root
        children    : list of child node_ids (filled in post-pass)
        text        : raw section text (stripped of sub-header lines)
        summary     : filled later by summariser
    """
    content = md_path.read_text(encoding="utf-8")
    lines = content.split("\n")

    nodes: list[dict] = []
    counter = [0]

    def new_id():
        counter[0] += 1
        return f"{counter[0]:04d}"

    # Stack of (depth, node_id) for parent tracking
    stack: list[tuple[int, str]] = []

    current_node: Optional[dict] = None
    current_lines: list[str] = []
    current_page = 1

    def flush_node():
        nonlocal current_node, current_lines
        if current_node is not None:
            # Store only lines that are NOT sub-headers of this node
            body_lines = []
            for ln in current_lines:
                if re.match(r"^#{1,6}\s", ln):
                    break
                body_lines.append(ln)
            current_node["text"] = "\n".join(body_lines).strip()
            nodes.append(current_node)
        current_node = None
        current_lines = []

    header_re = re.compile(r"^(#{1,3})\s+(.*)")
    page_re   = re.compile(r"<!--\s*page\s+(\d+)\s*-->", re.IGNORECASE)

    for line in lines:
        # Detect page markers embedded by marker
        pm = page_re.search(line)
        if pm:
            current_page = int(pm.group(1))
            continue

        m = header_re.match(line)
        if m:
            flush_node()
            depth  = len(m.group(1))   # 1, 2, or 3
            title  = m.group(2).strip()
            nid    = new_id()

            # Find parent: pop stack until we find a shallower depth
            while stack and stack[-1][0] >= depth:
                stack.pop()
            parent_id = stack[-1][1] if stack else None
            stack.append((depth, nid))

            current_node = {
                "node_id":    nid,
                "title":      title,
                "depth":      depth,
                "page_index": current_page,
                "parent_id":  parent_id,
                "children":   [],
                "text":       "",
                "summary":    "",
            }
            current_lines = []
        else:
            if current_node is not None:
                current_lines.append(line)

    flush_node()

    # If no headers found at all, create a single root node
    if not nodes:
        nodes.append({
            "node_id":    "0001",
            "title":      md_path.stem,
            "depth":      1,
            "page_index": 1,
            "parent_id":  None,
            "children":   [],
            "text":       content.strip(),
            "summary":    "",
        })

    # Back-fill children lists
    node_map = {n["node_id"]: n for n in nodes}
    for node in nodes:
        pid = node["parent_id"]
        if pid and pid in node_map:
            node_map[pid]["children"].append(node["node_id"])

    return nodes


# ── Step 3: Summarise each node ───────────────────────────────────────────────

def summarise_nodes(nodes: list[dict], paper_id: str) -> list[dict]:
    """
    Call qwen2-math:7b to generate a summary for each node.
    Nodes with very short text get a summary derived from title only.
    """
    total = len(nodes)
    for i, node in enumerate(nodes, 1):
        text = node["text"].strip()
        title = node["title"]

        if not text or len(text) < 80:
            node["summary"] = f"{title} — short or empty section."
            continue

        # Truncate very long sections to avoid context overflow
        truncated = text[:3000] if len(text) > 3000 else text

        prompt = SUMMARY_PROMPT.format(title=title, text=truncated)
        print(f"  [{i}/{total}] summarising: {title[:60]}")
        summary = ollama_generate(prompt)
        node["summary"] = summary if summary else f"{title} — summary unavailable."

        # Small delay to avoid hammering Ollama
        time.sleep(0.1)

    return nodes


# ── Step 4: Assemble and save tree ────────────────────────────────────────────

def build_tree_json(paper_id: str, source_file: str, nodes: list[dict]) -> dict:
    """Wrap nodes into the full tree document."""
    return {
        "paper_id":    paper_id,
        "source_file": source_file,
        "total_nodes": len(nodes),
        "nodes":       nodes,
    }


# ── Main ingestion loop ────────────────────────────────────────────────────────

def ingest_papers(papers_dir: Path):
    TREE_STORE_DIR.mkdir(parents=True, exist_ok=True)
    PARSED_MD_DIR.mkdir(parents=True, exist_ok=True)
    Path("db").mkdir(parents=True, exist_ok=True)

    tracker     = load_json(TRACKER_PATH, {})
    global_index = load_json(GLOBAL_INDEX_PATH, {})

    pdf_files = sorted(papers_dir.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDFs found in {papers_dir}/")
        return

    print(f"Found {len(pdf_files)} PDFs in {papers_dir}/\n")

    for pdf_path in pdf_files:
        print(f"── Processing: {pdf_path.name}")

        # Step 1: MD5 check
        md5 = compute_md5(pdf_path)
        if tracker.get(md5, {}).get("status") == "completed":
            print(f"  [skip] already ingested (MD5 match)\n")
            continue

        tracker[md5] = {"file": pdf_path.name, "status": "in_progress"}
        save_json(TRACKER_PATH, tracker)

        # Step 2: Extract to Markdown
        md_path = extract_pdf_to_markdown(pdf_path, PARSED_MD_DIR)
        if md_path is None:
            print(f"  [error] extraction failed, skipping\n")
            tracker[md5]["status"] = "failed"
            save_json(TRACKER_PATH, tracker)
            continue

        # Step 3: Parse into node tree
        print("  [build] parsing headers into node tree...")
        nodes = parse_markdown_to_tree(md_path)
        print(f"  [build] {len(nodes)} nodes found")

        # Step 4: Summarise
        print("  [summarise] generating node summaries via qwen2-math:7b...")
        nodes = summarise_nodes(nodes, paper_id=pdf_path.stem)

        # Step 5: Save tree JSON
        paper_id = pdf_path.stem
        tree_data = build_tree_json(paper_id, pdf_path.name, nodes)
        tree_path = TREE_STORE_DIR / f"{paper_id}.json"
        save_json(tree_path, tree_data)
        print(f"  [save] tree saved: {tree_path}")

        # Step 6: Update global index and tracker
        global_index[paper_id] = {
            "source_file": pdf_path.name,
            "tree_file":   str(tree_path),
            "total_nodes": len(nodes),
            "md5":         md5,
        }
        save_json(GLOBAL_INDEX_PATH, global_index)

        tracker[md5]["status"] = "completed"
        save_json(TRACKER_PATH, tracker)

        print(f"  [done] {paper_id}\n")

    print(f"Ingestion complete. {len(global_index)} papers indexed.")
    print(f"Tree store: {TREE_STORE_DIR}/")
    print(f"Global index: {GLOBAL_INDEX_PATH}")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Local PageIndex tree builder")
    parser.add_argument("--papers_dir", type=Path, default=PAPERS_DIR,
                        help="Directory containing PDF files")
    args = parser.parse_args()
    ingest_papers(args.papers_dir)
