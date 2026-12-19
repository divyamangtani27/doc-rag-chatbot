"""Mind map & flowchart generator: JSON tree validation, repair, and Graphviz DOT."""

from collections import deque
from dataclasses import dataclass, field
import json
import re
import textwrap
from typing import Literal

from src.config import (
    MINDMAP_MAX_BRANCHES,
    MINDMAP_MAX_DEPTH,
    MINDMAP_MAX_LABEL_WORDS,
    MINDMAP_MAX_NODES,
)
from src.rag_engine import LLMClient, StatusCallback

DiagramLayout = Literal["mindmap", "flowchart"]

MINDMAP_LEGEND = (
    "Legend: Dark teal = Document topic  |  Medium teal = Main branches  |  Light teal = Key details"
)

# Level palette from darkest (root) to lightest (leaves) matching theme teal #0f766e.
_LEVEL_STYLES: tuple[dict[str, str], ...] = (
    {"fillcolor": "#0f766e", "fontcolor": "#ffffff", "color": "#115e59", "fontsize": "15", "penwidth": "2.0"},
    {"fillcolor": "#99f6e4", "fontcolor": "#0f172a", "color": "#0f766e", "fontsize": "12", "penwidth": "1.4"},
    {"fillcolor": "#f0fdfa", "fontcolor": "#0f172a", "color": "#5eead4", "fontsize": "10.5", "penwidth": "1.2"},
)


class MindMapParseError(ValueError):
    """Raised when Gemini returns an unusable mind map JSON structure."""


@dataclass
class MindMapNode:
    """A single node inside a validated mind map tree."""

    title: str
    children: list["MindMapNode"] = field(default_factory=list)


def _clean_label(raw_title: object, max_words: int = MINDMAP_MAX_LABEL_WORDS) -> str:
    """Normalize whitespace and cap labels at `max_words` plain-language words."""
    text = re.sub(r"\s+", " ", str(raw_title or "")).strip()
    if not text:
        return ""
    words = text.split(" ")
    if len(words) > max_words:
        return " ".join(words[:max_words])
    return text


def _extract_json_dict(raw_text: str) -> dict | None:
    """Leniently extract a JSON dictionary from raw LLM output."""
    cleaned = raw_text.strip()
    fence_match = re.match(
        r"^```(?:json)?\s*(.*?)\s*```$",
        cleaned,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if fence_match:
        cleaned = fence_match.group(1).strip()

    for candidate in (cleaned,):
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    brace_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if brace_match:
        try:
            parsed = json.loads(brace_match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return None
    return None


def _repair_subtree_bfs(
    raw_root: dict,
    max_depth: int = MINDMAP_MAX_DEPTH,
    max_branches: int = MINDMAP_MAX_BRANCHES,
    max_nodes: int = MINDMAP_MAX_NODES,
    max_label_words: int = MINDMAP_MAX_LABEL_WORDS,
) -> MindMapNode:
    """Validate and repair a raw JSON tree using BFS to preserve broad branches."""
    root_title = _clean_label(raw_root.get("title"), max_words=max_label_words)
    if not root_title:
        raise MindMapParseError(
            "Could not build a mind map because the root topic was empty. Please retry."
        )

    root = MindMapNode(title=root_title)
    node_count = 1
    queue: deque[tuple[MindMapNode, dict, int]] = deque([(root, raw_root, 1)])

    while queue and node_count < max_nodes:
        parent_node, raw_parent, level = queue.popleft()
        if level >= max_depth:
            continue

        raw_children = raw_parent.get("children")
        if not isinstance(raw_children, list):
            continue

        added_here = 0
        for child in raw_children:
            if added_here >= max_branches or node_count >= max_nodes:
                break
            if isinstance(child, str):
                child_dict: dict = {"title": child, "children": []}
            elif isinstance(child, dict):
                child_dict = child
            else:
                continue

            child_title = _clean_label(child_dict.get("title"), max_words=max_label_words)
            if not child_title:
                continue

            child_node = MindMapNode(title=child_title)
            parent_node.children.append(child_node)
            added_here += 1
            node_count += 1
            queue.append((child_node, child_dict, level + 1))

    return root


def parse_and_repair_mindmap(
    raw_output: str,
    max_depth: int = MINDMAP_MAX_DEPTH,
    max_branches: int = MINDMAP_MAX_BRANCHES,
    max_nodes: int = MINDMAP_MAX_NODES,
    max_label_words: int = MINDMAP_MAX_LABEL_WORDS,
) -> MindMapNode:
    """Parse Gemini's JSON tree and repair malformed nodes or oversized trees."""
    payload = _extract_json_dict(raw_output)
    if payload is None:
        raise MindMapParseError(
            "Gemini did not return a valid mind map JSON tree. Please click Retry."
        )

    root = _repair_subtree_bfs(
        payload,
        max_depth=max_depth,
        max_branches=max_branches,
        max_nodes=max_nodes,
        max_label_words=max_label_words,
    )
    if not root.children:
        raise MindMapParseError(
            "The generated mind map had no branches to display. Please click Retry."
        )
    return root


def _build_mindmap_prompt(summary_markdown: str, document_title: str) -> str:
    return (
        f"Convert this summary of '{document_title}' into a clean JSON mind map tree.\n"
        "Strict JSON schema:\n"
        '{"title": "<main topic>", "children": [{"title": "<branch>", "children": [{"title": "<detail>", "children": []}]}]}\n'
        "Rules:\n"
        f"- Maximum depth: {MINDMAP_MAX_DEPTH} levels (root -> main branches -> details).\n"
        f"- Maximum {MINDMAP_MAX_BRANCHES} children per node, and at most {MINDMAP_MAX_NODES} nodes total.\n"
        f"- Keep every label short and plain-language (at most {MINDMAP_MAX_LABEL_WORDS} words).\n"
        "- Use ONLY information from the summary below.\n"
        "- Return valid JSON ONLY with no extra text or markdown.\n\n"
        f"Summary:\n{summary_markdown}"
    )


def generate_mindmap(
    summary_markdown: str,
    document_title: str,
    llm_client: LLMClient,
    status_callback: StatusCallback | None = None,
) -> MindMapNode:
    """Generate and validate a `MindMapNode` tree from a document summary."""
    if not summary_markdown.strip():
        raise MindMapParseError("A document summary is required before creating a mind map.")

    if status_callback is not None:
        status_callback("Building mind map structure with Gemini...")

    prompt = _build_mindmap_prompt(summary_markdown, document_title)
    try:
        raw_output = llm_client.generate(prompt, status_callback=status_callback)
    except TypeError:
        raw_output = llm_client.generate(prompt)

    return parse_and_repair_mindmap(raw_output)


def _wrap_dot_label(title: str, width: int = 20) -> str:
    """Wrap a label onto 2-3 readable lines and escape DOT special characters."""
    lines = textwrap.wrap(title, width=width, break_long_words=False) or [title]
    escaped = [
        line.replace("\\", "\\\\").replace('"', '\\"')
        for line in lines[:3]
    ]
    return "\\n".join(escaped)


def mindmap_to_dot(tree: MindMapNode, layout: DiagramLayout = "mindmap") -> str:
    """Convert a `MindMapNode` tree into a styled Graphviz DOT string."""
    rankdir = "LR" if layout == "mindmap" else "TB"
    lines = [
        "digraph MindMap {",
        f'  graph [rankdir={rankdir}, nodesep=0.45, ranksep=0.75, pad="0.25", bgcolor="transparent", splines=true];',
        '  node [shape=box, style="rounded,filled", fontname="Helvetica,Arial,sans-serif", margin="0.18,0.12"];',
        '  edge [color="#64748b", penwidth=1.4, arrowsize=0.75];',
    ]

    counter = 0

    def visit(node: MindMapNode, level: int, parent_id: str | None) -> None:
        nonlocal counter
        node_id = f"n{counter}"
        counter += 1
        style = _LEVEL_STYLES[min(level, len(_LEVEL_STYLES) - 1)]
        wrap_width = 24 if level == 0 else 20
        label = _wrap_dot_label(node.title, width=wrap_width)

        lines.append(
            f'  {node_id} [label="{label}", fillcolor="{style["fillcolor"]}", '
            f'fontcolor="{style["fontcolor"]}", color="{style["color"]}", '
            f'fontsize={style["fontsize"]}, penwidth={style["penwidth"]}];'
        )
        if parent_id is not None:
            lines.append(f"  {parent_id} -> {node_id};")

        for child in node.children:
            visit(child, level + 1, node_id)

    visit(tree, 0, None)
    lines.append("}")
    return "\n".join(lines)


def mindmap_to_markdown(tree: MindMapNode) -> str:
    """Render a `MindMapNode` tree as clean nested-bullet Markdown for text/export."""
    lines = [f"# {tree.title}", ""]

    def visit(node: MindMapNode, indent: int) -> None:
        prefix = "  " * indent
        text = f"**{node.title}**" if indent == 0 else node.title
        lines.append(f"{prefix}- {text}")
        for child in node.children:
            visit(child, indent + 1)

    for branch in tree.children:
        visit(branch, 0)

    return "\n".join(lines).strip() + "\n"
