"""Unit tests for mind map JSON repair, tree caps, Graphviz DOT, and Markdown export."""

import json

import pytest

from src.mindmap import (
    MindMapNode,
    MindMapParseError,
    generate_mindmap,
    mindmap_to_dot,
    mindmap_to_markdown,
    parse_and_repair_mindmap,
)


class FakeMindMapLLM:
    """Fake LLM returning a scripted JSON response and capturing prompts."""

    def __init__(self, response: str) -> None:
        self._response = response
        self.prompts: list[str] = []

    def generate(self, prompt: str, status_callback=None) -> str:
        self.prompts.append(prompt)
        return self._response


def _count_nodes(node: MindMapNode) -> int:
    return 1 + sum(_count_nodes(child) for child in node.children)


def _max_depth(node: MindMapNode) -> int:
    if not node.children:
        return 1
    return 1 + max(_max_depth(child) for child in node.children)


def test_parse_and_repair_handles_fences_prose_and_bad_children() -> None:
    raw = (
        "Here is your tree:\n```json\n"
        + json.dumps(
            {
                "title": "Solar System Overview",
                "children": [
                    {"title": "Mars", "children": [{"title": "Red dust"}, None, {"title": ""}]},
                    "Jupiter",
                    12345,
                    {"title": "   "},
                ],
            }
        )
        + "\n```"
    )
    tree = parse_and_repair_mindmap(raw)

    assert tree.title == "Solar System Overview"
    assert [c.title for c in tree.children] == ["Mars", "Jupiter"]
    assert [c.title for c in tree.children[0].children] == ["Red dust"]


def test_parse_and_repair_raises_on_unusable_or_branchless_output() -> None:
    with pytest.raises(MindMapParseError, match="valid mind map JSON"):
        parse_and_repair_mindmap("Sorry, I cannot produce JSON right now.")

    with pytest.raises(MindMapParseError, match="no branches"):
        parse_and_repair_mindmap(json.dumps({"title": "Only Root", "children": []}))


def test_caps_enforced_for_depth_branches_nodes_and_label_words() -> None:
    # Build an oversized tree: 8 branches x 6 leaves x depth 4 with 12-word labels.
    long_title = "one two three four five six seven eight nine ten eleven twelve"
    oversized = {
        "title": long_title,
        "children": [
            {
                "title": f"Branch {b} {long_title}",
                "children": [
                    {
                        "title": f"Leaf {b}_{l}",
                        "children": [{"title": "Level 4 should be dropped", "children": []}],
                    }
                    for l in range(1, 7)
                ],
            }
            for b in range(1, 9)
        ],
    }

    tree = parse_and_repair_mindmap(json.dumps(oversized))

    assert len(tree.title.split()) == 8
    assert len(tree.children) <= 6
    assert _max_depth(tree) <= 3
    assert _count_nodes(tree) <= 25


def test_mindmap_to_dot_supports_lr_and_tb_layouts_with_teal_palette() -> None:
    tree = MindMapNode(
        title='Space "Exploration" Guide',
        children=[
            MindMapNode(
                title="Voyager Probes Launched In 1977 To Outer Planets",
                children=[MindMapNode(title="Golden Record")],
            )
        ],
    )

    dot_lr = mindmap_to_dot(tree, layout="mindmap")
    dot_tb = mindmap_to_dot(tree, layout="flowchart")

    assert "rankdir=LR" in dot_lr
    assert "rankdir=TB" in dot_tb
    assert 'style="rounded,filled"' in dot_lr
    assert "#0f766e" in dot_lr
    assert "#99f6e4" in dot_lr
    assert "#f0fdfa" in dot_lr
    assert '\\"Exploration\\"' in dot_lr
    assert "\\n" in dot_lr


def test_mindmap_to_markdown_exports_nested_bullets() -> None:
    tree = MindMapNode(
        title="Doc Topic",
        children=[
            MindMapNode("Branch A", [MindMapNode("Leaf A1"), MindMapNode("Leaf A2")]),
            MindMapNode("Branch B"),
        ],
    )
    md = mindmap_to_markdown(tree)

    assert md.startswith("# Doc Topic\n")
    assert "- **Branch A**" in md
    assert "  - Leaf A1" in md
    assert "- **Branch B**" in md


def test_generate_mindmap_makes_single_call_from_summary() -> None:
    fake_llm = FakeMindMapLLM(
        json.dumps(
            {
                "title": "Exoplanets",
                "children": [{"title": "Transit Method", "children": [{"title": "Starlight dip"}]}],
            }
        )
    )
    tree = generate_mindmap("## Summary\n- Transit method measures starlight dips.", "exo.docx", fake_llm)

    assert len(fake_llm.prompts) == 1
    assert "Transit method measures starlight dips." in fake_llm.prompts[0]
    assert tree.title == "Exoplanets"
