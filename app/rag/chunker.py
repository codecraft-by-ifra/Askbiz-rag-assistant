"""Token-aware markdown chunker using tiktoken with boundary-preserving splitting."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import tiktoken
from pydantic import BaseModel, Field

DEFAULT_ENCODING_NAME = "cl100k_base"

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


class ChunkRecord(BaseModel):
    """Structured document chunk ready for embedding and DB persistence."""

    source_file: str
    chunk_index: int
    content: str
    token_count: int
    metadata: dict[str, Any] = Field(default_factory=dict)


@dataclass
class _MarkdownUnit:
    """Internal atomic text block carrying section provenance and separator style."""

    text: str
    section: str
    heading_path: str
    joiner: str = "\n\n"


@lru_cache(maxsize=4)
def get_tokenizer(encoding_name: str = DEFAULT_ENCODING_NAME) -> tiktoken.Encoding:
    """Return a cached tiktoken encoding."""
    return tiktoken.get_encoding(encoding_name)


def count_tokens(text: str, encoding_name: str = DEFAULT_ENCODING_NAME) -> int:
    """Count BPE tokens for a text string."""
    if not text:
        return 0
    return len(get_tokenizer(encoding_name).encode(text))


def _join_units(units: list[_MarkdownUnit]) -> str:
    if not units:
        return ""
    parts = [units[0].text]
    for unit in units[1:]:
        parts.append(unit.joiner)
        parts.append(unit.text)
    return "".join(parts).strip()


def _split_markdown_blocks(markdown_text: str) -> list[_MarkdownUnit]:
    """Split markdown into paragraph/table/code blocks while keeping headings attached."""
    normalized = markdown_text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return []

    lines = normalized.split("\n")
    blocks: list[_MarkdownUnit] = []
    heading_stack: dict[int, str] = {}

    current_lines: list[str] = []
    pending_heading_lines: list[str] = []
    in_code_fence = False

    def _current_heading_info() -> tuple[str, str]:
        if not heading_stack:
            return "", ""
        ordered = [heading_stack[lvl] for lvl in sorted(heading_stack)]
        return ordered[-1], " > ".join(ordered)

    def _flush_block() -> None:
        nonlocal current_lines, pending_heading_lines
        combined_lines = [*pending_heading_lines, *current_lines]
        text = "\n".join(combined_lines).strip()
        if text:
            section, heading_path = _current_heading_info()
            blocks.append(
                _MarkdownUnit(
                    text=text,
                    section=section,
                    heading_path=heading_path,
                    joiner="\n\n",
                )
            )
        current_lines = []
        pending_heading_lines = []

    for line in lines:
        stripped = line.strip()

        if stripped.startswith("```"):
            in_code_fence = not in_code_fence
            current_lines.append(line)
            continue

        if in_code_fence:
            current_lines.append(line)
            continue

        heading_match = _HEADING_RE.match(line)
        if heading_match:
            if current_lines:
                _flush_block()
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            for existing_level in [lvl for lvl in heading_stack if lvl >= level]:
                del heading_stack[existing_level]
            heading_stack[level] = title
            pending_heading_lines.append(line.strip())
            continue

        if not stripped:
            if current_lines:
                _flush_block()
            continue

        current_lines.append(line)

    if current_lines or pending_heading_lines:
        _flush_block()

    return blocks


def _slice_by_tokens(
    text: str,
    max_tokens: int,
    overlap_tokens: int,
    encoding: tiktoken.Encoding,
    section: str,
    heading_path: str,
) -> list[_MarkdownUnit]:
    """Fallback exact token slicer when a single line/sentence exceeds max_tokens."""
    tokens = encoding.encode(text)
    if len(tokens) <= max_tokens:
        return [
            _MarkdownUnit(
                text=text,
                section=section,
                heading_path=heading_path,
                joiner=" ",
            )
        ]

    step = max(1, max_tokens - overlap_tokens)
    sliced_units: list[_MarkdownUnit] = []
    for start in range(0, len(tokens), step):
        window = tokens[start : start + max_tokens]
        piece = encoding.decode(window).strip()
        if piece:
            sliced_units.append(
                _MarkdownUnit(
                    text=piece,
                    section=section,
                    heading_path=heading_path,
                    joiner=" ",
                )
            )
        if start + max_tokens >= len(tokens):
            break
    return sliced_units


def _pack_segments(
    segments: list[str],
    sep: str,
    max_tokens: int,
    encoding: tiktoken.Encoding,
    section: str,
    heading_path: str,
) -> list[_MarkdownUnit]:
    """Greedily pack finer segments (lines or sentences) up to max_tokens."""
    packed: list[_MarkdownUnit] = []
    buf: list[str] = []

    for seg in segments:
        candidate = f"{sep.join(buf)}{sep}{seg}" if buf else seg
        if buf and len(encoding.encode(candidate)) > max_tokens:
            packed.append(
                _MarkdownUnit(
                    text=sep.join(buf).strip(),
                    section=section,
                    heading_path=heading_path,
                    joiner=sep,
                )
            )
            buf = [seg]
        else:
            buf.append(seg)

    if buf:
        packed.append(
            _MarkdownUnit(
                text=sep.join(buf).strip(),
                section=section,
                heading_path=heading_path,
                joiner=sep,
            )
        )
    return packed


def _split_oversized_unit(
    unit: _MarkdownUnit,
    max_tokens: int,
    overlap_tokens: int,
    encoding: tiktoken.Encoding,
) -> list[_MarkdownUnit]:
    """Split a block exceeding max_tokens on lines, then sentences, then raw tokens."""
    if len(encoding.encode(unit.text)) <= max_tokens:
        return [unit]

    # 1. Try line boundaries (preserves markdown list items and table rows)
    lines = [ln for ln in unit.text.split("\n") if ln.strip()]
    if len(lines) > 1:
        line_units = _pack_segments(
            lines, "\n", max_tokens, encoding, unit.section, unit.heading_path
        )
    else:
        line_units = [unit]

    # 2. Split any line still exceeding max_tokens by sentences, then by raw tokens
    final_units: list[_MarkdownUnit] = []
    for lu in line_units:
        if len(encoding.encode(lu.text)) <= max_tokens:
            final_units.append(lu)
            continue

        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(lu.text) if s.strip()]
        if len(sentences) > 1:
            sent_units = _pack_segments(
                sentences, " ", max_tokens, encoding, lu.section, lu.heading_path
            )
            for su in sent_units:
                if len(encoding.encode(su.text)) <= max_tokens:
                    final_units.append(su)
                else:
                    final_units.extend(
                        _slice_by_tokens(
                            su.text,
                            max_tokens,
                            overlap_tokens,
                            encoding,
                            su.section,
                            su.heading_path,
                        )
                    )
        else:
            final_units.extend(
                _slice_by_tokens(
                    lu.text,
                    max_tokens,
                    overlap_tokens,
                    encoding,
                    lu.section,
                    lu.heading_path,
                )
            )

    return final_units


def _build_overlap_units(
    previous_units: list[_MarkdownUnit],
    next_unit: _MarkdownUnit,
    chunk_size_tokens: int,
    chunk_overlap_tokens: int,
    encoding: tiktoken.Encoding,
) -> list[_MarkdownUnit]:
    """Select trailing context up to chunk_overlap_tokens that fits with next_unit."""
    if chunk_overlap_tokens <= 0 or not previous_units:
        return []

    selected: list[_MarkdownUnit] = []
    for prev in reversed(previous_units):
        candidate_overlap = [prev, *selected]
        overlap_text = _join_units(candidate_overlap)
        if len(encoding.encode(overlap_text)) > chunk_overlap_tokens:
            break
        combined_with_next = _join_units([*candidate_overlap, next_unit])
        if len(encoding.encode(combined_with_next)) > chunk_size_tokens:
            break
        selected = candidate_overlap

    if selected:
        return selected

    # Fallback: last unit alone exceeded chunk_overlap_tokens; slice its trailing tokens
    last = previous_units[-1]
    last_tokens = encoding.encode(last.text)
    if len(last_tokens) <= chunk_overlap_tokens:
        return []

    tail_tokens = last_tokens[-chunk_overlap_tokens:]
    tail_text = encoding.decode(tail_tokens).strip()
    if not tail_text:
        return []

    tail_unit = _MarkdownUnit(
        text=tail_text,
        section=last.section,
        heading_path=last.heading_path,
        joiner="\n\n",
    )
    if len(encoding.encode(_join_units([tail_unit, next_unit]))) <= chunk_size_tokens:
        return [tail_unit]
    return []


def chunk_markdown(
    text: str,
    *,
    source_file: str,
    chunk_size_tokens: int = 500,
    chunk_overlap_tokens: int = 80,
    encoding_name: str = DEFAULT_ENCODING_NAME,
    extra_metadata: dict[str, Any] | None = None,
) -> list[ChunkRecord]:
    """Split markdown text into token-bounded, overlapping ChunkRecords."""
    if chunk_size_tokens <= 0:
        raise ValueError("chunk_size_tokens must be > 0.")
    if chunk_overlap_tokens < 0:
        raise ValueError("chunk_overlap_tokens must be >= 0.")
    if chunk_overlap_tokens >= chunk_size_tokens:
        raise ValueError("chunk_overlap_tokens must be strictly less than chunk_size_tokens.")

    blocks = _split_markdown_blocks(text)
    if not blocks:
        return []

    encoding = get_tokenizer(encoding_name)
    units: list[_MarkdownUnit] = []
    for block in blocks:
        units.extend(
            _split_oversized_unit(
                block,
                max_tokens=chunk_size_tokens,
                overlap_tokens=chunk_overlap_tokens,
                encoding=encoding,
            )
        )

    packed_chunks: list[list[_MarkdownUnit]] = []
    current_units: list[_MarkdownUnit] = []

    for unit in units:
        candidate = _join_units([*current_units, unit])
        if current_units and len(encoding.encode(candidate)) > chunk_size_tokens:
            packed_chunks.append(current_units)
            current_units = _build_overlap_units(
                current_units,
                unit,
                chunk_size_tokens=chunk_size_tokens,
                chunk_overlap_tokens=chunk_overlap_tokens,
                encoding=encoding,
            )
        current_units.append(unit)

    if current_units:
        packed_chunks.append(current_units)

    results: list[ChunkRecord] = []
    base_meta = dict(extra_metadata or {})

    for idx, chunk_units in enumerate(packed_chunks):
        content = _join_units(chunk_units)
        if not content:
            continue
        token_count = len(encoding.encode(content))

        sections = [u.section for u in chunk_units if u.section]
        heading_paths = [u.heading_path for u in chunk_units if u.heading_path]
        chunk_meta = {
            **base_meta,
            "source_file": source_file,
            "section": sections[-1] if sections else "",
            "heading_path": heading_paths[-1] if heading_paths else "",
            "char_count": len(content),
        }
        results.append(
            ChunkRecord(
                source_file=source_file,
                chunk_index=idx,
                content=content,
                token_count=token_count,
                metadata=chunk_meta,
            )
        )

    return results
