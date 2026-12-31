"""
文件说明：文本切分工具单元测试。
时间：2026-12-31
作者：amx
版本：0.1.0
"""

from __future__ import annotations

import pytest

from app.services.chunking import split_text


def test_split_text_empty_or_whitespace_returns_empty_list() -> None:
    assert split_text("") == []
    assert split_text("   \n\n\t  ") == []


def test_split_text_short_text_is_kept_as_single_chunk() -> None:
    text = "Milvus 是一个向量数据库。"
    assert split_text(text, chunk_size=100, chunk_overlap=10) == [text]


def test_split_text_respects_chunk_size_and_overlap() -> None:
    # 每个句子 20 个字符（19 个汉字 + 1 个句号）；chunk_size=50、overlap=20 时：
    # 第一块 = 甲 + 乙（41 字符）；第二块以乙重叠开头 + 丙（41 字符）；第三块以丙重叠开头 + 丁
    sentences = [f"{char * 19}。" for char in ["甲", "乙", "丙", "丁"]]
    text = "".join(sentences)

    chunks = split_text(text, chunk_size=50, chunk_overlap=20)

    assert len(chunks) == 3
    assert all(len(chunk) <= 50 for chunk in chunks)
    assert chunks[0] == f"{sentences[0]}\n{sentences[1]}"
    assert chunks[1] == f"{sentences[1]}\n{sentences[2]}"
    assert chunks[2] == f"{sentences[2]}\n{sentences[3]}"


def test_split_text_hard_splits_overlong_sentence_without_losing_text() -> None:
    text = "A" * 250
    chunks = split_text(text, chunk_size=100, chunk_overlap=10)
    assert [len(chunk) for chunk in chunks] == [100, 100, 50]
    assert "".join(chunks) == text


def test_split_text_merges_short_paragraphs_and_sentences() -> None:
    text = "第一段第一句。第一段第二句。\n\n第二段只有一句。\n\n第三段。"
    chunks = split_text(text, chunk_size=100, chunk_overlap=20)
    assert len(chunks) == 1
    assert "第一段第一句。" in chunks[0]
    assert "第三段。" in chunks[0]


def test_split_text_normalizes_line_endings() -> None:
    text = "第一段。\r\n\r\n第二段。\r\n"
    chunks = split_text(text, chunk_size=100, chunk_overlap=10)
    assert chunks == ["第一段。\n第二段。"]


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [(0, 0), (-1, 0), (100, -1), (100, 100), (100, 120)],
)
def test_split_text_rejects_invalid_arguments(chunk_size: int, chunk_overlap: int) -> None:
    with pytest.raises(ValueError):
        split_text("一些文本", chunk_size=chunk_size, chunk_overlap=chunk_overlap)
