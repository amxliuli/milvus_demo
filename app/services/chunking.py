"""
文件说明：面向 RAG 的文本切分工具（按段落/句子边界贪心合并，支持重叠窗口）。
时间：2026-12-31
作者：amx
版本：0.1.0

为什么需要切分：
1. Embedding 模型与 Milvus VARCHAR 字段都有长度上限，长文档必须切块；
2. 检索的最小单位是 chunk，块太大主题被稀释、召回不准，块太小上下文不完整；
3. 相邻块保留 overlap，可以缓解“答案刚好被切在边界上”的问题。
"""

from __future__ import annotations

import re

# 在中文/英文句末标点后切分；英文句号要求后面跟空白，避免切分 3.14 这类小数
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?；;])|(?<=\.)\s+")
_PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n")


def _normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    paragraphs = []
    for raw in _PARAGRAPH_SPLIT_RE.split(text):
        # 段落内换行折叠为空格，段落之间用空行保留边界
        paragraph = re.sub(r"[ \t]*\n[ \t]*", " ", raw.strip())
        paragraph = re.sub(r"[ \t]+", " ", paragraph).strip()
        if paragraph:
            paragraphs.append(paragraph)
    return "\n\n".join(paragraphs)


def _split_paragraph(paragraph: str, chunk_size: int) -> list[str]:
    """把段落拆成不超过 chunk_size 的句子级原子片段；超长句直接硬切。"""
    sentences = [part.strip() for part in _SENTENCE_SPLIT_RE.split(paragraph) if part and part.strip()]
    if not sentences:
        return [paragraph]

    atoms: list[str] = []
    for sentence in sentences:
        if len(sentence) <= chunk_size:
            atoms.append(sentence)
        else:
            atoms.extend(sentence[i : i + chunk_size] for i in range(0, len(sentence), chunk_size))
    return atoms


def split_text(text: str, chunk_size: int = 500, chunk_overlap: int = 80) -> list[str]:
    """
    将长文本切分为多个 chunk。

    参数：
        text: 原始文本，支持中文、英文与混排。
        chunk_size: 单个 chunk 的最大字符数（按字符计，中文友好）。
        chunk_overlap: 相邻 chunk 之间重叠的最大字符数，必须小于 chunk_size。

    返回：
        非空 chunk 列表；空白输入返回 []。
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap 必须满足 0 <= chunk_overlap < chunk_size")

    normalized = _normalize_text(text)
    if not normalized:
        return []

    atoms: list[str] = []
    for paragraph in normalized.split("\n\n"):
        atoms.extend(_split_paragraph(paragraph, chunk_size))

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for atom in atoms:
        extra = len(atom) + (1 if current else 0)  # 原子间用 "\n" 连接，占 1 个字符
        if current and current_len + extra > chunk_size:
            chunks.append("\n".join(current))

            # 从当前 chunk 尾部挑选不超过 chunk_overlap 的完整句子作为下一块的前缀
            overlap_atoms: list[str] = []
            overlap_len = 0
            for previous in reversed(current):
                previous_extra = len(previous) + (1 if overlap_atoms else 0)
                if overlap_len + previous_extra > chunk_overlap:
                    break
                overlap_atoms.insert(0, previous)
                overlap_len += previous_extra

            # 重叠部分 + 新原子不能超过 chunk_size，否则放弃重叠，保证块长度上限
            if overlap_atoms and overlap_len + 1 + len(atom) > chunk_size:
                overlap_atoms = []
                overlap_len = 0

            current = overlap_atoms
            current_len = overlap_len

        if current:
            current_len += len(atom) + 1
        else:
            current_len = len(atom)
        current.append(atom)

    if current:
        chunks.append("\n".join(current))

    return chunks
