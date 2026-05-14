from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, List, Optional

from ddgs import DDGS
import trafilatura
from langchain_text_splitters import RecursiveCharacterTextSplitter
from nltk.tokenize import sent_tokenize

logger = logging.getLogger(__name__)


@dataclass
class EvidenceResult:
    evidence: str
    sources: List[str]


def _ensure_nltk() -> None:
    import nltk

    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt", quiet=True)


def search_web(claim: str, max_results: int = 3) -> List[dict]:
    with DDGS() as ddgs:
        results = list(ddgs.text(claim, max_results=max_results))
    return results


def fetch_article(url: str) -> Optional[str]:
    downloaded = trafilatura.fetch_url(url)
    if not downloaded:
        return None
    return trafilatura.extract(downloaded)


def clean_text(text: Optional[str]) -> Optional[str]:
    if not text:
        return None
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\[[0-9]+\]", "", text)
    return text.strip()


def filter_sentences(text: str) -> str:
    _ensure_nltk()
    sentences = sent_tokenize(text)
    good = []
    blacklist = ["subscribe", "advertisement", "cookie", "javascript", "browser"]
    for sentence in sentences:
        if len(sentence.split()) < 6:
            continue
        if any(word in sentence.lower() for word in blacklist):
            continue
        good.append(sentence)
    return " ".join(good)


def chunk_text(text: str, chunk_size: int = 600, chunk_overlap: int = 150) -> List[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_text(text)


def _simple_overlap_score(claim: str, chunk: str) -> int:
    claim_tokens = set(re.findall(r"\w+", claim.lower()))
    chunk_tokens = set(re.findall(r"\w+", chunk.lower()))
    return len(claim_tokens & chunk_tokens)


def select_best_chunks(claim: str, chunks: List[str], top_k: int = 3) -> str:
    if not chunks:
        return ""

    try:
        from sentence_transformers import CrossEncoder

        reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", max_length=512)
        scores = reranker.predict([(claim, chunk) for chunk in chunks])
        ranked_chunks = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)
        best_texts = [chunk for chunk, _score in ranked_chunks[:top_k]]
        return " ".join(best_texts)
    except Exception as exc:  # pragma: no cover - optional dependency
        logger.warning("Reranker unavailable, fallback to overlap scoring: %s", exc)
        ranked_chunks = sorted(chunks, key=lambda c: _simple_overlap_score(claim, c), reverse=True)
        return " ".join(ranked_chunks[:top_k])


def retrieve_evidence(
    claim: str,
    max_results: int = 3,
    progress_cb: Optional[Callable[[str, Optional[str]], None]] = None,
) -> EvidenceResult:
    if progress_cb:
        progress_cb("searching", claim)
    logger.info("Searching for claim: %s", claim)
    search_results = search_web(claim, max_results=max_results)
    all_chunks: List[str] = []
    sources: List[str] = []

    for result in search_results:
        url = result.get("href")
        if not url:
            continue

        if progress_cb:
            progress_cb("fetching", url)

        raw_text = fetch_article(url)
        clean = clean_text(raw_text)
        if not clean:
            continue

        if progress_cb:
            progress_cb("cleaning", url)

        filtered_text = filter_sentences(clean)
        if progress_cb:
            progress_cb("chunking", url)
        chunks = chunk_text(filtered_text)
        if chunks:
            all_chunks.extend(chunks)
            sources.append(url)
        time.sleep(0.2)

    if not all_chunks:
        return EvidenceResult(evidence="Không tìm thấy bằng chứng liên quan", sources=sources)

    if progress_cb:
        progress_cb("reranking", None)
    final_evidence = select_best_chunks(claim, all_chunks, top_k=3)
    if progress_cb:
        progress_cb("done", None)
    return EvidenceResult(evidence=final_evidence, sources=sources)
