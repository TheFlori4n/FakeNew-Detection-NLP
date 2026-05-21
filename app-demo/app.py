import json
import os
import re
import threading

from flask import Flask, Response, render_template, request, stream_with_context
import nltk
from ddgs import DDGS
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from nltk.tokenize import sent_tokenize
from peft import PeftModel
from sentence_transformers import SentenceTransformer, util
import torch
import trafilatura
from transformers import TextIteratorStreamer
from unsloth import FastLanguageModel

load_dotenv()

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

app = Flask(__name__)

device = "cuda" if torch.cuda.is_available() else "cpu"

MAX_CHARS = 3000
MAX_NEW_TOKENS = 256

_model = None
_tokenizer = None
_retriever = None
_model_lock = threading.Lock()
_retriever_lock = threading.Lock()
_pipeline_lock = threading.Lock()


def sse_event(event, data):
    payload = json.dumps(data, ensure_ascii=True)
    return f"event: {event}\ndata: {payload}\n\n"


def get_retriever():
    global _retriever
    if _retriever is None:
        with _retriever_lock:
            if _retriever is None:
                hf_token = os.getenv("HF_TOKEN")
                model_path = os.getenv("E5_BASE_PATH")
                if not model_path:
                    raise RuntimeError("E5_BASE_PATH is not set")
                _retriever = SentenceTransformer(model_path, token=hf_token, device=device)
    return _retriever


def load_llama_3b():
    model_path = os.getenv("LLAMA_3B_BASE_PATH")
    adapter_path = os.getenv("LLAMA_3B_ADAPTER_PATH")
    if not model_path:
        raise RuntimeError("LLAMA_3B_BASE_PATH is not set")
    if not adapter_path:
        raise RuntimeError("LLAMA_3B_ADAPTER_PATH is not set")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=torch.cuda.is_available(),
    )

    model = PeftModel.from_pretrained(model, adapter_path)
    FastLanguageModel.for_inference(model)

    return model, tokenizer


def get_model():
    global _model, _tokenizer
    if _model is None or _tokenizer is None:
        with _model_lock:
            if _model is None or _tokenizer is None:
                _model, _tokenizer = load_llama_3b()
    return _model, _tokenizer


def search(claim, max_results=3):
    with DDGS() as ddgs:
        results = list(ddgs.text(claim, max_results=max_results))
    return results


def get_rawcontext(url):
    downloaded = trafilatura.fetch_url(url)
    if not downloaded:
        return None
    text = trafilatura.extract(downloaded)
    return text


def process_rawcontext(context):
    if not context:
        return None
    context = re.sub(r"\s+", " ", context)
    context = re.sub(r"\[[0-9]+\]", "", context)
    return context.strip()


def filter_sentences(text):
    sentences = sent_tokenize(text)
    good = []
    blacklist = ["subscribe", "advertisement", "cookie", "javascript", "browser"]
    for s in sentences:
        if len(s.split()) < 6:
            continue
        if any(w in s.lower() for w in blacklist):
            continue
        good.append(s)
    return " ".join(good)


def chunking(text, chunk_size=600, chunk_overlap=150):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_text(text)


def get_best_chunks(claim, chunks, top_k=3):
    if not chunks:
        return ""

    retriever = get_retriever()
    query = "query: " + claim
    passages = ["passage: " + chunk for chunk in chunks]

    claim_emb = retriever.encode(query, convert_to_tensor=True, show_progress_bar=False)
    chunk_embs = retriever.encode(passages, convert_to_tensor=True, show_progress_bar=False)

    scores = util.cos_sim(claim_emb, chunk_embs)[0]
    top_results = scores.topk(k=min(top_k, len(chunks)))

    best_texts = [chunks[idx] for idx in top_results.indices]
    return " ".join(best_texts)


def build_prompt(claim, context):
    return (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n"
        "You are an excellent fact-checker. Based on the article content, "
        "classify the following claim into one of the labels: 'mixture', "
        "'unproven', 'false' or 'true', and provide a detailed explanation."
        "<|eot_id|><|start_header_id|>user<|end_header_id|>\n"
        f"Claim: {claim} Context: {context}"
        "<|eot_id|><|start_header_id|>assistant<|end_header_id|>"
    )


def stream_pipeline(claim, context=None):
    if not claim:
        yield sse_event("error", {"message": "Claim is required"})
        yield sse_event("done", {"ok": False})
        return

    with _pipeline_lock:
        try:
            provided_context = process_rawcontext(context) if context else ""
            if provided_context:
                yield sse_event("status", {"message": "Using provided context"})
                evidence = provided_context
            else:
                yield sse_event("status", {"message": "Searching the web..."})
                max_results = int(os.getenv("MAX_SEARCH_RESULTS", "5"))
                search_results = search(claim, max_results=max_results)
                yield sse_event(
                    "status",
                    {"message": f"Found {len(search_results)} results"},
                )

                all_chunks = []
                for idx, res in enumerate(search_results, start=1):
                    url = res.get("href")
                    if not url:
                        continue
                    yield sse_event(
                        "source",
                        {
                            "title": res.get("title") or url,
                            "url": url,
                        },
                    )
                    yield sse_event(
                        "status",
                        {
                            "message": f"Fetching source {idx}/{len(search_results)}",
                            "url": url,
                        },
                    )
                    raw_text = get_rawcontext(url)
                    clean_text = process_rawcontext(raw_text)
                    if clean_text:
                        filtered_text = filter_sentences(clean_text)
                        chunks = chunking(filtered_text)
                        all_chunks.extend(chunks)

                if not all_chunks:
                    yield sse_event(
                        "status",
                        {
                            "message": "No evidence found. Proceeding with empty context.",
                        },
                    )
                    evidence = "No evidence found."
                else:
                    yield sse_event("status", {"message": "Loading retriever..."})
                    yield sse_event(
                        "status",
                        {
                            "message": (
                                f"Selecting best chunks from {len(all_chunks)} candidates"
                            ),
                        },
                    )
                    evidence = get_best_chunks(claim, all_chunks, top_k=3)

            if len(evidence) > MAX_CHARS:
                evidence = evidence[:MAX_CHARS]

            yield sse_event("evidence", {"text": evidence})

            model, tokenizer = get_model()

            prompt = build_prompt(claim, evidence)
            inputs = tokenizer([prompt], return_tensors="pt").to(device)

            streamer = TextIteratorStreamer(
                tokenizer,
                skip_prompt=True,
                skip_special_tokens=True,
            )

            generation_kwargs = dict(
                **inputs,
                streamer=streamer,
                max_new_tokens=MAX_NEW_TOKENS,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
                temperature=0.1,
                top_p=0.9,
                do_sample=True,
            )

            yield sse_event("status", {"message": "Generating answer..."})

            thread = threading.Thread(target=model.generate, kwargs=generation_kwargs)
            thread.start()

            for new_text in streamer:
                if new_text:
                    yield sse_event("token", {"text": new_text})

            thread.join()
            yield sse_event("done", {"ok": True})
        except Exception as exc:
            yield sse_event("error", {"message": str(exc)})
            yield sse_event("done", {"ok": False})


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/stream")
def stream():
    claim = request.args.get("claim", "").strip()
    context = request.args.get("context", "").strip()
    headers = {
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
    }
    return Response(
        stream_with_context(stream_pipeline(claim, context)),
        headers=headers,
        mimetype="text/event-stream",
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, threaded=True, debug=False)
