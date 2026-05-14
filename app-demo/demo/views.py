from __future__ import annotations

import json
import logging
import queue
import threading
from typing import Any, Dict, Optional

from django.http import HttpRequest, HttpResponse, JsonResponse, StreamingHttpResponse
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt

from .services.llama_inference import stream_verify_claim, verify_claim
from .services.search_pipeline import retrieve_evidence

logger = logging.getLogger(__name__)


def index(request: HttpRequest) -> HttpResponse:
    context: Dict[str, Any] = {}
    if request.method == "POST":
        claim = request.POST.get("claim", "").strip()
        context["claim"] = claim
        if claim:
            evidence_result = retrieve_evidence(claim)
            context["evidence"] = evidence_result.evidence
            context["sources"] = evidence_result.sources
            context["answer"] = verify_claim(claim, evidence_result.evidence)
        else:
            context["error"] = "Vui lòng nhập claim trước khi gửi."
    return render(request, "demo/index.html", context)


@csrf_exempt
def verify_api(request: HttpRequest) -> JsonResponse:
    if request.method != "POST":
        return JsonResponse({"error": "Only POST is supported."}, status=405)

    try:
        payload = json.loads(request.body.decode("utf-8"))
    except json.JSONDecodeError:
        return JsonResponse({"error": "Invalid JSON payload."}, status=400)

    claim = str(payload.get("claim", "")).strip()
    if not claim:
        return JsonResponse({"error": "Claim is required."}, status=400)
    
    evidence_result = retrieve_evidence(claim)
    answer = verify_claim(claim, evidence_result.evidence)

    return JsonResponse(
        {
            "claim": claim,
            "evidence": evidence_result.evidence,
            "sources": evidence_result.sources,
            "answer": answer,
        }
    )


@csrf_exempt
def verify_stream(request: HttpRequest) -> HttpResponse:
    if request.method != "POST":
        return JsonResponse({"error": "Only POST is supported."}, status=405)

    try:
        payload = json.loads(request.body.decode("utf-8"))
    except json.JSONDecodeError:
        return JsonResponse({"error": "Invalid JSON payload."}, status=400)

    claim = str(payload.get("claim", "")).strip()
    if not claim:
        return JsonResponse({"error": "Claim is required."}, status=400)

    def event_stream():
        def emit(obj: Dict[str, Any]) -> str:
            return json.dumps(obj, ensure_ascii=False) + "\n"

        progress_queue: queue.Queue[Dict[str, Any]] = queue.Queue()
        evidence_box: Dict[str, Any] = {}

        def progress_cb(step: str, detail: Optional[str]) -> None:
            label = step
            if detail:
                label = f"{step}: {detail}"
            progress_queue.put({"type": "step", "message": label})

        def run_retrieve() -> None:
            evidence_box["result"] = retrieve_evidence(claim, progress_cb=progress_cb)

        yield emit({"type": "step", "message": "starting"})
        worker = threading.Thread(target=run_retrieve)
        worker.start()

        while worker.is_alive() or not progress_queue.empty():
            try:
                item = progress_queue.get(timeout=0.1)
                yield emit(item)
            except queue.Empty:
                continue

        worker.join()
        evidence_result = evidence_box.get("result")
        if not evidence_result:
            yield emit({"type": "error", "message": "No evidence found."})
            return

        yield emit(
            {
                "type": "evidence",
                "evidence": evidence_result.evidence,
                "sources": evidence_result.sources,
            }
        )

        yield emit({"type": "step", "message": "generating"})
        answer_tokens: list[str] = []
        for token in stream_verify_claim(claim, evidence_result.evidence):
            answer_tokens.append(token)
            yield emit({"type": "token", "text": token})

        yield emit({"type": "done", "answer": "".join(answer_tokens)})

    return StreamingHttpResponse(event_stream(), content_type="application/x-ndjson")
