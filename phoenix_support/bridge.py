import hashlib
import json
import time
from datetime import datetime, timezone
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from urllib.parse import quote, urlencode


HOST = "127.0.0.1"
PORT = 6006
PROJECT = "support-agent"
SPAN_KINDS = {"turn": "CHAIN", "memory": "RETRIEVER", "tool": "TOOL", "llm": "LLM"}
MODEL_METRICS = {
    "prompt_eval_count": "llm.token_count.prompt",
    "eval_count": "llm.token_count.completion",
    "load_duration": "ollama.load_duration_ns",
    "prompt_eval_duration": "ollama.prompt_eval_duration_ns",
    "eval_duration": "ollama.eval_duration_ns",
    "done": "ollama.done",
    "done_reason": "ollama.done_reason",
}


class PhoenixError(RuntimeError):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


def timestamp(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat()


def span_identifier(journal_id):
    return hashlib.sha256(journal_id.encode("utf-8")).hexdigest()[:16]


def add_llm_metrics(attributes, event):
    response = event.get("response", {})
    for field, name in MODEL_METRICS.items():
        value = response.get(field)
        if value is not None:
            attributes[name] = value
    prompt = response.get("prompt_eval_count")
    completion = response.get("eval_count")
    if type(prompt) is int and type(completion) is int:
        attributes["llm.token_count.total"] = prompt + completion
    wall_time = event.get("wall_seconds")
    if wall_time is not None:
        attributes["support.llm.wall_seconds"] = wall_time


def spans_for_turn(events):
    root = events[0]
    turn_id = root["turn_id"]
    attributes = {root["span_id"]: {"support.turn_id": turn_id, "support.session_id": root["trace_id"]}}
    started = {}
    active_roles = {}
    completed = []
    for event in events:
        name = event["event"]
        if name == "span_start":
            span_id = event["span_id"]
            started[span_id] = event
            if event["kind"] == "llm":
                active_roles[event["name"]] = span_id
                attributes[span_id] = {"llm.model_name": event["model"], "llm.provider": "ollama"}
                if event.get("prompt_version"):
                    attributes[span_id]["support.prompt_version"] = event["prompt_version"]
        elif name == "llm_result" and event["role"] in active_roles:
            add_llm_metrics(attributes[active_roles[event["role"]]], event)
        elif name == "route":
            attributes[root["span_id"]]["support.category"] = event["category"]
        elif name == "turn_end":
            attributes[root["span_id"]]["support.outcome"] = event["outcome"]
        elif name == "span_end" and event["span_id"] in started:
            start = started.pop(event["span_id"])
            completed.append((start, event))
            if start["kind"] == "llm":
                active_roles.pop(start["name"], None)

    spans = []
    for start, end in sorted(completed, key=lambda pair: pair[0]["timestamp"]):
        parent = start.get("parent_span_id")
        begin = start["timestamp"]
        spans.append({
            "name": start["name"],
            "context": {"trace_id": turn_id, "span_id": span_identifier(start["span_id"])},
            "parent_id": span_identifier(parent) if parent else None,
            "span_kind": SPAN_KINDS[start["kind"]],
            "start_time": timestamp(begin),
            "end_time": timestamp(max(begin, end["timestamp"])),
            "status_code": "ERROR" if end["status"] == "error" else "OK",
            "attributes": attributes.get(start["span_id"], {}),
        })
    return spans


def read_traces(path, offset=0):
    active = {}
    with Path(path).open("rb") as journal:
        journal.seek(offset)
        for line in journal:
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except ValueError:
                if not line.endswith(b"\n"):
                    break
                raise
            turn_id = event.get("turn_id")
            if not turn_id:
                continue
            root = event.get("kind") == "turn"
            if root and event["event"] == "span_start":
                active[turn_id] = []
            if turn_id not in active:
                continue
            active[turn_id].append(event)
            if root and event["event"] == "span_end":
                yield spans_for_turn(active.pop(turn_id))


class PhoenixClient:
    def __init__(self, project=PROJECT, port=PORT):
        self.port = port
        self.project = project
        self.project_path = "/v1/projects/" + quote(project, safe="")
        self.spans_path = self.project_path + "/spans"
        self.project_ready = False

    def request(self, method, path, data=None, missing_ok=False):
        connection = HTTPConnection(HOST, self.port, timeout=2)
        try:
            body = json.dumps(data, ensure_ascii=False, allow_nan=False).encode() if data is not None else None
            connection.request(method, path, body=body, headers={"Content-Type": "application/json"})
            response = connection.getresponse()
            content = response.read()
        except (OSError, HTTPException) as exc:
            raise PhoenixError(f"Phoenix на {HOST}:{self.port} недоступен: {exc}") from exc
        finally:
            connection.close()
        if response.status == 404 and missing_ok:
            return None
        if not 200 <= response.status < 300:
            detail = content[:400].decode("utf-8", errors="replace").strip()
            raise PhoenixError(f"Phoenix HTTP {response.status} ({method} {path}): {detail}", response.status)
        try:
            result = json.loads(content)
        except ValueError as exc:
            raise PhoenixError("Phoenix вернул ответ в неожиданном формате.") from exc
        if not isinstance(result, dict):
            raise PhoenixError("Phoenix вернул ответ в неожиданном формате.")
        return result

    def ensure_project(self):
        if self.project_ready:
            return
        if self.request("GET", self.project_path, missing_ok=True) is None:
            try:
                self.request("POST", "/v1/projects", {"name": self.project})
            except PhoenixError as exc:
                # Another process may have created the project in the meantime.
                if exc.status not in {400, 409, 422} or self.request(
                    "GET", self.project_path, missing_ok=True
                ) is None:
                    raise
        self.project_ready = True

    def list_spans(self, trace_id):
        query = urlencode({"trace_id": trace_id, "limit": 100})
        return self.request("GET", f"{self.spans_path}?{query}")["data"]

    def publish(self, spans):
        self.ensure_project()
        trace_id = spans[0]["context"]["trace_id"]
        existing = {span["context"]["span_id"] for span in self.list_spans(trace_id)}
        missing = [span for span in spans if span["context"]["span_id"] not in existing]
        if missing:
            try:
                response = self.request("POST", self.spans_path, {"data": missing})
            except PhoenixError as exc:
                if exc.status not in {400, 409, 422}:
                    raise
                # Recover only if the same spans are already present after a concurrent import.
                stored = {span["context"]["span_id"] for span in self.list_spans(trace_id)}
                if not all(span["context"]["span_id"] in stored for span in missing):
                    raise
            else:
                if response.get("total_queued") != len(missing):
                    raise PhoenixError(f"Phoenix принял не все спаны трассы {trace_id}.")
        return trace_id

    def wait_for_spans(self, spans, timeout=15):
        trace_id = spans[0]["context"]["trace_id"]
        expected = {span["context"]["span_id"] for span in spans}
        deadline = time.monotonic() + timeout
        while True:
            stored = self.list_spans(trace_id)
            if expected.issubset(span["context"]["span_id"] for span in stored):
                return stored
            if time.monotonic() >= deadline:
                raise PhoenixError(f"Трасса {trace_id} не появилась в Phoenix за {timeout} с.")
            time.sleep(0.25)
