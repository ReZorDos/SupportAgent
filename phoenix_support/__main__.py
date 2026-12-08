import argparse
import json
import os
import subprocess
import sys
import time
import uuid
from functools import partial
from pathlib import Path

from support_agent.settings import ROOT, runtime_directory
from support_agent.telemetry import Journal

from .bridge import HOST, PORT, PROJECT, PhoenixClient, PhoenixError, read_traces, timestamp


def serve():
    executable = Path(sys.executable).with_name("phoenix")
    if not executable.is_file():
        raise PhoenixError("Запусти serve через ~/phoenix-venv/bin/python после установки зависимостей.")
    directory = runtime_directory() / "phoenix"
    directory.mkdir(parents=True, exist_ok=True)
    env = {key: value for key, value in os.environ.items() if not key.startswith("PHOENIX_")}
    env.update(
        PHOENIX_HOST=HOST,
        PHOENIX_PORT=str(PORT),
        PHOENIX_WORKING_DIR=str(directory),
        PHOENIX_ALLOW_EXTERNAL_RESOURCES="false",
        PHOENIX_TELEMETRY_ENABLED="false",
    )
    print(f"Phoenix: http://{HOST}:{PORT}/  SQLite: {directory}", flush=True)
    os.execve(executable, [str(executable), "serve"], env)


def smoke():
    client = PhoenixClient(project="support-agent-smoke")
    now = time.time()
    span = {
        "name": "phoenix_smoke",
        "context": {"trace_id": uuid.uuid4().hex, "span_id": uuid.uuid4().hex[:16]},
        "parent_id": None,
        "span_kind": "CHAIN",
        "start_time": timestamp(now),
        "end_time": timestamp(now + 0.001),
        "status_code": "OK",
        "attributes": {"support.smoke": True},
    }
    client.publish([span])
    client.wait_for_spans([span])
    print("PASS Phoenix: тестовый спан принят и прочитан обратно.", flush=True)


def run_eval():
    command = [sys.executable, "-u", str(ROOT / "eval_suite.py"), "--case", "oversize_pdf"]
    completion = "Готово. Проверьте тексты ответов вручную:"
    report_path = None
    with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                          text=True, encoding="utf-8", errors="replace") as process:
        for line in process.stdout:
            print(line, end="", flush=True)
            if line.startswith(completion):
                report_path = Path(line.removeprefix(completion).strip())
        if process.wait() != 0:
            raise PhoenixError("Контрольный прогон завершился с ошибкой. Подробности выше.")
    if report_path is None or not report_path.is_file():
        raise PhoenixError("Контрольный прогон не указал путь к eval_results.json.")
    return report_path


def model_name(span):
    attributes = span.get("attributes") or {}
    llm = attributes.get("llm") or {}
    return attributes.get("llm.model_name") or llm.get("model_name")


def check():
    smoke()
    report_path = run_eval()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    case = report["cases"][0]
    logs = list(report_path.parent.glob("oversize_pdf_r1_*/events.jsonl"))
    if len(logs) != 1:
        raise PhoenixError(f"Ожидался один журнал oversize_pdf, получено: {len(logs)}.")
    traces = list(read_traces(logs[0]))
    if len(traces) != 1:
        raise PhoenixError(f"Ожидалась одна завершённая трасса, получено: {len(traces)}.")
    client = PhoenixClient()
    trace_id = client.publish(traces[0])
    spans = client.wait_for_spans(traces[0])
    models = report["config"]
    expected = {
        ("dispatcher", models["main_model"]),
        ("diagnostician", models["main_model"]),
        ("resolver", models["main_model"]),
        ("validator", models["validator_model"]),
    }
    llm_spans = [span for span in spans if span["span_kind"] == "LLM"]
    observed = {(span["name"], model_name(span)) for span in llm_spans}
    if missing := expected - observed:
        raise PhoenixError(f"В Phoenix отсутствуют ожидаемые роли и модели: {sorted(missing)}.")
    print(f"PASS трасса: {trace_id}. Проект {PROJECT}, LLM-спанов: {len(llm_spans)}.")
    print(f"Минимум доступной ОЗУ: {case.get('min_available_ram_gb')} ГиБ. "
          f"Пик swap: {case.get('peak_swap_used_gb')} ГиБ.")
    print(f"Отчёт eval: {report_path}")
    print(f"Интерфейс Phoenix: http://{HOST}:{PORT}/")
    checks = case.get("checks", {})
    failed = [name for name, passed in checks.items() if not passed]
    if not checks or failed:
        raise PhoenixError("Трасса сохранена. Проверка ответа eval: " +
                           (", ".join(failed) if failed else "нет результатов."))
    print("PASS eval: oversize_pdf прошёл автоматические проверки.")


def export_log(path):
    client = PhoenixClient()
    count = 0
    for spans in read_traces(path):
        trace_id = client.publish(spans)
        client.wait_for_spans(spans)
        count += 1
        print(f"{trace_id}: {len(spans)} спанов подтверждено.")
    if not count:
        raise PhoenixError(f"В {path} нет завершённых ходов.")
    print(f"Трасс подтверждено в проекте {PROJECT}: {count}.")


class ExportingJournal(Journal):
    def __init__(self, directory, record_payloads=False, *, client):
        super().__init__(directory, record_payloads)
        self.client = client
        self.events_path = self.directory / "events.jsonl"
        self.turn_offset = 0

    def emit(self, event, **data):
        root = data.get("kind") == "turn"
        if root and event == "span_start":
            self.turn_offset = self.events_path.stat().st_size if self.events_path.exists() else 0
        super().emit(event, **data)
        if root and event == "span_end":
            try:
                for spans in read_traces(self.events_path, offset=self.turn_offset):
                    self.client.publish(spans)
            except (PhoenixError, OSError, ValueError, KeyError) as exc:
                print(f"[phoenix] Экспорт не удался: {exc}. Журнал: {self.events_path}",
                      file=sys.stderr, flush=True)


def run_app():
    from support_agent import cli

    cli_journal = cli.Journal
    cli.Journal = partial(ExportingJournal, client=PhoenixClient())
    try:
        cli.main()
    finally:
        cli.Journal = cli_journal


def main():
    parser = argparse.ArgumentParser(description="Локальная трассировка SupportAgentLinux в Phoenix.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("serve", help="запустить Phoenix со встроенной SQLite")
    commands.add_parser("smoke", help="проверить запись и чтение тестового спана")
    commands.add_parser("check", help="запустить и проверить eval oversize_pdf")
    commands.add_parser("app", help="открыть обычный диалог с экспортом после каждого хода")
    export = commands.add_parser("export", help="перенести завершённые ходы из JSONL")
    export.add_argument("events", type=Path, help="путь к events.jsonl")
    args = parser.parse_args()
    actions = {"serve": serve, "smoke": smoke, "check": check, "app": run_app,
               "export": lambda: export_log(args.events)}
    try:
        actions[args.command]()
    except (PhoenixError, OSError, ValueError, KeyError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
