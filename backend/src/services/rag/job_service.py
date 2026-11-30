import threading
import time
import traceback


class JobRunner:
    """Executa uma tarefa longa em segundo plano, uma por vez.
    O estado fica na memória do processo: se o container reiniciar, ele se perde.
    Por isso o gunicorn deve continuar com 1 worker (o padrão)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._state = {"status": "idle"}

    def start(self, name: str, fn, **kwargs) -> bool:
        with self._lock:
            if self._state.get("status") == "running":
                return False
            self._state = {"status": "running", "job": name, "started_at": time.time()}

        def _run():
            try:
                update = {"status": "done", "result": fn(**kwargs)}
            except Exception as exc:
                update = {"status": "error", "error": str(exc),
                          "trace": traceback.format_exc()[-1500:]}
            with self._lock:
                self._state = {**self._state, **update, "finished_at": time.time()}

        threading.Thread(target=_run, daemon=True).start()
        return True

    def snapshot(self) -> dict:
        with self._lock:
            return dict(self._state)