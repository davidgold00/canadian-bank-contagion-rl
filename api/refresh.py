"""Same-origin endpoint for the Northern Signal data refresh button."""
import json
import logging
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from threading import Lock

from src.research.config import load_research_config

ROOT = Path(__file__).resolve().parents[1]
logger = logging.getLogger(__name__)
_agent = None
_agent_lock = Lock()


def send_refresh(request: BaseHTTPRequestHandler, case_path: Path | None = None) -> None:
    """Return live evidence or a retryable failure, keeping the saved case readable."""
    global _agent
    status = 200
    try:
        from src.research.live_refresh import LiveRefreshAgent, RefreshReference, RefreshUnavailable

        # Initializing the agent does no provider work. The request below starts the update.
        with _agent_lock:
            if _agent is None:
                _agent = LiveRefreshAgent()
        if case_path is None:
            config = load_research_config(ROOT / "configs/research-case.json")
            case_path = ROOT / config.current_case
        case = json.loads(case_path.read_text())
        try:
            result = _agent.refresh(RefreshReference.from_case(case))
        except RefreshUnavailable as error:
            logger.warning("Refresh provider failure", exc_info=True)
            status, result = 503, {"error": str(error)}
        payload = json.dumps(result, allow_nan=False).encode()
    except Exception:
        logger.exception("Unable to refresh Northern Signal")
        status = 503
        payload = b'{"error":"The current update could not be verified. Try again shortly."}'
    request.send_response(status)
    request.send_header("Content-Type", "application/json; charset=utf-8")
    request.send_header("Cache-Control", "no-store")
    request.send_header("Content-Length", str(len(payload)))
    request.end_headers()
    request.wfile.write(payload)


class handler(BaseHTTPRequestHandler):
    """Vercel Python Function entry point for GET /api/refresh."""

    def do_GET(self) -> None:
        send_refresh(self)
