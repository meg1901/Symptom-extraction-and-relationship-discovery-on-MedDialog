"""Local demo server. Research tool only; it does not give medical advice."""

from __future__ import annotations

import html
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from sml.config import Config
from sml.runtime import analyze, load_runtime

BUNDLE: dict[str, object] = {}
RESULTS = Config.load().results_dir


def _page(body: str) -> bytes:
    document = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Symptom extractor</title>
<style>
  body {{ font-family: Georgia, serif; margin: 0; background: #f7f4ef; color: #1c2833; }}
  main {{ max-width: 820px; margin: 0 auto; padding: 28px 18px 60px; }}
  textarea {{ width: 100%; min-height: 140px; font: 16px/1.4 sans-serif; }}
  button {{ background: #1b4f72; color: white; border: 0; padding: 10px 16px; font-size: 16px; }}
  .chip {{ display: inline-block; margin: 4px 6px 0 0; padding: 4px 8px; background: #eaf2f8; }}
  .muted {{ color: #5d6d7e; }}
  a {{ color: #1b4f72; }}
  .warn {{ background: #fdebd0; padding: 10px 12px; }}
</style></head>
<body><main>
<h1>Symptom extractor</h1>
<p class="muted">Paste a patient message. Affirmed symptoms come from the lexicon plus negation,
experiencer, historical, and uncertainty filters. Neighbors come from the NPMI graph.
This is a course demo, not medical advice.
<a href="/dashboard">Open the results dashboard</a>.</p>
<form method="post" action="/analyze">
<textarea name="text" placeholder="I have had a fever and a dry cough for three days, but I deny chest pain."></textarea>
<p><button type="submit">Extract symptoms</button></p>
</form>
{body}
</main></body></html>"""
    return document.encode()


def _render(result: dict[str, object], source: str) -> str:
    def chips(names: list[str]) -> str:
        if not names:
            return "<p class='muted'>None</p>"
        return "".join(f"<span class='chip'>{html.escape(name)}</span>" for name in names)

    blocks = [
        f"<h2>Input</h2><p>{html.escape(source)}</p>",
        f"<h2>Affirmed</h2>{chips(result['affirmed'])}",  # type: ignore[arg-type]
        f"<h2>Negated</h2>{chips(result['negated'])}",  # type: ignore[arg-type]
        f"<h2>Uncertain or hypothetical</h2>{chips(result['uncertain'])}",  # type: ignore[arg-type]
        f"<h2>Historical</h2>{chips(result['historical'])}",  # type: ignore[arg-type]
        f"<h2>Another person's symptom</h2>{chips(result['other'])}",  # type: ignore[arg-type]
    ]
    if result["ml"]:
        blocks.append(f"<h2>Linear SVM</h2>{chips(result['ml'])}")  # type: ignore[arg-type]
    blocks.append("<h2>Graph neighbors</h2>")
    if not result["related"]:
        blocks.append("<p class='muted'>No affirmed symptoms, so there is nothing to expand.</p>")
    for item in result["related"]:  # type: ignore[index]
        neighbor_text = ", ".join(
            f"{html.escape(str(neighbor['symptom']))} (NPMI {neighbor['npmi']})"
            for neighbor in item["neighbors"]
        ) or "no stored neighbor"
        blocks.append(
            f"<p><strong>{html.escape(item['symptom'])}</strong> "
            f"<span class='muted'>{html.escape(str(item['system']))}, cluster {item['cluster']}</span><br>{neighbor_text}</p>"
        )
    if result["crisis"]:
        blocks.append(
            "<p class='warn'>If you or someone else may be in danger, call or text 988 "
            "(US Suicide &amp; Crisis Lifeline).</p>"
        )
    return "".join(blocks)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path in {"/", "/demo"}:
            self._send(200, _page(""))
            return
        if path == "/dashboard":
            target = RESULTS / "dashboard.html"
            if target.exists():
                self._send(200, target.read_bytes(), "text/html; charset=utf-8")
            else:
                self._send(404, b"Run the pipeline before opening the dashboard.")
            return
        if path.startswith("/figures/"):
            target = RESULTS / "figures" / Path(path).name
            if target.exists() and target.suffix == ".png":
                self._send(200, target.read_bytes(), "image/png")
                return
        self._send(404, b"Not found")

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length).decode("utf-8", errors="replace")
        fields = parse_qs(raw)
        text = fields.get("text", [""])[0][:5000]
        result = analyze(BUNDLE, text)
        self._send(200, _page(_render(result, text)))

    def _send(self, status: int, body: bytes, content_type: str = "text/html; charset=utf-8") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args) -> None:
        print(f"[serve] {self.address_string()} {fmt % args}")


def main() -> None:
    global BUNDLE
    BUNDLE = load_runtime(Config.load())
    server = ThreadingHTTPServer(("127.0.0.1", 8765), Handler)
    print("Demo at http://127.0.0.1:8765")
    server.serve_forever()


if __name__ == "__main__":
    main()
