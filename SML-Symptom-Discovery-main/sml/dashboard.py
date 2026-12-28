"""Write a single HTML page that shows the saved figures and tables."""

from __future__ import annotations

import html
from pathlib import Path


def write_dashboard(path: Path, title: str, sections: list[tuple[str, str]]) -> None:
    """sections are (heading, html body). Body is trusted markup produced by the pipeline."""
    blocks = []
    for heading, body in sections:
        blocks.append(f"<section><h2>{html.escape(heading)}</h2>{body}</section>")
    document = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{html.escape(title)}</title>
<style>
  body {{ margin: 0; font-family: Georgia, "Iowan Old Style", serif; color: #1c2833; background: #f7f4ef; }}
  header, main {{ max-width: 980px; margin: 0 auto; padding: 28px 22px; }}
  header {{ background: #1b4f72; color: white; max-width: none; }}
  header div {{ max-width: 980px; margin: 0 auto; }}
  h1 {{ font-weight: 500; margin-bottom: 8px; }}
  h2 {{ font-weight: 500; margin-top: 0; }}
  section {{ background: white; border: 1px solid #e5e0d8; padding: 18px 20px; margin: 16px 0; }}
  img {{ max-width: 100%; height: auto; }}
  table {{ border-collapse: collapse; width: 100%; font-family: "Source Sans 3", sans-serif; font-size: 14px; }}
  th, td {{ border-bottom: 1px solid #e5e0d8; text-align: left; padding: 6px 8px; vertical-align: top; }}
  .note {{ color: #5d6d7e; font-size: 15px; }}
  a {{ color: #1b4f72; }}
</style>
</head>
<body>
<header><div>
  <h1>{html.escape(title)}</h1>
  <p>Machine learning symptom extraction and relationship discovery on MedDialog.
  This is a course project, not a diagnostic tool.</p>
  <p><a style="color:#f7f4ef" href="/">Try the live extractor</a></p>
</div></header>
<main>
{"".join(blocks)}
</main>
</body>
</html>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(document)
