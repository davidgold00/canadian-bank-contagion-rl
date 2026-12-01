"""Verify the published snapshot, evidence files and Vercel routes."""
import argparse
from hashlib import sha256
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import subprocess
from urllib.parse import urljoin, urlsplit
from urllib.request import Request, urlopen


def _page_content(html: bytes) -> bytes:
    """Remove the Vercel preview toolbar that can be appended after the document."""
    return re.sub(rb'<script\b[^>]*\bsrc="https://vercel\.live/_next-live/feedback/feedback\.js"[^>]*></script>',
                  b"", html)


class _Anchors(HTMLParser):
    def __init__(self, html: str) -> None:
        super().__init__()
        self.anchors: set[str] = set()
        self.feed(html)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.anchors.update(value for name, value in attrs if name == "id" and value)


def verify(base: str, expected: str, vercel_cli: bool = False, verify_refresh: bool = False) -> None:
    """Prove that root, pinned, evidence and redirect URLs serve this exact release."""
    headers = {"Cache-Control": "no-cache"}
    bypass = os.environ.get("VERCEL_AUTOMATION_BYPASS_SECRET")
    if bypass:
        headers["x-vercel-protection-bypass"] = bypass

    def get(path: str) -> bytes:
        if vercel_cli:
            response = subprocess.run(
                ["vercel", "curl", path, "--deployment", base, "--", "--location", "--silent", "--fail"],
                check=True, capture_output=True,
            )
            return response.stdout
        request = Request(urljoin(base.rstrip("/") + "/", path.lstrip("/")), headers=headers)
        with urlopen(request, timeout=65 if path == "/api/refresh" else 30) as response:
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status} for {path}")
            return response.read()

    manifest = json.loads(get("/snapshot-manifest.json"))
    if manifest.get("snapshot_id") != expected:
        raise RuntimeError(f"Expected {expected}. Deployment contains {manifest.get('snapshot_id')}")
    pinned = manifest["case_url"]
    catalogue = json.loads(get("/publication-catalog.json"))
    if catalogue["snapshot_id"] != expected:
        raise RuntimeError("Publication catalogue and manifest disagree")
    pages = {}
    for slug in ("", "risk", "scenarios", "models", "decision", "performance", "research", "review"):
        pages["/" + slug] = root = _page_content(get("/" + slug))
        if f'data-snapshot="{expected}"'.encode() not in root or (
                slug != "review" and b"Check for updated data" not in root):
            raise RuntimeError("Wrong case or incomplete route at /" + slug)
        if root != _page_content(get(pinned + slug)):
            raise RuntimeError("Pinned route differs from /" + slug)

    evidence = ["case.json", "results.json", "assets/update.js", "assets/live_view.js", "assets/scenario.js",
                "assets/review.css", "review.md", "methodology.md", "model-card.md"]
    if (pinned + "ppo-stress-study.json").lstrip("/") in catalogue["files"]:
        evidence.append("ppo-stress-study.json")
        if "ppo-stress-study" not in _Anchors(pages["/performance"].decode()).anchors:
            raise RuntimeError("Published PPO study is missing from the performance page")
    for name in ("ppo-stress-exposure.json", "fixed-cash-evidence.json", "fixed-cash-results.csv"):
        if (pinned + name).lstrip("/") in catalogue["files"]:
            evidence.append(name)
    if "market_date" in manifest:
        evidence.append("market-snapshot.json")
    if "fixed-cash-evidence.json" in evidence:
        if "fixed-cash-study" not in _Anchors(pages["/performance"].decode()).anchors:
            raise RuntimeError("Published fixed-cash evidence is missing from the performance page")
    for filename in evidence:
        path = pinned + filename
        if sha256(get(path)).hexdigest() != catalogue["files"][path.lstrip("/")]:
            raise RuntimeError("Published evidence differs from the catalogue at " + path)

    redirects = json.loads(Path("vercel.json").read_text())["redirects"]
    for redirect in redirects:
        target = urlsplit(redirect["destination"])
        html = pages[target.path]
        if _page_content(get(redirect["source"])) != html:
            raise RuntimeError("Redirect resolves to the wrong page at " + redirect["source"])
        if target.fragment and target.fragment not in _Anchors(html.decode()).anchors:
            raise RuntimeError("Redirect target fragment is missing at " + redirect["destination"])
    print(f"Verified {expected} on all root and pinned routes, evidence assets and legacy redirects")
    if verify_refresh:
        result = json.loads(get("/api/refresh"))
        if (result.get("schema_version") != 1 or not result.get("feature_date")
                or result["feature_date"] < manifest.get("market_date", manifest["feature_date"])
                or not result.get("portfolio")):
            raise RuntimeError("The live refresh did not return a complete current view")
        print(f"Verified provider refresh through {result['feature_date']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("--case", type=Path, default=Path("artifacts/current/case.json"))
    parser.add_argument("--vercel-cli", action="store_true")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    verify(args.url, json.loads(args.case.read_text())["manifest"]["snapshot_id"], args.vercel_cli, args.refresh)
