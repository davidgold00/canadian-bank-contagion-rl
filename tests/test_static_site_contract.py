from __future__ import annotations

import json
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit

import pytest


ROOT = Path(__file__).resolve().parents[1]
from src.dashboard.case_site import render_case
from src.research.provenance import digest

ROUTES = {
    "/": ("index.html", "Overview"),
    "/risk": ("risk.html", "Score history"),
    "/scenarios": ("scenarios.html", "Scenarios"),
    "/models": ("models.html", "Methods"),
    "/decision": ("decision.html", "CVaR lab"),
    "/performance": ("performance.html", "PPO results"),
    "/research": ("research.html", "Data"),
    "/review": ("review.html", "Review brief"),
}

LEGACY_REDIRECTS = {
    "/market-overview": "/",
    "/systemic-bank-network": "/risk#network",
    "/contagion-risk-score": "/risk#composite-score",
    "/stress-testing-lab": "/scenarios",
    "/rl-portfolio-agent": "/models#rl-strategy",
    "/cvar-optimization-lab": "/models#cvar-strategy",
    "/rl-vs-cvar-comparison": "/performance#strategy-performance",
    "/model-validation": "/models#validation",
    "/investment-decision-center": "/decision",
    "/performance-tracker": "/performance#strategy-performance",
    "/cvar-paper-fund": "/performance#paper-portfolio",
    "/data-catalog": "/research#data",
}

VOID_ELEMENTS = {
    "area",
    "base",
    "br",
    "col",
    "embed",
    "hr",
    "img",
    "input",
    "link",
    "meta",
    "param",
    "source",
    "track",
    "wbr",
}


@dataclass
class Node:
    tag: str
    attrs: dict[str, str]
    parent: Node | None = None
    children: list[Node] = field(default_factory=list)
    text_parts: list[str] = field(default_factory=list)

    @property
    def classes(self) -> set[str]:
        return set(self.attrs.get("class", "").split())

    def text(self) -> str:
        parts = [*self.text_parts]
        for child in self.children:
            parts.append(child.text())
        return " ".join(" ".join(parts).split())

    def ancestors(self) -> list[Node]:
        result: list[Node] = []
        current = self.parent
        while current is not None:
            result.append(current)
            current = current.parent
        return result

    def descendants(self) -> list[Node]:
        result: list[Node] = []
        pending = list(reversed(self.children))
        while pending:
            node = pending.pop()
            result.append(node)
            pending.extend(reversed(node.children))
        return result


class StaticPageParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = Node("document", {})
        self.stack = [self.root]

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        values = {name: value or "" for name, value in attrs}
        node = Node(tag, values, parent=self.stack[-1])
        self.stack[-1].children.append(node)
        if tag not in VOID_ELEMENTS:
            self.stack.append(node)

    def handle_startendtag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        self.handle_starttag(tag, attrs)
        if tag not in VOID_ELEMENTS:
            self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        for index in range(len(self.stack) - 1, 0, -1):
            if self.stack[index].tag == tag:
                del self.stack[index:]
                return

    def handle_data(self, data: str) -> None:
        if self.stack[-1].tag not in {"script", "style"}:
            self.stack[-1].text_parts.append(data)

    def nodes(self, tag: str | None = None) -> list[Node]:
        nodes = self.root.descendants()
        return nodes if tag is None else [node for node in nodes if node.tag == tag]


def parse_page(path: Path) -> StaticPageParser:
    parser = StaticPageParser()
    parser.feed(path.read_text(encoding="utf-8"))
    return parser


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    root = tmp_path_factory.mktemp("site") / "current"
    render_case(ROOT / "artifacts/current/case.json", root)
    return root


@pytest.fixture(scope="module")
def pages(release):
    return {route: parse_page(release / filename) for route, (filename, _) in ROUTES.items()}


def id_map(page: StaticPageParser) -> dict[str, Node]:
    result: dict[str, Node] = {}
    for node in page.nodes():
        node_id = node.attrs.get("id")
        if node_id:
            assert node_id not in result, f"duplicate id: {node_id}"
            result[node_id] = node
    return result


def test_published_ppo_study_matches_frozen_evidence(release, pages):
    manifest = json.loads((release / "snapshot-manifest.json").read_text())
    path = manifest["case_url"] + "ppo-stress-study.json"
    overview = id_map(pages["/"])["ppo-follow-up"]
    study = id_map(pages["/performance"])["ppo-stress-study"]
    assert any(link.attrs.get("href") == manifest["case_url"] + "performance#ppo-stress-study"
               for link in overview.descendants() if link.tag == "a")
    assert any(link.attrs.get("href") == path for link in study.descendants() if link.tag == "a")
    assert "-0.05 [-0.39, +0.27]" in study.text()
    catalogue = json.loads((release / "publication-catalog.json").read_text())
    evidence = release / path.lstrip("/")
    assert digest(evidence) == catalogue["files"][path.lstrip("/")]
    frozen = ROOT / "experiments/ppo-stress-observation-v1/run/summary.json"
    assert json.loads(evidence.read_text())["summary"] == json.loads(frozen.read_text())


def accessible_name(node: Node, ids: dict[str, Node]) -> str:
    direct = node.attrs.get("aria-label", "").strip()
    if direct:
        return direct

    labelled_by = node.attrs.get("aria-labelledby", "").split()
    if labelled_by:
        missing = [node_id for node_id in labelled_by if node_id not in ids]
        assert not missing, f"aria-labelledby references missing ids: {missing}"
        return " ".join(ids[node_id].text() for node_id in labelled_by).strip()

    captions = [
        descendant.text()
        for descendant in node.descendants()
        if descendant.tag == "caption"
    ]
    return " ".join(caption for caption in captions if caption).strip()


def test_pinned_and_root_routes_match(release):
    manifest = json.loads((release / "snapshot-manifest.json").read_text())
    pinned = release / manifest["case_url"].strip("/")
    for folder in (release, pinned):
        assert {p.name for p in folder.glob("*.html")} == {v[0] for v in ROUTES.values()}
    for filename, _ in ROUTES.values():
        assert (release / filename).read_bytes() == (pinned / filename).read_bytes()


@pytest.mark.parametrize("route", ROUTES)
def test_navigation_and_skip_target(pages, route):
    page = pages[route]
    ids = id_map(page)
    assert len(page.nodes("h1")) == 1
    nav, = [node for node in page.nodes("nav") if node.attrs.get("aria-label") == "Primary navigation"]
    links = [n for n in nav.descendants() if n.tag == "a" and "brand" not in n.classes]
    assert [n.text() for n in links] == ["Overview", "Score history", "PPO results", "Scenarios", "Methods", "CVaR lab", "Data"]
    active, = [n for n in links if n.attrs.get("aria-current") == "page"]
    assert active.text() == ("CVaR lab" if route == "/review" else ROUTES[route][1])
    skip, = [n for n in page.nodes("a") if "skip" in n.classes]
    assert ids[skip.attrs["href"][1:]].tag == "main"


@pytest.mark.parametrize("route", ROUTES)
def test_fragment_links_and_table_accessibility(pages, route):
    page = pages[route]
    ids = id_map(page)
    for link in page.nodes("a"):
        target = urlsplit(link.attrs.get("href", ""))
        if not target.fragment or target.netloc:
            continue
        slug = target.path.rstrip("/").split("/")[-1]
        destination = ("/" + slug if "/" + slug in pages else "/") if target.path else route
        assert target.fragment in id_map(pages[destination]), (route, target)
    for table in page.nodes("table"):
        region, = [n for n in table.ancestors() if n.attrs.get("role") == "region"]
        assert region.attrs.get("tabindex") == "0"
        assert accessible_name(region, ids)
        assert accessible_name(table, ids)


def test_legacy_redirect_destinations(pages):
    config = json.loads((ROOT / "vercel.json").read_text())
    assert config["cleanUrls"] and not config["trailingSlash"]
    redirects = config["redirects"]
    assert {r["source"]: r["destination"] for r in redirects} == LEGACY_REDIRECTS
    for redirect in redirects:
        assert redirect["permanent"]
        target = urlsplit(redirect["destination"])
        page = pages[target.path]
        assert not target.fragment or target.fragment in id_map(page)


def test_study_chart_flips_published_interval_and_has_text_equivalent():
    from scripts.rebuild_research import published_ppo_exposure, published_ppo_study
    from src.dashboard.case_site import study_exposure, study_interval_chart, study_period_values

    study = published_ppo_study()
    periods = study_period_values(study)
    assert [period for period, _, _ in periods] == ["2020-2021", "2022-2023", "2024-2025", "all_folds"]
    assert periods[0][1] == pytest.approx((-34.84, -73.37, -3.03), abs=.005)
    assert periods[2][1] == pytest.approx((1.21, .71, 1.77), abs=.005)
    assert periods[-1][2] == pytest.approx((-.40, -1.90, .55), abs=.005)
    chart = study_interval_chart(periods)
    assert "-34.84 [-73.37, -3.03] bp" in chart
    assert "+1.21 [+0.71, +1.77] bp" in chart
    exposure, detail = study_exposure({"ppo_stress_study": study, "ppo_stress_exposure": published_ppo_exposure()})
    assert "79.2%" in exposure
    assert detail.count("No observations") == 4


def test_fixed_cash_snapshot_matches_verified_follow_up(release, pages):
    manifest = json.loads((release / "snapshot-manifest.json").read_text())
    pinned = release / manifest["case_url"].strip("/")
    evidence = json.loads((pinned / "fixed-cash-evidence.json").read_text())
    frozen = ROOT / "experiments/ppo-fixed-cash-v1/run"
    assert evidence["summary"] == json.loads((frozen / "summary.json").read_text())
    assert (pinned / "fixed-cash-results.csv").read_bytes() == (frozen / "results.csv").read_bytes()
    study = id_map(pages["/performance"])["fixed-cash-study"]
    assert "inconclusive" in study.text()
    assert "-10.37 [-23.00, +1.10]" in study.text()


def test_current_market_date_and_historical_dates_have_distinct_places(release, pages):
    manifest = json.loads((release / "snapshot-manifest.json").read_text())
    pinned = release / manifest["case_url"].strip("/")
    case = json.loads((pinned / "case.json").read_text())
    live = json.loads((pinned / "market-snapshot.json").read_text())
    assert live == case["live_snapshot"]
    assert live["feature_date"] == manifest["market_date"]
    assert live["frozen_through"] == case["results"]["end"]
    overview = id_map(pages["/"])
    assert manifest["market_date"] in overview["published-market"].text()
    assert f"{live['score']:.1f}" in overview["published-market"].text()
    assert "Outcomes observed through" not in overview["forward-test"].text()
    assert "Outcomes observed through" in id_map(pages["/risk"])["forward-test"].text()
