"""Static presentation of saved research artifacts. No downloads, fits or solves."""
from datetime import date
from html import escape as e
from html.parser import HTMLParser
import json
import shutil
from itertools import combinations
from pathlib import Path
from statistics import mean
from urllib.parse import unquote, urlsplit
from .results_view import HEADERS, METRIC_NOTE, classifier_takeaway, display_name, formatted_rows, period_text
from src.research.provenance import digest, verify_case_evidence, write_json
PAGES = ['overview', 'risk', 'performance', 'scenarios', 'models', 'decision', 'research']
LABELS = {'overview': 'Overview', 'risk': 'Score history', 'performance': 'PPO results',
          'scenarios': 'Scenarios', 'models': 'Methods', 'decision': 'CVaR lab', 'research': 'Data'}
COLORS=['#006d68','#985b20','#4857a4','#984470','#527241','#6b6260']
PAGE_TITLES = {
    'overview': ('Canadian bank contagion score', 'See the latest complete market reading for the Big Six, its recent trend, and what drove it.'),
    'risk': ('Contagion score history', 'Compare the latest complete session with past stress, then trace changes to the five inputs and the bank return network.'),
    'decision': ('CVaR allocation lab', 'Test how a downside-focused optimizer reacts to the current stress regime in a simulated portfolio.'),
    'performance': ('PPO results', 'Two matched studies test what the bank-stress score adds to simulated allocation across 2020–25.'),
    'scenarios': ('Shock scenarios', 'See how the same shock plays out across the observed return network and a network with equal links.'),
    'models': ('Methods and validation', 'Trace the stress signal, the five-session forecast test and the training of the PPO allocation agents.'),
    'research': ('Data and methodology', 'Trace the live input dates and reproduce the saved research.'),
}
LIVE_HEADINGS = {
    'risk': ('composite-score', 'Stress score drivers', 'network', 'Big Six return network'),
    'decision': ('review', 'Research disposition', 'allocation', 'Proposed allocation', 'constraints', 'Portfolio rules'),
    'performance': ('paper-portfolio', 'CVaR paper portfolio'),
    'scenarios': ('live-scenarios', 'Test a shock'),
    'research': ('data', 'Provider observations'),
    'models': ('live-cvar', 'Latest CVaR proposal'),
}

def number(v,decimals=1): return 'N/A' if v is None else f'{v:,.{decimals}f}'
def pct(v,decimals=1): return 'N/A' if v is None else f'{v*100:.{decimals}f}%'
def case_date(c):
    day = date.fromisoformat(c['manifest']['feature_date'])
    return f'{day:%b} {day.day}, {day.year}'


def signed(value, scale=1, decimals=2):
    value = round(value * scale, decimals)
    return f'{value or 0:+.{decimals}f}'


GITHUB = 'https://github.com/davidgold00/canadian-bank-contagion-rl'
ES_DEFINITION = 'Daily expected shortfall is the average loss on the worst 5% of days in the applicable sample.'
METRIC_DEFINITIONS = (
    '<p>Maximum drawdown is the worst fall from a previous portfolio peak. Annualized volatility is how much '
    'daily returns fluctuate, expressed on a yearly scale. ' + ES_DEFINITION + ' Daily turnover is buys plus sells '
    'as a share of portfolio value per day.</p>'
)


def metric_link(c):
    return f'<a href="{c["manifest"]["case_url"]}research#portfolio-metric-formulas">Portfolio metric formulas</a>'


def money(v): return '$'+number(v,0)
def table(headers,rows,caption):
    return '<div class="table-wrap" tabindex="0" role="region" aria-label="'+e(caption)+'"><table><caption>'+e(caption)+'</caption><thead><tr>'+''.join('<th scope="col">'+e(str(h))+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+e(str(c))+'</td>' for c in row)+'</tr>' for row in rows)+'</tbody></table></div><p class="table-hint">On narrow screens, scroll the table to see every column.</p>'
def details(title,body): return f'<details><summary>{e(title)}</summary><div class="detail-body">{body}</div></details>'
def section(id,title,body): return f'<section id="{id}"><h2>{e(title)}</h2>{body}</section>'
def metrics(items): return '<div class="metrics">'+''.join(f'<div class="metric"><span>{e(k)}</span><strong>{e(str(v))}</strong></div>' for k,v in items)+'</div>'
def bars(rows,maximum=100):
    return '<div class="bars">'+''.join(f'<div><div class="bar-label"><span>{e(k)}</span><strong>{e(label)}</strong></div><div class="bar-track"><div class="bar-fill" style="width:{max(0,min(100,v/maximum*100)):.3f}%"></div></div></div>' for k,v,label in rows)+'</div>'
def linechart(series,title,unit='value'):
    n=max(len(x[1]) for x in series); vals=[v for _,vs in series for v in vs]; low=min(vals); high=max(vals); span=high-low or 1
    paths=[]
    for i,(name,vs) in enumerate(series):
        pts=' '.join(f'{70+j/max(1,len(vs)-1)*610:.1f},{240-(v-low)/span*200:.1f}' for j,v in enumerate(vs))
        paths.append(f'<polyline fill="none" stroke="{COLORS[i%len(COLORS)]}" stroke-width="2.5" points="{pts}"/>')
    return f'<figure><h3>{e(title)}</h3><div class="chart-range">Range: {number(low,0)} – {number(high,0)}</div><svg class="chart-svg" viewBox="0 0 720 275" role="img" aria-label="{e(title)}; underlying values available below"><line class="axis" x1="70" y1="240" x2="680" y2="240"/>{"".join(paths)}</svg><div class="legend">'+''.join(f'<span style="--series:{COLORS[i%len(COLORS)]}">{e(name)}</span>' for i,(name,_) in enumerate(series))+f'</div><figcaption>{e(unit)}. The horizontal axis runs from the first to the last observation in the stated period. Exact dated values are in the evidence download.</figcaption></figure>'
def review(c: dict) -> str:
    """Show the review status and the evidence behind it."""
    review = c['review']
    status = review['status'].replace(' — ', ', ')
    reasons = ''.join(f'<p>{e(reason)}</p>' for reason in review['reasons'])
    return (f'<div class="card review"><h2>{e(status)}</h2>{reasons}'
            '<p class="muted">Dated ETF holdings are required to assess total exposure to each bank.</p></div>')


def help_link(key, label, fallback):
    return f'<a class="explain-link" href="{e(fallback)}" data-dialog="{key}" aria-haspopup="dialog">{e(label)}</a>'


def dialog(key, title, body):
    return (f'<dialog id="{key}" aria-labelledby="{key}-title"><h2 id="{key}-title">{e(title)}</h2>'
            f'{body}<form method="dialog"><button class="secondary" autofocus>Close</button></form></dialog>')


AGENT_STEPS = (
    '<ol><li><strong>Fetch.</strong> Opening a live view or clicking <strong>Check for updated data</strong> '
    'requests adjusted market closes from Yahoo Finance and rates and yields from Bank of Canada Valet.</li>'
    '<li><strong>Verify.</strong> The agent checks that the required closes are complete and uses macro observations '
    'with a one-session delay.</li>'
    '<li><strong>Compute.</strong> The same Python rules rerun the score, bank network and scenarios. '
    'The CVaR lab also receives its updated paper replay and model allocation.</li></ol>'
    '<p>The refresh runs on the site server using public feeds. The PPO agents trained offline and their results '
    'come from the dated backtest.</p>'
)
SCORE_EXPLANATION = (
    '<p>The score averages the historical ranks of bank volatility, bank correlation, financial-sector '
    'drawdown, global volatility and yield-curve inversion. Each input is ranked against the data available through '
    'that session.</p><p>The separate historical rank compares the resulting composite with earlier complete sessions. '
    'A reading of 80 puts the score in the Severe band. Interpret it as a market stress reading on a 0–100 scale.</p>'
)
FORECAST_EXPLANATION = (
    '<p>Average precision measures how well a signal ranks upcoming elevated readings. Higher values indicate '
    'better ranking. The baseline uses today’s score as the ranking signal for the same dates and outcomes as the classifier.</p>'
    '<p>Historical frequencies count starting sessions with observed outcomes five sessions later. Consecutive windows '
    'overlap and can reflect the same stress episode. The held-out column covers only the final test dates.</p>'
)
PPO_EXPLANATION = (
    '<p>Proximal policy optimization (PPO) learned to allocate a simulated portfolio from market features, '
    'recent returns and current holdings. The validation period selected one trained seed before the final test.</p>'
    '<p>Each row uses the same test dates and next-close execution. Volatility measures the size of daily swings on an '
    'annualized scale. Maximum drawdown is the deepest peak-to-trough loss. Daily expected shortfall averages losses '
    'in the worst 5% of daily observations.</p>'
)
CASH_EXPLANATION = (
    '<p>The CVaR optimizer weighs trailing return estimates against expected shortfall, portfolio volatility, '
    'contagion exposure and turnover. The stress regime sets portfolio limits. The objective can select '
    'additional cash within those limits.</p>'
    '<p>Cash earns zero in this simulation. It limits exposure during declines and captures less of an equity rally. '
    'The mandate tests a downside-focused policy with those trade-offs.</p>'
)


def shell(c: dict, page: str, body: str, *, brief: bool = False) -> str:
    """Wrap one page with pinned navigation, provenance and publication controls."""
    manifest = c['manifest']
    base = e(manifest['case_url'])
    links = []
    for item in PAGES:
        href = base if item == 'overview' else base + item
        active = ' aria-current="page"' if item == page else ''
        links.append(f'<a href="{href}"{active}>{LABELS[item]}</a>')
    live = not brief and manifest['source_status'] == 'downloaded_verified'
    title, subtitle = PAGE_TITLES[page]
    if brief:
        title = f'{case_date(c)} case study'
        subtitle = case_disposition_title(c)
    slots = LIVE_HEADINGS.get(page, ())
    live_content = ''.join(
        f'<section id="{anchor}" class="live-section"><h2>{heading}</h2><div data-live-section="{anchor}"></div></section>'
        for anchor, heading in zip(slots[::2], slots[1::2], strict=True)
    )
    market = c.get('live_snapshot')
    published_date = market['feature_date'] if market else manifest['feature_date']
    published_score = ''
    if page == 'overview':
        score = market if market else c
        label = 'Last verified market close' if market else 'Archived market close'
        published_score = f'''<section class="market-lead" id="published-market">
          <div class="stress-panel">
            <h2>Contagion risk score</h2>
            <p class="score-change">{label} · <time datetime="{e(published_date)}">{e(published_date)}</time></p>
            <div class="score-row">
              <div class="metric-number"><strong>{number(score['score'])}</strong><small>/ 100</small></div>
              <span class="regime" data-regime="{e(score['regime'].lower())}">{e(score['regime'])}</span>
            </div>
          </div>
        </section>'''
    session_label = f'Last verified close {published_date}' if market else 'Awaiting provider check'
    toolbar = f'''<section class="update-box" aria-label="Market data refresh agent" hidden>
      <div class="update-row">
        <div>
          <p class="agent-label">Live market data</p>
          <strong id="live-session">{e(session_label)}</strong>
        </div>
        <button id="check-update">Check for updated data</button>
      </div>
      <p class="status" id="update-status" role="status" aria-live="polite"></p>
      {help_link('agent-evidence', 'Learn about the refresh agent', base + 'research#agents')}
    </section>
    <noscript><p class="callout">Enable JavaScript to check for a newer market close.</p></noscript>
    {published_score}
    <div id="live-results" hidden>{live_content}</div>''' if live else ''
    explanations = ''
    if live:
        explanations = dialog('agent-evidence', 'How the data refresh agent works', AGENT_STEPS +
                              '<div id="agent-receipt"></div>' +
                              f'<p><a href="{base}research#data">Inspect observation dates and source files</a></p>')
    if page in ('overview', 'risk', 'models'):
        explanations += dialog('score-explanation', 'How to read the contagion score', SCORE_EXPLANATION)
        explanations += dialog('forecast-explanation', 'How the forward test works', FORECAST_EXPLANATION)
    if page in ('overview', 'performance', 'models'):
        explanations += dialog('ppo-explanation', 'How to read the PPO backtest', PPO_EXPLANATION)
    if page in ('decision', 'performance', 'models'):
        explanations += dialog('cash-explanation', 'Why the CVaR simulation holds cash',
                               CASH_EXPLANATION + '<p id="cash-evidence"></p>')
    if not live and not brief:
        body = ''.join(f'<span id="{anchor}"></span>' for anchor in slots[::2]) + body
    content = body + toolbar if page in ('performance', 'models') else toolbar + body
    return f'''<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <meta name="description" content="Canadian bank stress, simulated portfolios and historical evidence.">
  <title>{e(title)} | Northern Signal</title>
  <link rel="stylesheet" href="{base}assets/review.css">
</head>
<body data-page="{page}" data-case-url="{base}" data-snapshot="{e(manifest['snapshot_id'])}" data-feature-date="{e(manifest['feature_date'])}"{f' data-published-market="{e(published_date)}"' if market and live else ''}>
  <a class="skip button" href="#main-content">Skip to main content</a>
  <nav class="global" aria-label="Primary navigation">
    <div class="nav-inner">
      <a class="brand" href="/" aria-label="Northern Signal, latest market view">Northern Signal</a>
      <button id="nav-toggle" class="secondary" aria-expanded="false" aria-controls="nav-links">Menu</button>
      <div class="nav-links" id="nav-links">{"".join(links)}</div>
    </div>
  </nav>
  <main id="main-content" tabindex="-1">
    <header class="page-heading">
      <h1>{e(title)}</h1>
      <p class="intro">{e(subtitle)}</p>
    </header>
    {content}
    {explanations}
  </main>
  <footer>
    <p>Educational research, not investment advice. Portfolios are simulated.</p>
    <div class="footer-links">
      <a href="{base}research#limitations">Limitations</a>
      <a href="{base}research#glossary">Glossary</a>
      <a href="{base}review">Review brief</a>
      <a href="{base}case.json" download>Download case evidence</a>
    </div>
  </footer>
  <script type="module" src="{base}assets/update.js"></script>
</body>
</html>'''


def nextlink(c: dict, page: str, label: str) -> str:
    """Link to the next step in the pinned research review."""
    href = e(c['manifest']['case_url'] + page)
    return f'<div class="next"><a class="button" href="{href}">{e(label)} →</a></div>'


def saved_analysis(c: dict, body: str, label: str) -> str:
    return (f'<details class="saved-analysis"><summary>{e(label)}</summary>'
            f'<div class="detail-body"><p class="snapshot-note">Archive date {case_date(c)}</p>{body}</div></details>')


def forward_evidence(c: dict, *, show_bands: bool = False) -> str:
    base = c['manifest']['case_url']
    study = c.get('stress_outcomes')
    if not study:
        return ''
    classifier = c['results']['classifier']
    test = classifier['test']
    persistence = test['Current-score persistence']['average_precision']
    learned = test[classifier['selected']]['average_precision']
    test_dates = study['test']
    all_test = test_dates['bands']['All sessions']
    title = 'What did the score signal five sessions ahead?'
    if not show_bands:
        return section('forward-test', 'Historical evidence on similar readings',
                       '<div id="market-analog"></div><div class="actions">'
                       + help_link('forecast-explanation', 'How to read the forward test', base + 'models#validation')
                       + f'<a href="{base}risk#forward-test">See the held-out results →</a></div>')
    if persistence is not None and learned is not None:
        result = ('The current score gave the stronger ranking of future elevated readings.'
                  if persistence > learned else 'The classifier matched or improved on the current-score baseline.')
    else:
        result = 'The test lacked the positive cases needed to measure average precision.'
    body = (f'<p><strong>{result}</strong> The target was a score of at least {number(study["threshold"], 2)} '
            f'{study["horizon"]} sessions later, using a threshold fixed on training data.</p>'
            + metrics([('Current score as a ranking', number(persistence, 3)),
                       (classifier['selected'] + ' ranking', number(learned, 3)),
                       ('Elevated outcomes in the test', f'{all_test["elevated"]} of {all_test["sessions"]}')])
            + '<p class="muted">Ranking metric is average precision. Held-out starting dates '
            + f'{e(test_dates["start"])} to {e(test_dates["end"])}. '
            + f'Outcomes observed through {e(study["last_test_outcome"])}.</p>')
    history = study['history']

    def rate(row):
        total = row['sessions']
        return f'{row["elevated"]} of {total} ({pct(row["elevated"] / total)})' if total else '0 starting sessions'

    body += (
        '<h3>Starting stress level and what followed</h3>'
        + table(['Starting regime', 'Historical record', 'Held-out test'],
                [[band, rate(counts), rate(test_dates['bands'][band])]
                 for band, counts in history['bands'].items()],
                f'Elevated readings {study["horizon"]} sessions later')
        + f'<p class="muted">The historical record covers starting dates {e(history["start"])} through '
          f'{e(history["end"])} and includes the training years. Consecutive starting dates can share outcomes from the same episode.</p>'
    )
    body += '<div class="actions">' + help_link('forecast-explanation', 'How to read the forward test', base + 'models#validation')
    body += f'<a href="{base}models#validation">Inspect validation metrics →</a></div>'
    return section('forward-test', title, body)


def ppo_evidence(c):
    results = c['results']
    seeds = [row for row in results['rows'] if row['seed'] is not None]
    if not seeds:
        return section('ppo-results', 'Historical PPO backtest', '<p>This case contains the score evaluation and paper mandate.</p>')
    base = c['manifest']['case_url']
    selected = next(row for row in seeds if row['seed'] == results['selected_seed'])
    feasible = next(row for row in results['rows'] if row['name'] == 'Equal-weight feasible')
    zeb = c.get('zeb_reference')
    series = [('Same-cap equal weight', feasible)]
    series += [(f'PPO seed {row["seed"]}' + (' (selected)' if row is selected else ''), row) for row in seeds]
    if zeb:
        series.append(('ZEB', zeb['metrics']))
    body = (
        f'<p class="snapshot-note">Frozen historical backtest · {e(results["start"])} to {e(results["end"])}</p>'
        '<p>This was one held-out backtest with three trained PPO seeds. Its dates overlap the 2024–25 fold '
        'of the later study, which retrained PPO with a matched score input and separately evaluated '
        '2020–21, 2022–23 and 2024–25.</p>'
        f'<p><strong>Same-cap equal weight returned {pct(feasible["cumulative_return"])} cumulatively with a '
        f'{pct(abs(feasible["max_drawdown"]))} maximum drawdown.</strong> The validation-selected PPO seed '
        f'returned {pct(selected["cumulative_return"])} with a {pct(abs(selected["max_drawdown"]))} drawdown.</p>'
    )
    if zeb:
        reference = zeb['metrics']
        gap = (selected['volatility'] - reference['volatility']) * 100
        direction = 'lower' if gap < 0 else 'higher'
        body += (f'<p>Selected PPO’s annualized volatility was {pct(selected["volatility"], 2)} versus '
                 f'{pct(reference["volatility"], 2)} for ZEB, {abs(gap):.2f} percentage points {direction}.</p>')
    body += METRIC_DEFINITIONS + table(
        ['Strategy', 'Cumulative return', 'Annualized volatility', 'Maximum drawdown', 'Daily expected shortfall'],
        [[label, pct(row['cumulative_return'], 2), pct(row['volatility'], 2),
          pct(abs(row['max_drawdown']), 2), pct(row['daily_cvar_95'], 2)] for label, row in series],
        'PPO seeds and historical benchmarks')
    if zeb:
        issuer = ('https://df.bmogam.com/assets/static/etf-profiles-pdfs/'
                  'BMO%20Equal%20Weight%20Banks%20Index%20ETF_Factsheet_EN_ZEB.pdf')
        body += ('<p class="muted">ZEB is the BMO Equal Weight Banks Index ETF. Its simulated order filled at the '
                 f'{e(zeb["fill"])} close and held through the last matched session. '
                 f'<a href="{issuer}">Issuer factsheet</a> · '
                 f'<a href="{base}case.json" download>Benchmark ledger and input hash</a></p>')
    body += '<div class="actions">' + help_link('ppo-explanation', 'Learn about the PPO agents', base + 'models#rl-strategy')
    return section('ppo-results', 'Historical PPO backtest', body + metric_link(c) + '</div>')


def case_disposition_title(c):
    return ('Why the model’s proposal was held' if c['review']['status'].startswith('Held')
            else 'How the proposal was reviewed')


def case_takeaway(c):
    base = c['manifest']['case_url']
    proposal = pct(c['proposal']['weights'][-1], 0)
    guidance = e(c['guidance']['cash_text'])
    status = c['review']['status'].replace(' — ', ', ').rstrip('.')
    return (f'<p><strong>The simulation proposed {proposal} cash against {guidance} review guidance.</strong> '
            f'<strong>{e(status)}.</strong> Available ETF holdings data '
            'could not establish total exposure to individual banks.</p>'
            f'<div class="actions"><a href="{base}decision#review">Open the current CVaR simulation →</a></div>')


def overview(c):
    base = e(c['manifest']['case_url'])
    content = ''
    if c.get('ppo_stress_study'):
        content = section('ppo-follow-up', 'Giving PPO the stress score barely changed its downside',
                          study_takeaway(c['ppo_stress_study'])
                          + f'<p><a href="{base}performance#ppo-stress-study">See the period results and portfolio exposures →</a></p>')
    content += forward_evidence(c)
    if c.get('stress_outcomes'):
        study_json = json.dumps(c['stress_outcomes']).replace('<', '\\u003c')
        content += f'<script type="application/json" id="stress-study">{study_json}</script>'
    content += '<div id="ppo-results" class="actions">' + help_link('ppo-explanation', 'Learn about the PPO agents', base + 'models#rl-strategy')
    content += f'<a href="{base}performance#ppo-results">Earlier PPO backtest →</a></div>'
    content += f'<p id="september-case"><a href="{base}review">Archived CVaR case study</a></p>'
    return shell(c, 'overview', content)

def correlation_table(banks: list[str], correlations: dict[str, dict[str, float]], sessions: int) -> str:
    """Show the signed correlation matrix with labels and color as a secondary cue."""
    headers = ''.join(f'<th scope="col">{e(bank)}</th>' for bank in banks)
    rows = []
    for origin in banks:
        cells = [f'<th scope="row">{e(origin)}</th>']
        for target in banks:
            value = correlations[origin][target]
            tone = "negative" if value < 0 else "positive"
            strength = 0 if origin == target else min(1, abs(value))
            cells.append(f'<td class="{tone}" style="--strength:{strength:.3f}">{number(value, 2)}</td>')
        rows.append('<tr>' + ''.join(cells) + '</tr>')
    return ('<div class="table-wrap" tabindex="0" role="region" aria-label="Bank return correlations">'
            f'<table class="correlation"><caption>Bank return correlations over {sessions} sessions</caption>'
            f'<thead><tr><th scope="col">Bank</th>{headers}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')


def risk(c):
    comp=c['components']; rows=[]
    for x in comp:
        raw=pct(x['raw']) if x['feature'] in ['avg_bank_vol_21d','XFN.TO_drawdown_63d'] else number(x['raw'],2)
        rows.append([x['component'],raw+' · '+x['unit'],x['window'],number(x['percentile'])+'th',pct(x['weight'],0),number(x['contribution'])])
    body=metrics([('Contagion risk score',number(c['score'])+'/100'),('Stress regime',c['regime']),('Percentile of historical index',number(c['score_percentile'],0)+'th'),('Available components',str(c['component_coverage']['current'])+'/5')])
    body+=section('saved-composite-score','Reconstruct the score', '<p>Each available indicator is ranked against its own history through the observation date. Its percentile contributes equally to the composite.</p>'+bars([(r['component'],r['contribution'],number(r['contribution'])+' points') for r in comp],20)+table(['Component','Observed value','Window','Stress percentile','Weight','Points'],rows,'Saved score construction'))
    slope=next((x['raw'] for x in comp if x['feature']=='slope_10y_2y'),None)
    body+=f'<div class="callout"><strong>The curve is {"not inverted" if slope is not None and slope>=0 else "inverted"}.</strong><p>The feature uses a 10Y-minus-2Y slope of {number(slope,2)} percentage points. Inversion ranks max(−slope, 0). Tied zero values can have a nonzero percentile, so a non-inverted curve can still contribute index points. This is a ranking convention, not evidence of inversion.</p></div>'
    body+=details('How to interpret the scale and missing inputs',f'<p>The index is not a crisis probability. The historical index percentile ranks the composite itself, a different quantity from the five input ranks. Equal weights and overlapping indicators are modeling choices.</p><p>{c["component_coverage"]["incomplete_history_rows"]} historical rows have fewer than five available components. Early ranks and filled scores must not be interpreted as equally complete evidence. Oil, CAD and node stress do not directly enter the five-component composite.</p>')
    body+=linechart([('Composite index',[r['score'] for r in c['history']])],'Recent market-stress index','0–100 index; '+c['history'][0]['date']+' to '+c['history'][-1]['date'])
    body+=details('Dated score observations',table(['Date','Index','Available components'],[[r['date'],number(r['score']),r['components']] for r in c['history']],f"Last {len(c['history'])} observations"))
    corr = c['correlation']
    banks = list(corr)
    left, right = max(combinations(banks, 2), key=lambda pair: corr[pair[0]][pair[1]])
    body += section('saved-network', 'Which banks moved together?',
                    f'<p>The mean pairwise return correlation was {number(c["mean_correlation"], 2)}. '
                    f'{e(left)} and {e(right)} had the highest pairwise correlation at '
                    f'{number(corr[left][right], 2)}. Strong co-movement reduces diversification across the banks.</p>'
                    + correlation_table(banks, corr, c.get('correlation_lookback', 63))
                    + table(['Bank', 'Node stress'], [[b, number(c['node_stress'][b]) + '/100']
                            for b in sorted(banks, key=lambda b: -c['node_stress'][b])],
                            'Model-derived bank-level stress'))
    body+=details('Transformations, historical sample counts and source dates',table(['Component','Adverse transformation','Transformed value','Historical observations','Feature as of'],[[x['component'],'max(−slope, 0)' if x['feature']=='slope_10y_2y' else 'absolute drawdown' if 'drawdown' in x['feature'] else 'unchanged raw indicator',number(x['transformed'],4),x['history_observations'],c['manifest']['feature_date']] for x in comp],'Feature dates use the stated market/macro availability convention'))
    body += details('How the three pages use correlations',
                    '<p>Risk shows the recent pairwise bank correlations. Scenarios keep positive correlations '
                    'and divide them by total outgoing weight. The CVaR optimizer uses its own longer window '
                    'and weighted connectivity to adjust portfolio risk.</p>')
    return shell(c, 'risk', forward_evidence(c, show_bands=True) + saved_analysis(c, body, 'Frozen score history')
                 + nextlink(c,'scenarios','Explore hypothetical spillovers'))

def decision(c):
    p=c['proposal']; run=c['paper_run']; base=c['manifest']['case_url']; last=c['last_scheduled_target']
    explanation = '<p>' + help_link('cash-explanation', 'Why does the simulation hold cash?', base + 'models#cvar-strategy') + '</p>'
    body=section('saved-review','Frozen research disposition',review(c))
    body+=metrics([('Actual paper value',money(run['metrics']['ending_value'])),('Proposal cash',pct(p['weights'][-1])),('Editorial cash guidance',c['guidance']['cash_text'])])
    body+=f'<p>{ES_DEFINITION} {metric_link(c)}</p>'
    body+=f'<p>Actual holdings are marked through {c["manifest"]["feature_date"]}. The last scheduled target was decided on {last["decision_date"]} for execution on {last["execution_date"]}. The proposal below uses the same paper mandate and actual current holdings as its prior; it is an off-cycle research solve.</p>'
    body+=section('saved-allocation','What changes in the indicative proposal?',table(['Asset','Actual holding','Proposal','Difference','Interpretation','1% trade threshold'],[[r['asset'],pct(r['current']),pct(r['target']),number(0 if abs(r['delta'])<.00005 else r['delta']*100,2)+' pp',r['action'],'Yes' if r['trade_threshold_met'] else 'No' if r['asset']!='cash' else 'Balance'] for r in c['allocation_rows']],'One portfolio and proposal identity across every component'))
    body+='<p class="muted">BUY/SELL describes an indicative difference, not an executed order. Display materiality is 0.10 percentage points; simulated execution ignores risky-asset trades below 1% of pre-trade NAV. Cash is a balance.</p>'
    body+=details('Cost-aware order preview and dated scheduled target',f'<p>At unchanged current marks, estimated transaction costs are {money(p["preview"]["cost"])} at 5 basis points per absolute risky-asset trade. Actual next-close prices will differ.</p>'+table(['Asset','Illustrative notional','Post-cost weight','Last scheduled target'],[[a,money(p['preview']['notionals'][a]),pct(p['preview']['post_cost_weights'][i]),pct(last['weights'][i])] for i,a in enumerate(run['assets'])],'Preview only; not an order submission'))
    body+=section('saved-constraints','Model rules and review guidance',table(['Model constraint','Observed','Limit','Result'],[[r['Constraint'].replace('total financial exposure','modeled financial proxy'),pct(r['Value']),pct(r['Limit']) if isinstance(r['Limit'],(int,float)) else str(r['Limit']),r['Status']] for r in p['constraint_checks']],'Constraints belonging to this proposal')+f'<div class="callout warning"><p>Editorial cash guidance is {e(c["guidance"]["cash_text"])}. Economic bank and issuer exposure is not assessable from the existing proxy alone.</p></div>')
    assets=run['assets']; w=p['weights']; direct=sum(w[assets.index(a)] for a in assets[:6]); xfn=w[assets.index('XFN.TO')]; xiu=w[assets.index('XIU.TO')]
    body+=metrics([('Direct Big Six',pct(direct)),('XFN financial-sector ETF',pct(xfn)),('XIU broad-market ETF',pct(xiu))])
    body+=f'<p>The modeled financial proxy is <strong>{pct(direct+xfn)}</strong>: direct Big Six plus XFN. It excludes XIU look-through and is not full economic bank exposure. Direct single-name caps do not constrain issuer exposure through ETFs.</p>'
    pressure=.45*c['score']/100+.30*p['diagnostics']['graph_density']+.25*p['diagnostics']['average_correlation']; uplift=.4*pressure
    body+=section('worked-review','From observation to a review outcome',f'<ol><li>The {number(c["score"])} index enters the existing regime lookup. Current proposal limits are {pct(p["constraints"]["max_single_name_weight"])} per direct bank, {pct(p["constraints"]["max_bank_exposure"])} financial proxy, and at least {pct(p["constraints"]["min_cash_weight"])} cash.</li><li>The configured graph pressure adds a common {pct(uplift,2)} covariance-entry uplift to the direct-bank block, before additional node factors and PSD projection. It is not a {pct(uplift,2)} volatility increase.</li><li>The joint objective selects {pct(xfn)} XFN, {pct(xiu)} XIU and {pct(w[-1])} cash, using actual holdings as its prior. Current proxy-cap slack is {number((p["constraints"]["max_bank_exposure"]-direct-xfn)*100,2)} percentage points. A binding constraint does not identify its isolated causal contribution.</li><li>Editorial cash guidance and missing ETF look-through determine the review reasons above. Solver status: {e(p["diagnostics"]["status"])}.</li></ol>')
    body+=section('mechanism','Why is this a model proposal, not a mandate?', '<p>The optimizer balances a clipped trailing-return estimate against historical tail loss, covariance, graph terms and turnover, subject to the selected paper constraints. The score informs regime limits and graph treatment. None of those inputs, alone, explains an exact final weight.</p><p>ETFs retain historical market-return risk but are outside the six-bank graph’s explicit node treatment. Controlled comparisons in Models test how much that modeling choice changes this proposal.</p>')
    body+=details('Proposal identity and configuration',f'<p>Proposal: <code>{p["id"]}</code>. As of {p["as_of"]}. Scope: {p["kind"]}.</p><pre>{e(json.dumps(p["configuration"],indent=2))}</pre><p>The former snapshot configuration remains a separate experiment. Its equal-weight prior and different penalties are not this paper portfolio’s next rebalance.</p>')
    body+=f'<div class="actions"><a class="button secondary" href="{base}review">Open printable review brief</a><a class="button secondary" href="{base}models#cvar-strategy">Inspect controlled diagnostics</a></div>'
    archive = f'<div id="september-case">{saved_analysis(c, explanation + body, "Archived CVaR case study")}</div>'
    return shell(c, 'decision', archive + nextlink(c, 'performance', 'Compare historical performance'))


POLICY_LABELS = {
    'stress_rule': 'Stress rule', 'ppo_score': 'PPO with score',
    'ppo_zero': 'PPO without score', 'equal_weight': 'Feasible equal weight',
    'fixed_cash': 'Fixed cash',
}


def period_label(scope):
    if scope == 'all_folds':
        return 'All-period average'
    start, end = scope.split('-')
    return f'{start}–{end[2:]}'


def study_comparison(study, policy, reference):
    return next(row for row in study['summary']['comparisons']
                if (row['policy'], row['reference']) == (policy, reference))


def effect_values(outcome, block, scale, direction=1):
    limits = outcome['intervals'][str(block)]
    return outcome['estimate'] * scale * direction, *sorted(v * scale * direction for v in limits)


def interval_text(values):
    value, lo, hi = values
    return f'{signed(value)} [{signed(lo)}, {signed(hi)}]'


def study_takeaway(study):
    block = study['protocol']['bootstrap']['block_sessions'][0]
    score = study_comparison(study, 'ppo_score', 'ppo_zero')['scopes']['all_folds']
    rule = study_comparison(study, 'ppo_score', 'stress_rule')['scopes']
    average, _, _ = effect_values(rule['all_folds']['daily_es'], block, 10000, -1)
    latest, _, _ = effect_values(rule['2024-2025']['daily_es'], block, 10000, -1)
    score_effect = interval_text(effect_values(score['daily_es'], block, 10000))
    return (f'<p class="snapshot-note">Frozen research · 2020–21, 2022–23 and 2024–25</p>'
            '<p>The simple stress rule cut tail losses more on average, with most of its advantage in 2020–21. '
            f'Its daily expected shortfall was {abs(average):.2f} basis points lower than score-aware PPO’s '
            f'on average. In 2024–25, score-aware PPO had slightly smaller tail losses ({latest:.2f} basis points).</p>'
            f'<p>Adding the score to PPO changed daily expected shortfall by {score_effect} basis points '
            'on average, with the paired 95% interval in brackets.</p>')


def study_period_values(study):
    """Present the published PPO-minus-rule results as rule minus PPO in both metrics."""
    block = study['protocol']['bootstrap']['block_sessions'][0]
    scopes = study_comparison(study, 'ppo_score', 'stress_rule')['scopes']
    periods = [fold['id'] for fold in study['protocol']['folds']] + ['all_folds']
    return [(period, effect_values(scopes[period]['daily_es'], block, 10000, -1),
             effect_values(scopes[period]['annual_net'], block, 100, -1)) for period in periods]


def study_interval_chart(periods):
    from math import ceil

    limit = 10 * max(1, ceil(max(abs(x) for _, es, _ in periods for x in es) / 10))

    def position(value):
        return f'{50 + value / limit * 50:.4f}%'

    entries = []
    for period, (point, lo, hi), annual in periods:
        entries.append(f'''<li class="interval-row">
          <strong>{period_label(period)}</strong>
          <div class="interval-track" aria-hidden="true">
            <span class="interval-range" style="left:{position(lo)};right:{position(-hi)}"></span>
            <span class="interval-point" style="left:{position(point)}"></span>
          </div>
          <span class="interval-value">{interval_text((point, lo, hi))} bp</span>
          <span class="interval-return">Net return {interval_text(annual)} pp</span>
        </li>''')
    return (f'<figure class="study-card"><h3>Tail loss by period</h3>'
            '<p>Stress rule minus PPO with score. Daily expected shortfall in basis points (bp). '
            'Annualized net return in percentage points (pp).</p>'
            '<div class="interval-directions"><span>Favors stress rule</span><span>Favors PPO with score</span></div>'
            f'<div class="interval-axis" aria-hidden="true"><span>−{limit} bp</span><span>0</span><span>+{limit} bp</span></div>'
            f'<ul class="interval-list">{"".join(entries)}</ul>'
            '<figcaption>Points are estimates. Brackets and bars are paired 95% intervals. '
            'Positive net-return differences favor the rule.</figcaption></figure>')


def study_exposure(c):
    records = c.get('ppo_stress_exposure')
    if not records:
        return '', ''
    protocol = c['ppo_stress_study']['protocol']
    low, high = protocol['low_stress_score'], protocol['high_stress_score']
    bands = [('low', f'Low (<{low})'), ('middle', f'Middle ({low} to <{high})'), ('high', f'High (≥{high})')]
    policies = ('stress_rule', 'ppo_score', 'ppo_zero', 'equal_weight')

    def row(policy, period):
        values = [record for record in records if record['policy'] == policy and
                  (period == 'all_folds' or record['fold'] == period)]
        exposure = []
        for band, _ in bands:
            observed = [value[band] for value in values if value[band] is not None]
            exposure.append(pct(mean(observed)) if observed else 'No observations')
        return exposure

    grouped = []
    for policy in policies:
        cells = ''.join(f'<span><small>{e(label)}</small><strong>{value}</strong></span>'
                        for (_, label), value in zip(bands, row(policy, 'all_folds'), strict=True))
        grouped.append(f'<div class="exposure-row"><strong>{POLICY_LABELS[policy]}</strong>{cells}</div>')
    chart = ('<figure class="study-card"><h3>Risky exposure after fills</h3>'
             '<p>Actual share of the portfolio in risky assets after the next-close fill, grouped by the '
             'stress score at the decision close.</p>'
             f'<div class="exposure-grid">{"".join(grouped)}</div>'
             '<figcaption>Each band averages the periods with observations. PPO averages ten seeds per period.</figcaption>'
             '</figure>')
    rows = [[period_label(fold['id']), POLICY_LABELS[policy], *row(policy, fold['id'])]
            for fold in protocol['folds'] for policy in policies]
    return chart, details('Exposure in every period', table(
        ['Period', 'Policy', *(label for _, label in bands)], rows, 'Mean post-fill risky exposure by stress band'))


def ppo_stress_evidence(c):
    study = c.get('ppo_stress_study')
    if not study:
        return ''
    protocol = study['protocol']
    block = protocol['bootstrap']['block_sessions'][0]
    rows = []
    for comparison in study['summary']['comparisons']:
        results = comparison['scopes']['all_folds']
        name = f"{POLICY_LABELS[comparison['policy']]} vs. {POLICY_LABELS[comparison['reference']]}"
        rows.append([name, interval_text(effect_values(results['daily_es'], block, 10000)),
                     interval_text(effect_values(results['annual_net'], block, 100)),
                     comparison['verdict']['evidence'].capitalize()])
    base = e(c['manifest']['case_url'])
    report = GITHUB + '/blob/c474fac/experiments/ppo-stress-observation-v1/run/report.md'
    exposure, exposure_details = study_exposure(c)
    body = (study_takeaway(study) + '<p>' + ES_DEFINITION + '</p>'
            + f'<div class="study-visuals">{study_interval_chart(study_period_values(study))}{exposure}</div>'
            + '<p class="muted">The intervals account for variation across sampled historical dates '
              'with fitted policies held fixed.</p>'
            + exposure_details
            + details('All study comparisons and thresholds',
                      table(['First policy vs. second', 'Daily expected shortfall (bp)', 'Annualized net return (pp)', 'Finding'],
                            rows, 'First policy minus second, paired differences with 95% intervals')
                      + '<p>Negative daily tail-loss differences and positive annualized return differences favor the first policy.</p>'
                      + '<p>The rule met both criteria against feasible equal weight on the point estimates. '
                        'The intervals allow a smaller tail-loss reduction and greater return cost than required.</p>'
                      + f'<p>The study required at least {protocol["meaningful_es_reduction"] * 10000:g} basis points lower '
                        f'daily expected shortfall and allowed up to {protocol["maximum_annual_return_cost"] * 100:g} '
                        f'percentage points of annualized net return forgone. The main intervals use {block}-session blocks.</p>')
            + f'<p class="muted">The comparison used {len(protocol["seeds"])} paired PPO seeds per period. '
              'The latest period overlaps the older backtest. Macro inputs use a lag and the source lacks release vintages.</p>'
            + f'<div class="actions"><a href="{report}">Full v1 report and ledger files</a>'
              f'<a href="{base}ppo-stress-study.json" download>Download v1 estimates and protocol</a>'
            + (f'<a href="{base}ppo-stress-exposure.json" download>Download exact exposure by period</a>' if exposure else '')
            + metric_link(c) + '</div>')
    return section('ppo-stress-study', 'Giving PPO the stress score barely changed its downside', body)


def ppo_fixed_cash_evidence(c):
    study = c.get('ppo_fixed_cash')
    if not study:
        return ''
    base = e(c['manifest']['case_url'])
    block = c['ppo_stress_study']['protocol']['bootstrap']['block_sessions'][0]
    primary = study_comparison(study, 'stress_rule', 'fixed_cash')
    average = primary['scopes']['all_folds']
    es = effect_values(average['daily_es'], block, 10000)
    annual = effect_values(average['annual_net'], block, 100)
    effects = []
    for comp in study['summary']['comparisons']:
        comparison = f"{POLICY_LABELS[comp['policy']]} minus {POLICY_LABELS[comp['reference']]}"
        for period, values in comp['scopes'].items():
            effects.append([comparison, period_label(period),
                            interval_text(effect_values(values['daily_es'], block, 10000)),
                            interval_text(effect_values(values['annual_net'], block, 100))])
    records = study['results']
    exposures = {(row['fold'], row['policy']): row['average_risky_exposure'] for row in records}
    match = []
    for fold, v in study['validation'].items():
        drift = exposures[fold, 'stress_rule'] - exposures[fold, 'fixed_cash']
        match.append([period_label(fold), f"{v['start']} to {v['end']}", pct(v['fixed_cash_target'], 4),
                      pct(v['rule_held'], 4), pct(v['fixed_cash_held'], 4), signed(v['held_gap'], 10000, 3),
                      signed(drift, 100)])
    body = ('<p class="snapshot-note">Frozen follow-up · Same 2020–25 periods</p>'
            '<p><strong>The comparison was inconclusive.</strong> On average, the stress rule’s daily expected '
            f'shortfall was {abs(es[0]):.2f} basis points lower. Its annualized net return was '
            f'{abs(annual[0]):.2f} percentage points higher. The point estimates met both criteria. '
            'The tail-loss interval includes a small increase in loss.</p>'
            + table(['Period', 'Daily expected shortfall (bp)', 'Annualized net return (pp)'],
                    [[period_label(period), interval_text(effect_values(values['daily_es'], block, 10000)),
                      interval_text(effect_values(values['annual_net'], block, 100))]
                     for period, values in primary['scopes'].items()],
                    'Stress rule minus fixed cash, with paired 95% intervals')
            + f'<p>{ES_DEFINITION} Negative tail-loss differences and positive net-return differences favor the rule. '
              'The criteria called for a 10 bp daily tail-loss reduction with at most 2 pp of annualized net return forgone.</p>'
            '<p>Each fixed cash target preserved the rule’s relative risky weights and matched its realized '
            'exposure in the preceding validation year. Risky exposures diverged during evaluation. '
            'Differences can reflect timing, exposure drift and trading costs on these historical paths.</p>'
            + details('Validation cash targets, exposure drift, turnover and benchmark comparisons',
                      table(['Evaluation', 'Validation dates', 'Fixed cash target', 'Rule validation exposure',
                             'Fixed validation exposure', 'Validation gap (bp)', 'Evaluation gap (pp)'],
                            match, 'Realized exposure gaps are rule minus fixed cash')
                      + '<p>Daily turnover is buys plus sells as a share of portfolio value per day.</p>'
                      + table(['Period', 'Policy', 'Risky exposure held', 'Daily turnover', 'Daily ES', 'Annualized net return'],
                              [[period_label(row['fold']), POLICY_LABELS[row['policy']], pct(row['average_risky_exposure'], 2),
                                pct(row['average_daily_turnover'], 2), pct(row['daily_es'], 2), pct(row['annual_net'], 2)]
                               for row in records], 'Evaluation portfolios')
                      + table(['Comparison', 'Period', 'Daily expected shortfall (bp)', 'Annualized net return (pp)'],
                              effects, 'Paired differences with 95% intervals'))
            + f'<div class="actions"><a href="{base}fixed-cash-evidence.json" download>Download exact results, protocol and provenance</a>'
              f'<a href="{base}fixed-cash-results.csv" download>Download portfolio results CSV</a></div>')
    report = GITHUB + '/blob/837465f/experiments/ppo-fixed-cash-v1/run/report.md'
    body += f'<p><a href="{report}">Full follow-up report and ledger files</a></p>'
    return section('fixed-cash-study', 'Did the stress rule’s timing help beyond holding cash?', body)


def performance(c):
    runs = c['benchmarks']
    common = runs['CVaR paper mandate']
    results = c['results']
    base = c['manifest']['case_url']
    body = ppo_stress_evidence(c) + ppo_fixed_cash_evidence(c) + ppo_evidence(c)
    plotted = ['PPO corrected comparator', 'Equal-weight feasible', 'CVaR paper mandate']
    series = [(display_name(name), [x['portfolio_value'] for x in runs[name]['ledger']])
              for name in plotted if name in runs]
    if c.get('zeb_reference'):
        series.insert(1, ('ZEB', [row['portfolio_value'] for row in c['zeb_reference']['ledger']]))
    body += linechart(series, 'Growth of original capital', 'CAD · ' + common['start'] + ' to ' + common['end'])
    body += section('strategy-performance', 'Historical backtest results',
                    '<p>' + e(period_text(results)) + ' Orders fill at the following close.</p>'
                    + table([HEADERS[0], 'Cumulative return', 'Annualized return', 'Annualized volatility', *HEADERS[4:]],
                            formatted_rows(results), 'Matched portfolios after simulated trading costs')
                    + METRIC_DEFINITIONS
                    + f'<p><a href="{c["manifest"]["case_url"]}results.json" download>Download the results and stress windows</a></p>'
                    + details('Metric definitions', '<p>' + e(METRIC_NOTE) + '</p><p>' + metric_link(c) + '</p>'))
    cvar = next(row for row in results['rows'] if row['name'] == 'CVaR portfolio')
    xiu = next(row for row in results['rows'] if row['name'] == 'XIU buy and hold')
    body += details('Why the CVaR portfolio gave up return',
                    f'<p>CVaR averaged {pct(1 - cvar["average_exposure"])} cash over the test. It earned '
                    f'{pct(cvar["cumulative_return"])} and its maximum drawdown was {pct(abs(cvar["max_drawdown"]))}. '
                    f'The broad-market XIU ETF returned {pct(xiu["cumulative_return"])} with a '
                    f'{pct(abs(xiu["max_drawdown"]))} drawdown.</p>'
                    + '<p>' + help_link('cash-explanation', 'Why the optimizer holds cash', base + 'decision') + '</p>')
    focus = [r for r in results['rows'] if r['name'] in ('CVaR portfolio', 'Equal-weight Big Six')
             or (r['seed'] is not None and r['seed'] == results['selected_seed'])]
    stress_rows = []
    for i, window in enumerate(results['windows']):
        for row in focus:
            observed = row['windows'][i]
            recovery = observed['recovery_sessions']
            status = ('Open at test end' if recovery is None else 'No decline' if recovery == 0
                      else f"{recovery} sessions ({observed['recovery_date']})")
            stress_rows.append([window['start'], window['end'], row['name'],
                                pct(observed['average_exposure']), pct(observed['max_drawdown']), status])
    headings = ['Portfolio', 'Avg. invested', 'Max drawdown', 'Recovery']
    if results['windows']:
        index = max(range(len(results['windows'])), key=lambda i: results['windows'][i]['sessions'])
        window = results['windows'][index]
        summary = table(headings, [row[2:] for row in stress_rows if row[0] == window['start']],
                        f"Longest stress window ({window['start']} to {window['end']})")
        body += section('stress-windows', 'What happened when the stress score rose?',
                        summary + '<p>Each window includes consecutive High or Severe decision closes and ends '
                        'after the following return interval. Exposure is the risky weight already held over '
                        'those intervals. Drawdown uses a peak inside the window. Recovery counts trading sessions '
                        'from the trough until that peak is regained.</p>'
                        + details('Every stress window', table(
                            ['First signal', 'Ending close', *headings], stress_rows,
                            'All windows under the existing High or Severe regime rule')))
    execution = c.get('execution', {'cost_bps': 5, 'trade_threshold': .01})
    body+=details('Benchmark construction and comparability',f'<p>All runs use {number(execution["cost_bps"], 0)} basis points per absolute risky-asset trade, a {pct(execution["trade_threshold"], 0)} per-asset trade threshold, next-close execution and zero cash interest. CVaR assesses a target every {common["frequency"]} observations. PPO, equal-weight and development-fixed references assess targets daily. XFN and XIU buy once and hold.</p><p>Equal-weight feasible uses the existing PPO caps. Development-fixed allocation was solved on {c["static_fixed_on"]}, before the final period, then frozen. XFN/XIU buy-and-hold are costed exposure references with different constraints. The fixed reference weights use no final-test outcomes. Targets are constrained; drift, costs and the per-asset trade threshold can leave realized holdings temporarily beyond a target cap. The variability table reports those realized ranges instead of claiming continuous cap compliance.</p>'+table(['Asset','Development-fixed target'],[[a,pct(w)] for a,w in zip(common['assets'],c['static_weights'])],'Weights fixed before final evaluation'))
    body+=saved_analysis(c, table(
        ['Asset','Actual weight','Last scheduled target'],
        [[a,pct(w),pct(c['last_scheduled_target']['weights'][i])]
         for i,(a,w) in enumerate(zip(common['assets'],c['actual_weights']))],
        'Saved holdings and last scheduled target'), 'Frozen portfolio holdings')
    variable=[]
    for name,r in runs.items():
        if name not in ['CVaR paper mandate','PPO corrected comparator','Equal-weight feasible','Development-fixed allocation']: continue
        for measure,d in r['variability'].items():
            if measure=='individual_std_pp': continue
            variable.append([display_name(name),measure.replace('_',' '),pct(d['mean']),pct(d['min']),pct(d['max']),number(d['std_pp'],3)+' pp',pct(r['metrics']['average_turnover'],2)])
    body+=section('risk-activity','Did the allocations actually change?',table(['Run','Measure','Mean','Minimum','Maximum','Level std. dev.','Mean daily turnover'],variable,'Exposure variability includes original cash-only starting state'))
    after=[]
    for name,r in runs.items():
        if name not in ['PPO corrected comparator','Equal-weight feasible']:continue
        import statistics
        values=[sum(w[:7]) for w in r['weights'][1:]]
        after.append([display_name(name),pct(statistics.mean(values)),number(statistics.pstdev(values)*100,3)+' pp',pct(max(values)),len(values)])
    body+=details('Exclude the initial cash-only observation',table(['Run','Mean financial proxy','Level std. dev.','Maximum realized proxy','Post-initial observations'],after,'Same saved holdings; a separate diagnostic removes the initial all-cash state'))
    body+=details('Individual allocation variability',table(['Run','Asset','Weight-level standard deviation'],[[display_name(name),a,number(v,3)+' pp'] for name,r in runs.items() for a,v in r['variability']['individual_std_pp'].items() if name in ['CVaR paper mandate','PPO corrected comparator','Equal-weight feasible','Development-fixed allocation']],'Variability includes the original cash-only state'))
    body+=details('Dated portfolio values',table(['Date']+[display_name(n) for n in runs],[[row['date']]+[money(r['ledger'][i]['portfolio_value']) for r in runs.values()] for i,row in enumerate(common['ledger'])],'Every common-period observation, CAD'))
    body+=details('Recent CVaR simulated transactions',table(['Execution close','Decision close','Asset','Signed notional','Cost','Pre-trade weight','Target'],[[t['date'],t['decision_date'],t['asset'],money(t['notional']),money(t['cost']),pct(t['pre_weight']),pct(t['target_weight'])] for t in reversed(c['paper_run']['trades'][-25:])],'Observed trades; not causal explanations'))
    body+=details('Metric definitions and exact dated returns',f'<p>Cumulative return and CAGR use original capital, including initial costs. Volatility is population daily standard deviation × √252. Sharpe uses a zero risk-free rate. Undefined ratios are N/A. Daily historical CVaR is the negative mean of returns at or below their fifth percentile.</p><p>The legacy Sortino variant divides mean return by the standard deviation of negative returns only; it is not standard root-mean-square downside deviation. Days below original capital is not time below a previous peak.</p><p><a href="{c["manifest"]["case_url"]}case.json" download>Download every dated NAV, daily return, target, trade and metric</a>.</p>'+table(['Run','CAGR','Daily CVaR 95%','Legacy Sortino variant','Days below original capital'],[[display_name(n),pct(r['metrics']['cagr']),pct(r['metrics']['daily_cvar_95']),number(r['metrics']['legacy_sortino_variant'],2),r['metrics']['days_below_original_capital']] for n,r in runs.items()],'Definitions apply to these new method-version runs'))
    body+=section('legacy','Earlier evaluation','<p>The archived comparison used different dates, execution timing and a PPO training boundary that could not be verified.</p>'+f'<a href="{c["manifest"]["case_url"]}legacy-evidence.json" download>Download preserved legacy run evidence</a>')
    return shell(c, 'performance', body + nextlink(c,'review','Read the saved review brief'))

def models_page(c):
    p=c['proposal'];base=c['manifest']['case_url'];body=section('cvar-strategy','CVaR: an allocation proposal under a stated mandate', '<p>Inputs are return history, covariance, graph metrics, the market-stress score and actual prior holdings. Output is a constrained allocation. Its role is to propose a research portfolio; the review process can still hold that proposal.</p>'+metrics([('Clipped trailing return estimate',pct(p['expected_return'])),('Historical daily CVaR 95%',pct(p['daily_cvar_95'])),('Tail observations',str(p['tail_count'])+' / '+str(p['sample_count']))])+f'<p>The return input blends a short and a longer trailing average and clips individual estimates before optimization. This is a model-derived input. The current-target CVaR applies fixed weights to {p["sample_count"]} observed returns. Performance evaluates the rebalanced strategy over the historical test.</p>')
    body+=table(['Graph diagnostic','XFN','XIU','Cash','Daily CVaR'],[[r['name'],pct(r['weights'][6]),pct(r['weights'][7]),pct(r['weights'][8]),pct(r['daily_cvar_95'])] for r in c['diagnostics']],'Same inputs, mandate and prior holdings; only the identified graph mechanism changes')
    body+='<p class="muted">These controlled model comparisons test sensitivity to explicit graph treatment. They do not identify economic causality or establish an additive allocation explanation. ETF ordinary return/covariance risk remains present.</p>'
    body+=section('sensitivity','Risk-preference sensitivity',table(['Risk aversion','Annual return estimate','Annual volatility estimate','Daily CVaR','Cash'],[[r['risk_aversion'],pct(r['expected_return']),pct(r['volatility']),pct(r['daily_cvar_95']),pct(r['weights'][-1])] for r in c['sensitivities']],f"Independent solves with the same prior. The proposal uses risk aversion {p['configuration']['risk_aversion']:g}"))
    body+=details('Alternative configuration and covariance interpretation',f'<p>The former snapshot is retained separately: risk aversion 7, CVaR penalty 9, node penalty 0.9, turnover penalty 0.15, equal-weight prior, 20% direct-bank cap, 70% proxy cap and 5–60% cash.</p><p>Its current cash is {pct(c["alternative"]["weights"][-1])}; it does not replace the primary paper-mandate proposal.</p><p>Graph pressure = 0.45 × score/100 + 0.30 × density + 0.25 × average absolute correlation. At strength 0.40 this multiplies direct-bank covariance entries by 1 + 0.40 × pressure, with additional per-bank factors and a positive-semidefinite projection. A covariance uplift is not the same percentage increase in volatility.</p>')
    cvar_body = body
    body=section('rl-strategy','How the PPO allocation agents learned', '<p>The policy observes 21 sessions of asset returns, market features and current holdings. It learns with simulated rewards and uses the same next-close ledger in the evaluation.</p>')
    if c['ppo']:
        m=c['ppo'];body+=table(['Seed','Completed steps','Validation reward','Final-test ending wealth','Final-test drawdown','Selection'],[[r['seed'],r['completed_steps'],number(r['validation_reward'],6),money(r['test_metrics']['ending_value']),pct(r['test_metrics']['max_drawdown']),'Validation-selected' if r['seed']==m['selected_seed'] else 'Reported comparator'] for r in m['candidates']],'All seeds; checkpoint selected before final-test outcomes were inspected')
        body+=f'<p>Training requested {m["identity"]["requested_steps"]:,} steps per seed. The table shows the completed steps after the final rollout in each run.</p>'
        body+=details('Exact observations and training provenance',f'<p>The composite score is {"included" if m["risk_inputs"]["composite_score"] else "not explicitly included"} among these forty features. Returns can convey market stress indirectly. There is no claim that the policy explicitly reads graph centrality.</p><pre>{e(json.dumps(m["schema"],indent=2))}</pre><p>Model identity: <code>{m["id"]}</code>. Feature order and asset order are validated, not inferred from matching dimensions.</p>')
    else:body+='<div class="callout warning"><p>No compatible corrected PPO evaluation is attached to this case. The legacy policy is not substituted.</p></div>'
    body+=details('What the reward terms actually encourage','<p>Return, drawdown and turnover depend on the portfolio path. The volatility input is cross-sectional dispersion of asset returns. Contagion and stress use the same market score and are identical across actions at a given state. Moving to cash does not directly reduce those market-level terms.</p>'+table(['Term','Coefficient','Allocation-dependent at a fixed market state?'],[['Portfolio return',1,'Yes'],['Asset-return dispersion',-.20,'No'],['Absolute drawdown',-.30,'Path-dependent'],['Risky-asset turnover',-.02,'Yes'],['Market contagion score / 100',-.15,'No'],['Same market score / 100',-.10,'No'],['Excess return versus XFN',.25,'Yes']],'Reward design retained; no silent holdings-weighted penalty introduced'))
    if c.get('reward_diagnostic'):
        reward=c['reward_diagnostic']
        body+=details('Worked reward decomposition for alternative queued allocations',f'<p>Fixed observed market state on {reward["date"]}; same prior holdings and peak. Under next-close timing, target changes affect this step through execution costs/turnover; new holdings cannot earn its already-observed market move.</p>'+table(['Queued target','Return','Dispersion','Drawdown','Turnover','Contagion','Stress','Excess','Total'],[[r['action']]+[number(r['terms'][k],6) for k in ['return','dispersion','drawdown','turnover','contagion','stress','excess']]+[number(r['total'],6)] for r in reward['rows']],'Each cell is its weighted reward contribution; identical market terms are visible'))
    ppo_body = body
    classifier = c['classifier']
    protocol = classifier['protocol']
    body = section('validation', 'Can a classifier improve on carrying the score forward?',
                    f'<p>The target is the contagion risk score {protocol["horizon_observations"]} observations ahead. '
                    f'A positive label means the future score meets the {number(protocol["label_quantile"] * 100, 0)}th '
                    'percentile of training outcomes. The test compares one model and simple baselines on the same dates.</p>')
    if classifier:
        body+=table(['Model / baseline','AUROC','Average precision','Precision','Recall','Positive prevalence'],[[n,number(m['auroc'],3),number(m['average_precision'],3),pct(m['precision']),pct(m['recall']),pct(m['prevalence'])] for n,m in classifier['test'].items()],'Final-test results on identical eligible observations')
        rf=classifier['test'][classifier['selected_model']];pers=classifier['test']['Current-score persistence'];word='does not beat' if rf['average_precision']<=pers['average_precision'] else 'beats'
        body+=f'<div class="callout"><p>The validation-selected {e(classifier["selected_model"].lower())} {word} current-score persistence on final-test average precision. A high AUC alone does not establish incremental value.</p></div>'
        body+=details('Evaluation dates, label coverage and confusion counts',table(['Partition','Feature start','Feature end','Last label outcome','Rows'],[[n,r['start'],r['end'],r['last_outcome'],r['count']] for n,r in classifier['partitions'].items()],'Chronological partitions with crossing labels purged')+f'<p>Training-only threshold: {number(classifier["threshold"],3)}. {classifier["excluded_unavailable_or_incomplete"]} rows excluded for incomplete features or unavailable future outcomes; {classifier["purged_boundary_rows"]} more removed at partition boundaries. Decision threshold stays 0.50. No preprocessing fits final-test data.</p>'+table(['Model','TN','FP','FN','TP'],[[n]+m['confusion_matrix_tn_fp_fn_tp'] for n,m in classifier['test'].items()],'Actual final-test confusion counts')+table(['Development validation period','Model','AUROC','Average precision'],[[f['validation_start']+' → '+f['validation_end'],n,number(m['auroc'],3),number(m['average_precision'],3)] for f in classifier['development_folds'] for n,m in f['metrics'].items()],'Expanding development folds, outside the final test'))
    summary = f'<p class="callout">{e(classifier_takeaway(c["results"]))}</p>'
    methodology = section('score-method', 'The live contagion score', SCORE_EXPLANATION
                          + f'<p><a href="{base}risk#forward-test">See five-session outcomes by starting stress</a></p>')
    comparison = section('comparison', 'Portfolio evidence', f'<a href="{base}performance#ppo-results">View matched historical results and every PPO seed</a>')
    secondary = details('CVaR optimization research', cvar_body)
    return shell(c, 'models', summary + methodology + body + ppo_body + comparison + secondary)

def scenarios_page(c: dict) -> str:
    """Render the documented shock and controls for exploring the saved network."""
    data = c['scenarios']
    initial, final = data['default_path'][0], data['default_path'][-1]
    default = data['default']
    base = c['manifest']['case_url']
    initial_mean = sum(initial) / len(initial)
    final_mean = sum(final) / len(final)
    cap_count = sum(value >= data['cap'] for value in final)
    multiplier = (data['persistence'] + data['spillover']) ** data['steps']
    options = ''.join(f'<option{" selected" if name == default else ""}>{e(name)}</option>'
                      for name in data['presets'])
    body = f'''<div class="controls" id="scenario-controls" hidden>
      <label class="control">Scenario preset<select id="scenario-preset">{options}</select></label>
      <label class="control">Severity <output id="severity-label" for="severity">100%</output>
        <input id="severity" name="severity" type="range" min="50" max="150" step="10" value="100">
      </label>
      <button id="scenario-reset" class="secondary">Reset scenario</button>
      <button id="copy-scenario" class="secondary">Copy scenario link</button>
    </div>
    <p id="scenario-status" class="status" role="status" aria-live="polite">{e(default)} at 100% severity.</p>
    <div class="metrics">
      <div class="metric"><span>Initial mean intensity</span><strong id="initial-mean">{number(initial_mean)}</strong></div>
      <div class="metric"><span>Final mean intensity</span><strong id="final-mean">{number(final_mean)}</strong></div>
      <div class="metric"><span>Banks at cap</span><strong id="cap-count">{cap_count} / {len(final)}</strong></div>
    </div>'''
    rows = zip(data['banks'], final, data['uniform_path'][-1], data['isolated_path'][-1], strict=True)
    body_rows = ''.join(
        f'<tr><th scope="row">{e(bank)}</th><td>{signed(end - uniform, decimals=1) if abs(end-uniform) >= .05 else "0.0"}</td>'
        f'<td>{number(end)}</td><td>{number(uniform)}</td><td>{number(isolated)}</td></tr>'
        for bank, end, uniform, isolated in rows)
    results = f'''<p>Both runs use the same starting shock, severity and propagation settings. A positive difference
      means the observed network gives the bank more simulated stress than equal links.</p>
    <div class="table-wrap" tabindex="0" role="region" aria-label="Scenario results">
      <table><caption id="scenario-caption">{e(default)} at 100% severity</caption>
        <thead><tr><th scope="col">Bank</th><th scope="col">Observed minus equal (points)</th>
          <th scope="col">Observed network</th><th scope="col">Equal links</th><th scope="col">No spillover</th></tr></thead>
        <tbody id="scenario-rows">{body_rows}</tbody>
      </table>
    </div><p id="leader-note"></p><p id="step-example"></p>'''
    body += section('transmission', 'Final simulated stress intensity (0–100 points)', results)
    body += section('assumptions', 'What drives the result?',
                    f'<p>The recurrence runs for {data["steps"]} abstract steps. When every bank sends the full '
                    f'configured spillover and no bank hits the cap, total intensity ends at '
                    f'{number(multiplier, 3)} times its starting level. The network redistributes intensity among banks.</p>'
                    '<p>Equal links give every peer the same weight. The no-spillover run lets each bank retain only its own '
                    'stress. The results are model-derived intensity scores. The allocator and the historical backtest use '
                    'their own inputs.</p>')
    body += details('Exact recurrence and preset intensities',
                    f'<p>The network uses positive correlations over {data["lookback"]} sessions. It excludes self-links '
                    f'and normalizes outgoing weights to sum to one when any link exists. Each step retains '
                    f'{pct(data["persistence"], 0)} of a bank’s prior stress and channels {pct(data["spillover"], 0)} '
                    f'of a peer’s prior stress through its outgoing weights. Intensities are bounded by zero and '
                    f'{data["cap"]}.</p><div id="scenario-paths"></div>'
                    + table(['Bank', *data['presets']],
                            [[bank, *(v[i] for v in data['presets'].values())]
                             for i, bank in enumerate(data['banks'])], 'Starting intensity assumptions'))
    body += f'<p><a id="scenario-review" class="button secondary" href="{base}review">Open the review brief</a></p>'
    body += ('<script id="scenario-data" type="application/json">' + json.dumps(data).replace('<', '\\u003c')
             + '</script>' + f'<script type="module" src="{base}assets/scenario.js"></script>')
    return shell(c, 'scenarios', saved_analysis(c, body, 'Explore the frozen network'))


def research(c):
    m=c['manifest'];p=c['provenance'];base=m['case_url'];rows=[]
    for key in ['market','macro']:
        source=p[key]
        for series,date in source['quality']['last_observation'].items(): rows.append([source['provider'],series,date,source['retrieved_at']])
    saved=section('saved-data','Inputs to the saved case', '<p>The saved inputs carry the provider retrieval dates and file hashes. Market sessions with incomplete closes for any portfolio asset are excluded.</p>'+table(['Provider','Series','Last observed date','Retrieved UTC'],rows,'Observation dates differ from retrieval, feature and publication dates')+f'<p>Feature date: {m["feature_date"]}. Build time: {m["generated_at"]}. Tradable prices are not forward-filled; incomplete sessions are excluded. Macro observations are forward-aligned with an explicit one-market-session delay. Actual historical release timestamps remain unavailable.</p>')
    saved+=details('Completeness, staleness and source adjustments',f'<p>{len(p["quality"]["incomplete_dates"])} market dates lacked a required tradable or VIX observation and were excluded. At the feature cutoff, the oldest aligned macro observation was {p["macro_age_days_latest"]} calendar days old. Historical release timestamps remain unavailable.</p><p>Yahoo Finance Close is requested with auto_adjust=True. Vendor split/dividend adjustments are used; dividends are not separately credited. Portfolio prices are treated as CAD. USD oil, VIX and CAD/USD are contextual features, not USD portfolio holdings. Housing, CDS and ETF holdings templates are unused.</p><pre>{e(json.dumps(p["quality"]["missing_counts"],indent=2))}</pre>')
    agents = section('agents', 'Where the agents are used',
                     '<h3>Live data refresh agent</h3>' + AGENT_STEPS +
                     f'<h3>Historical PPO allocation agents</h3><p>The policies trained offline and generated '
                     'portfolio weights over the held-out backtest. The site publishes each seed’s results, with the '
                     'validation-selected seed identified in the comparison.</p>'
                     f'<p><a href="{base}performance#ppo-results">See the PPO test results</a></p>')
    body=agents+saved_analysis(c, saved, 'Frozen source observations')
    body+=section('methodology','Which calculation answers which question?',table(['Mechanism','Question','Feeds the current proposal?'],[['Contagion risk score','How elevated are five historical market indicators?','Yes: regime rules and graph adjustment'],['Return-correlation graph','How closely do bank returns move?','Optimizer uses its own configured graph'],['CVaR optimizer','What allocation balances its objective under this mandate?','It generates the proposal'],['Scenario recurrence','What follows from an assumed shock and network?','No'],['Supervised classifier','Can future score rankings improve on persistence?','No'],['PPO historical comparator','Does a trained policy add evidence over simple allocations?','No'],['Bank attractiveness / standalone heuristic','What does an independent scoring rule suggest?','No']],'Actual computational dependencies'))
    body += section('glossary', 'Glossary', table(['Term', 'Meaning'], [
        ['Contagion', 'Stress spreading between institutions. This study measures shared stock-price moves and explores hypothetical transmission.'],
        ['Regime', 'A band of the contagion risk score. Higher bands tighten the limits on portfolio exposure.'],
        ['CVaR', 'Conditional value at risk, also called expected shortfall. It measures the average loss in the tail of a return distribution.'],
        ['PPO', 'Proximal policy optimization. This reinforcement learning algorithm trains an allocation policy against a specified reward.'],
        ['Drawdown', 'The percentage loss from a previous portfolio high. Recovery ends when the portfolio regains that high.']
    ], 'Terms used in the research'))
    source = GITHUB + '/blob/1b78cb0/'
    body += section('portfolio-metric-formulas', 'Portfolio metric formulas',
        METRIC_DEFINITIONS
        + '<p>Maximum drawdown is the minimum of value divided by its running peak, minus one. The site shows the '
          'loss magnitude. Annualized volatility is the population standard deviation of daily returns multiplied '
          'by the square root of 252. Turnover divides absolute risky-asset trades by pre-trade portfolio value.</p>'
        + '<p>The older backtest averages the losses at or below the fifth percentile of daily returns and includes '
          'its initial cash-only row. The CVaR lab applies the same percentile cutoff to historical daily returns '
          'implied by the proposed weights. The matched PPO and fixed-cash studies take the worst ceiling of 5% '
          'of close-to-close net returns. Their first actual interval includes the initial fill costs.</p>'
        + '<p>Cumulative return is ending value divided by starting capital minus one. Annualized net return '
          'compounds returns on a scale of 252 trading intervals per year. One basis point is 0.01 percentage points.</p>'
        + f'<div class="actions"><a href="{source}src/research/execution.py#L75">Historical backtest formulas</a>'
          f'<a href="{source}src/portfolio/cvar_optimizer.py#L33">CVaR lab formula</a>'
          f'<a href="{source}src/research/ppo_stress_study.py#L100">Matched study return and tail formulas</a></div>')
    body+=section('limitations','What the evidence cannot establish?', '<ul><li>Observed return correlations do not identify funding, counterparty or balance-sheet contagion.</li><li>ETF look-through is unavailable. Economic bank/issuer exposure remains unassessable.</li><li>Editorial guidance is not an optimized or empirically validated investment mandate.</li><li>Historical adjusted data lacks a complete vintage/release-time archive.</li><li>Zero cash interest, simplified 5-basis-point costs and next-close execution omit taxes, market impact and liquidity/slippage.</li><li>PPO retains allocation-independent market-risk reward terms; its architecture does not establish tactical value.</li><li>The classifier predicts the site’s own score, not bank failure or profitable timing.</li><li>Final-test coverage is one historical period, not evidence of future robustness.</li></ul>')
    body+=section('reproduce','Reproduce the same review', f'<p>Snapshot <code>{m["snapshot_id"]}</code> fixes the evidence used by the research pages and brief. Downloads include exact weights, dates, model identities, labels and NAV histories.</p><div class="actions"><a class="button secondary" href="{base}case.json" download>Case evidence JSON</a><a class="button secondary" href="{base}review.md" download>Review brief Markdown</a><a class="button secondary" href="{base}legacy-evidence.json" download>Legacy evidence</a></div>'+details('Source and artifact identities',f'<pre>{e(json.dumps(m,indent=2))}</pre><p>The source revision identifies the base commit; the source-tree hash additionally identifies the reviewed working implementation. Trained artifact and input hashes are preserved in the case evidence.</p>'))
    body+=section('references','Methods and owner operation', '<p>Yahoo Finance supplies adjusted prices and Bank of Canada Valet supplies macro observations. The update button fetches both sources and recalculates the current model-derived view. The saved case and its historical portfolio comparison stay available for reproduction.</p><div class="footer-links">'+''.join(f'<a href="{base}{name}" download>{label}</a>' for name,label in [('methodology.md','Current methodology'),('model-card.md','Current model card'),('interview-prep.md','Interview walkthrough'),('implementation-log.md','Change classification'),('verification.md','Verification record')])+'</div>')
    return shell(c, 'research', body)

def brief_markdown(c):
    m=c['manifest'];top='; '.join(f'{x["component"]}: {x["contribution"]:.1f} points' for x in c['components'][:3])
    r=c['benchmarks']['CVaR paper mandate'];p=c['proposal']
    return f'''# Northern Signal — research review\n\nCase: {m['snapshot_id']}\nFeatures through: {m['feature_date']}\nSource status: {m['source_status']}; historical release timestamps incomplete.\n\n## Question\nDoes the evidence support this indicative allocation under the existing paper mandate?\n\n## Observation\nContagion risk score: {c['score']:.1f}/100, not a crisis probability.\nLargest contributions: {top}.\n\n## Proposal and holdings\nProposal: {p['id']}; actual prior holdings and existing CVaR paper configuration.\nActual paper cash: {c['actual_weights'][-1]:.1%}; proposal cash: {p['weights'][-1]:.1%}.\nEditorial cash guidance: {c['guidance']['cash_text']}.\n\n## Review disposition\n{c['review']['status']}\n{chr(10).join('- '+x for x in c['review']['reasons'])}\nEconomic bank/issuer exposure: not assessable without dated ETF look-through.\nThis is not investment approval.\n\n## Historical evidence\nCorrected next-close comparison: {r['start']} to {r['end']}.\nCVaR ending wealth: {money(r['metrics']['ending_value'])}; maximum drawdown: {pct(r['metrics']['max_drawdown'])}.\nCompare PPO and development-fixed / equal-weight allocations on the Performance page.\nThe classifier predicts future composite-score rankings, not profitable timing.\n\n## What could change the review?\n{chr(10).join('- '+x for x in c['review']['next_evidence'])}\n\n## Supporting sensitivities\nScenarios do not condition the optimizer. A selected scenario can be attached to the on-screen brief with its exact URL parameters.\n\n## Reproduction\nPinned case: {m['case_url']}\nExact weights, labels, histories and hashes: case.json\n'''

def brief(c):
    body=f'<div class="actions no-print"><button id="print-brief">Print / save PDF</button><a class="button secondary" href="{c["manifest"]["case_url"]}review.md" download>Download brief</a></div>'+case_takeaway(c)+review(c)
    body+=section('brief-observation','Observation and proposal',f'<p>The score is {number(c["score"])} / 100. '+e('; '.join(f'{x["component"]} contributes {x["contribution"]:.1f} points' for x in c['components'][:3]))+'.</p>'+table(['Asset','Actual','Indicative proposal'],[[a,pct(c['actual_weights'][i]),pct(c['proposal']['weights'][i])] for i,a in enumerate(c['benchmarks']['CVaR paper mandate']['assets'])],'One proposal, existing paper mandate'))
    body+=section('brief-evidence','Historical comparison',table(['Run','Ending wealth','Max drawdown'],[[display_name(n),money(r['metrics']['ending_value']),pct(r['metrics']['max_drawdown'])] for n,r in c['benchmarks'].items()],'Corrected same-period next-close simulations'))
    body+=section('brief-next','What would change this conclusion?','<ul>'+''.join('<li>'+e(x)+'</li>' for x in c['review']['next_evidence'])+'</ul><p>Historical macro release timestamps and economic ETF exposure remain incomplete. Scenarios and classifier results are separate supporting experiments.</p><div id="attached-scenario" class="callout" hidden></div>')
    body+='<script id="scenario-data" type="application/json">'+json.dumps(c['scenarios']).replace('<','\\u003c')+'</script>'+f'<script type="module" src="{c["manifest"]["case_url"]}assets/scenario.js"></script>'
    return shell(c, 'decision', body, brief=True)

def render_case(case_path: str | Path, output: str | Path = 'build/current') -> Path:
    """Render a complete static release from one prepared case file."""
    payload = Path(case_path).read_bytes()
    c = json.loads(payload)
    verify_case_evidence(c)
    output = Path(output)
    sid = c['manifest']['snapshot_id']
    from src.research.publication import release_transaction
    with release_transaction(output,sid) as staging:
        if (output/'snapshots').exists(): shutil.copytree(output/'snapshots',staging/'snapshots')
        dest=staging/'snapshots'/sid
        # Existing identities are never overwritten. A changed renderer has a new source hash/case ID.
        previous=dest if dest.exists() else None
        fresh=staging/'new-case';fresh.mkdir()
        renderers={'overview':overview,'risk':risk,'decision':decision,'performance':performance,'scenarios':scenarios_page,'models':models_page,'research':research,'review':brief}
        for name,fn in renderers.items():
            html=fn(c).replace(' — ', ', ');filename='index.html' if name=='overview' else name+'.html'
            (fresh/filename).write_text(html);(staging/filename).write_text(html)
        shutil.copytree(Path(__file__).with_name('assets'),fresh/'assets')
        (fresh / 'case.json').write_bytes(payload)
        if 'live_snapshot' in c:
            write_json(fresh/'market-snapshot.json', c['live_snapshot'])
        write_json(fresh/'legacy-evidence.json',c['legacy'])
        if 'results' in c:
            write_json(fresh/'results.json', c['results'])
        if 'ppo_stress_study' in c:
            write_json(fresh/'ppo-stress-study.json', c['ppo_stress_study'])
        if 'ppo_stress_exposure' in c:
            write_json(fresh/'ppo-stress-exposure.json', c['ppo_stress_exposure'])
        if 'ppo_fixed_cash' in c:
            evidence = c['ppo_fixed_cash']
            write_json(fresh/'fixed-cash-evidence.json', {key: value for key, value in evidence.items() if key != 'results_csv'})
            (fresh/'fixed-cash-results.csv').write_text(evidence['results_csv'])
        (fresh/'review.md').write_text(brief_markdown(c).replace(' — ', ', '))
        for source,target in [('reports/methodology.md','methodology.md'),('reports/model_card.md','model-card.md'),('docs/interview-prep.md','interview-prep.md'),('docs/implementation-log.md','implementation-log.md'),('docs/verification.md','verification.md')]:
            shutil.copyfile(source,fresh/target)
        if previous:
            if tree_hashes(previous)!=tree_hashes(fresh): raise ValueError('Refusing to rewrite a pinned case')
            shutil.rmtree(fresh)
        else:
            dest.parent.mkdir(parents=True,exist_ok=True);fresh.rename(dest)
        write_json(staging/'publication-catalog.json',{'schema_version':1,'snapshot_id':sid,'files':{str(p.relative_to(staging)):digest(p) for p in sorted((staging/'snapshots').rglob('*')) if p.is_file()}})
        write_json(staging/'snapshot-manifest.json',c['manifest'])
        validate_site(staging)
    print('Rendered complete case:',output,sid,flush=True)
    return output

def tree_hashes(path):
    return {str(p.relative_to(path)):digest(p) for p in Path(path).rglob('*') if p.is_file()}

class _PageLinks(HTMLParser):
    """Collect local resource references and fragment targets in one pass."""

    def __init__(self, html: Path) -> None:
        super().__init__()
        self.links: list[str] = []
        self.anchors: set[str] = set()
        self.feed(html.read_text())

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for name, value in attrs:
            if not value:
                continue
            if name in ('href', 'src'):
                self.links.append(value)
            elif name == 'id':
                self.anchors.add(value)


def validate_site(root: str | Path) -> bool:
    """Validate resources for the full archive and fragments for the current case."""
    root = Path(root).resolve()
    manifest = json.loads((root / 'snapshot-manifest.json').read_text())
    active = root / manifest['case_url'].strip('/')
    documents = {path: _PageLinks(path) for path in root.rglob('*.html')}
    for page, parser in documents.items():
        for link in parser.links:
            url = urlsplit(link)
            if url.scheme or url.netloc:
                continue
            path = unquote(url.path)
            if not path:
                target = page
            elif path.startswith('/'):
                target = root / path.lstrip('/')
            else:
                target = page.parent / path
            target = target.resolve()
            if not target.is_relative_to(root):
                raise ValueError(f'Broken local link in {page.name}: {link}')
            candidates = (target, target.with_name(target.name + '.html'), target / 'index.html')
            found = next((candidate for candidate in candidates if candidate.is_file()), None)
            if found is None:
                raise ValueError(f'Broken local link in {page.name}: {link}')
            if (url.fragment and found.suffix == '.html' and page.parent in {root, active}
                    and unquote(url.fragment) not in documents[found].anchors):
                raise ValueError(f'Broken fragment in {page.name}: {link}')
    return True
