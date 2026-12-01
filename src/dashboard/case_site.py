"""Static presentation of saved research artifacts. No downloads, fits or solves."""
from html import escape as e
from html.parser import HTMLParser
import json
import shutil
from itertools import combinations
from pathlib import Path
from urllib.parse import unquote, urlsplit
from .results_view import HEADERS, METRIC_NOTE, classifier_takeaway, display_name, findings, formatted_rows, period_text
from src.research.provenance import digest, verify_case_evidence, write_json
PAGES=['overview','risk','scenarios','models','decision','performance','research']
LABELS={'overview':'Overview','risk':'Risk','decision':'Decision','performance':'Performance','scenarios':'Scenarios','models':'Models','research':'Research'}
COLORS=['#006d68','#985b20','#4857a4','#984470','#527241','#6b6260']
PAGE_TITLES = {
    'overview': ('Canadian bank stress', 'Track the Big Six and review how a simulated portfolio responds to market stress.'),
    'risk': ('Market stress', 'See which indicators drive the stress score and which bank stocks move together.'),
    'decision': ('Portfolio decision', 'Compare the simulated holdings with the proposed allocation and check it against the portfolio rules.'),
    'performance': ('Portfolio performance', 'Track the CVaR paper portfolio and compare strategies over the shared historical test period.'),
    'scenarios': ('Shock scenarios', 'Test how a hypothetical shock spreads through the bank return network.'),
    'models': ('Models and validation', 'Inspect the CVaR allocation rules, reinforcement learning comparison and stress forecasts.'),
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
        title = 'Research review brief'
        disposition = c['review']['status'].split(' — ')[0].lower()
        subtitle = f'The saved proposal is {disposition} under the stated cash guidance.'
    slots = LIVE_HEADINGS.get(page, ())
    live_content = ''.join(
        f'<section id="{anchor}" class="live-section"><h2>{heading}</h2><div data-live-section="{anchor}"></div></section>'
        for anchor, heading in zip(slots[::2], slots[1::2], strict=True)
    )
    toolbar = f'''<section class="update-box" aria-label="Market data refresh agent" hidden>
      <div class="update-row">
        <div>
          <p class="agent-label">Data refresh agent</p>
          <strong id="live-session">Awaiting provider check</strong>
        </div>
        <button id="check-update">Check for updated data</button>
      </div>
      <p class="status" id="update-status" role="status" aria-live="polite"></p>
      <details id="agent-evidence">
        <summary>How the agent works</summary>
        <div class="detail-body">
          <p>The agent queries Yahoo Finance and Bank of Canada Valet, verifies complete adjusted closes and lagged macro inputs, and reruns the stress score, network and CVaR simulation. It uses fixed Python rules and public data, with no language model or API key.</p>
          <div id="agent-receipt"></div>
          <p><a href="{base}research#data">Inspect observation dates and source files</a></p>
        </div>
      </details>
    </section>
    <noscript><p class="callout">Enable JavaScript to check the data providers. The dated research remains available below.</p></noscript>
    <div id="live-results" hidden>{live_content}</div>''' if live else ''
    if not live and not brief:
        body = ''.join(f'<span id="{anchor}"></span>' for anchor in slots[::2]) + body
    snapshot_note = (f'<p class="snapshot-note">Saved review · {e(manifest["feature_date"])}</p>'
                     if brief else '')
    return f'''<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <meta name="description" content="Canadian bank stress, simulated portfolios and historical evidence.">
  <title>{e(title)} | Northern Signal</title>
  <link rel="stylesheet" href="{base}assets/review.css">
</head>
<body data-page="{page}" data-case-url="{base}" data-snapshot="{e(manifest['snapshot_id'])}" data-feature-date="{e(manifest['feature_date'])}">
  <a class="skip button" href="#main-content">Skip to main content</a>
  <nav class="global" aria-label="Primary navigation">
    <div class="nav-inner">
      <a class="brand" href="{base}">Northern Signal</a>
      <button id="nav-toggle" class="secondary" aria-expanded="false" aria-controls="nav-links">Menu</button>
      <div class="nav-links" id="nav-links">{"".join(links)}</div>
    </div>
  </nav>
  <main id="main-content" tabindex="-1">
    <header class="page-heading">
      {snapshot_note}
      <h1>{e(title)}</h1>
      <p class="intro">{e(subtitle)}</p>
    </header>
    {toolbar}
    {body}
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


def saved_analysis(c: dict, body: str, *, open_by_default: bool = False) -> str:
    date = e(c['manifest']['feature_date'])
    opened = ' open' if open_by_default else ''
    return (f'<details class="saved-analysis"{opened}><summary>Saved analysis · {date}</summary>'
            f'<div class="detail-body">{body}</div></details>')


def overview(c):
    base = c['manifest']['case_url']
    results = c.get('results')
    content = ''
    if results:
        facts = findings(results)
        content = section(
            'findings', 'Historical strategy comparison',
            '<p class="muted">' + e(period_text(results)) + '</p><ul class="finding-list">'
            + ''.join('<li>' + e(fact) + '</li>' for fact in facts[:3])
            + f'</ul><a href="{base}performance#strategy-performance">Compare returns, drawdowns and trading costs →</a>')
    content += saved_analysis(c, metrics([('Saved stress score', number(c['score']) + ' / 100'),
                                          ('Saved regime', c['regime'])]) + review(c)
                              + f'<p><a href="{base}review">Open the saved review brief →</a></p>')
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
    return shell(c, 'risk', saved_analysis(c, body) + nextlink(c,'decision','Inspect the allocation proposal'))

def decision(c):
    p=c['proposal']; run=c['paper_run']; base=c['manifest']['case_url']; last=c['last_scheduled_target']
    body=section('saved-review','Saved research disposition',review(c))
    body+=metrics([('Actual paper value',money(run['metrics']['ending_value'])),('Proposal cash',pct(p['weights'][-1])),('Editorial cash guidance',c['guidance']['cash_text'])])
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
    return shell(c, 'decision', saved_analysis(c, body) + nextlink(c,'performance','Compare historical performance'))

def performance(c):
    runs = c['benchmarks']
    common = runs['CVaR paper mandate']
    results = c['results']
    facts = findings(results)
    body = '<p>' + e(period_text(results)) + ' Orders fill at the following close.</p>'
    if any(row['seed'] is not None for row in results['rows']):
        cvar = next(row for row in results['rows'] if row['name'] == 'CVaR portfolio')
        chosen = next(row for row in results['rows'] if row['seed'] == results['selected_seed'])
        takeaway = (f"The CVaR portfolio earned {pct(cvar['cumulative_return'])} versus the selected PPO agent’s "
                    f"{pct(chosen['cumulative_return'])}, with peak-to-trough losses of "
                    f"{pct(abs(cvar['max_drawdown']))} and {pct(abs(chosen['max_drawdown']))}, respectively.")
        body += (f'<p class="callout">{e(takeaway)}</p><p>Starting with the same capital, the CVaR portfolio finished at {money(cvar["ending_value"])} '
                 f'and the selected PPO agent finished at {money(chosen["ending_value"])}.</p>')
    body += section('strategy-performance', 'Historical backtest results',
                    table(HEADERS, formatted_rows(results), 'Matched portfolios after simulated trading costs')
                    + f'<p><a href="{c["manifest"]["case_url"]}results.json" download>Download the results and stress windows</a></p>'
                    + details('Metric definitions', '<p>' + e(METRIC_NOTE) + '</p>'))
    body += '<ul>' + ''.join('<li>' + e(fact) + '</li>' for fact in facts[1:]) + '</ul>'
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
    series=[(display_name(name),[x['portfolio_value'] for x in r['ledger']]) for name,r in runs.items() if name in ['CVaR paper mandate','PPO corrected comparator','Equal-weight feasible','Development-fixed allocation']]
    body+=linechart(series,'Growth of original capital','CAD; '+common['start']+' to '+common['end'])
    if 'PPO corrected comparator' in runs:
        equal=runs['Equal-weight feasible']['metrics'];ppo=runs['PPO corrected comparator']['metrics'];wealth=equal['ending_value']-ppo['ending_value'];draw=abs(ppo['max_drawdown'])-abs(equal['max_drawdown'])
        body+=f'<p>The equal-weight feasible reference ends {money(abs(wealth))} {"higher" if wealth>=0 else "lower"} than PPO, with a {number(abs(draw)*100,2)}-percentage-point {"smaller" if draw>=0 else "larger"} drawdown magnitude. This simple reference is an essential part of the result.</p>'
    execution = c.get('execution', {'cost_bps': 5, 'trade_threshold': .01})
    body+=details('Benchmark construction and comparability',f'<p>All runs use {number(execution["cost_bps"], 0)} basis points per absolute risky-asset trade, a {pct(execution["trade_threshold"], 0)} per-asset trade threshold, next-close execution and zero cash interest. CVaR assesses a target every {common["frequency"]} observations. PPO, equal-weight and development-fixed references assess targets daily. XFN and XIU buy once and hold.</p><p>Equal-weight feasible uses the existing PPO caps. Development-fixed allocation was solved on {c["static_fixed_on"]}, before the final period, then frozen. XFN/XIU buy-and-hold are costed exposure references with different constraints. The fixed reference weights use no final-test outcomes. Targets are constrained; drift, costs and the per-asset trade threshold can leave realized holdings temporarily beyond a target cap. The variability table reports those realized ranges instead of claiming continuous cap compliance.</p>'+table(['Asset','Development-fixed target'],[[a,pct(w)] for a,w in zip(common['assets'],c['static_weights'])],'Weights fixed before final evaluation'))
    body+=saved_analysis(c, table(
        ['Asset','Actual weight','Last scheduled target'],
        [[a,pct(w),pct(c['last_scheduled_target']['weights'][i])]
         for i,(a,w) in enumerate(zip(common['assets'],c['actual_weights']))],
        'Saved holdings and last scheduled target'))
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
    body+=section('rl-strategy','PPO: an experimental comparator', '<p>The corrected policy observes 21 sessions of asset returns, forty explicitly named market features and current holdings. It uses the same next-close ledger as evaluation. Architectural nonlinearity does not prove useful adaptation.</p>')
    if c['ppo']:
        m=c['ppo'];body+=table(['Seed','Completed steps','Validation reward','Final-test ending wealth','Final-test drawdown','Selection'],[[r['seed'],r['completed_steps'],number(r['validation_reward'],6),money(r['test_metrics']['ending_value']),pct(r['test_metrics']['max_drawdown']),'Validation-selected' if r['seed']==m['selected_seed'] else 'Reported comparator'] for r in m['candidates']],'All seeds; checkpoint selected before final-test outcomes were inspected')
        body+=f'<p>Training requested {m["identity"]["requested_steps"]:,} steps per seed. The table shows the completed steps after the final rollout in each run.</p>'
        body+=details('Exact observations and training provenance',f'<p>The composite score is {"included" if m["risk_inputs"]["composite_score"] else "not explicitly included"} among these forty features. Returns can convey market stress indirectly. There is no claim that the policy explicitly reads graph centrality.</p><pre>{e(json.dumps(m["schema"],indent=2))}</pre><p>Model identity: <code>{m["id"]}</code>. Feature order and asset order are validated, not inferred from matching dimensions.</p>')
    else:body+='<div class="callout warning"><p>No compatible corrected PPO evaluation is attached to this case. The legacy policy is not substituted.</p></div>'
    body+=details('What the reward terms actually encourage','<p>Return, drawdown and turnover depend on the portfolio path. The volatility input is cross-sectional dispersion of asset returns. Contagion and stress use the same market score and are identical across actions at a given state. Moving to cash does not directly reduce those market-level terms.</p>'+table(['Term','Coefficient','Allocation-dependent at a fixed market state?'],[['Portfolio return',1,'Yes'],['Asset-return dispersion',-.20,'No'],['Absolute drawdown',-.30,'Path-dependent'],['Risky-asset turnover',-.02,'Yes'],['Market contagion score / 100',-.15,'No'],['Same market score / 100',-.10,'No'],['Excess return versus XFN',.25,'Yes']],'Reward design retained; no silent holdings-weighted penalty introduced'))
    if c.get('reward_diagnostic'):
        reward=c['reward_diagnostic']
        body+=details('Worked reward decomposition for alternative queued allocations',f'<p>Fixed observed market state on {reward["date"]}; same prior holdings and peak. Under next-close timing, target changes affect this step through execution costs/turnover; new holdings cannot earn its already-observed market move.</p>'+table(['Queued target','Return','Dispersion','Drawdown','Turnover','Contagion','Stress','Excess','Total'],[[r['action']]+[number(r['terms'][k],6) for k in ['return','dispersion','drawdown','turnover','contagion','stress','excess']]+[number(r['total'],6)] for r in reward['rows']],'Each cell is its weighted reward contribution; identical market terms are visible'))
    classifier = c['classifier']
    protocol = classifier['protocol']
    body += section('validation', 'Can a classifier improve on simply carrying the score forward?',
                    f'<p>The target is the contagion risk score {protocol["horizon_observations"]} observations ahead. '
                    f'A positive label means the future score meets the {number(protocol["label_quantile"] * 100, 0)}th '
                    'percentile of training outcomes. The test compares one model and simple baselines on the same dates.</p>')
    if classifier:
        body+=table(['Model / baseline','AUROC','Average precision','Precision','Recall','Positive prevalence'],[[n,number(m['auroc'],3),number(m['average_precision'],3),pct(m['precision']),pct(m['recall']),pct(m['prevalence'])] for n,m in classifier['test'].items()],'Final-test results on identical eligible observations')
        rf=classifier['test'][classifier['selected_model']];pers=classifier['test']['Current-score persistence'];word='does not beat' if rf['average_precision']<=pers['average_precision'] else 'beats'
        body+=f'<div class="callout"><p>The validation-selected {e(classifier["selected_model"].lower())} {word} current-score persistence on final-test average precision. A high AUC alone does not establish incremental value.</p></div>'
        body+=details('Evaluation dates, label coverage and confusion counts',table(['Partition','Feature start','Feature end','Last label outcome','Rows'],[[n,r['start'],r['end'],r['last_outcome'],r['count']] for n,r in classifier['partitions'].items()],'Chronological partitions with crossing labels purged')+f'<p>Training-only threshold: {number(classifier["threshold"],3)}. {classifier["excluded_unavailable_or_incomplete"]} rows excluded for incomplete features or unavailable future outcomes; {classifier["purged_boundary_rows"]} more removed at partition boundaries. Decision threshold stays 0.50. No preprocessing fits final-test data.</p>'+table(['Model','TN','FP','FN','TP'],[[n]+m['confusion_matrix_tn_fp_fn_tp'] for n,m in classifier['test'].items()],'Actual final-test confusion counts')+table(['Development validation period','Model','AUROC','Average precision'],[[f['validation_start']+' → '+f['validation_end'],n,number(m['auroc'],3),number(m['average_precision'],3)] for f in classifier['development_folds'] for n,m in f['metrics'].items()],'Expanding development folds, outside the final test'))
    body += section('comparison', 'Compare the portfolios', f'<a href="{base}performance#strategy-performance">View matched historical results and every PPO seed</a>')
    summary = f'<p class="callout">{e(classifier_takeaway(c["results"]))}</p>'
    return shell(c, 'models', summary + saved_analysis(c, body, open_by_default=True)
                 + nextlink(c,'decision','Review the latest proposal'))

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
    start_ranks = [1 + sum(round(other, 1) > round(value, 1) for other in initial) for value in initial]
    end_ranks = [1 + sum(round(other, 1) > round(value, 1) for other in final) for value in final]
    rows = zip(data['banks'], initial, final, data['uniform_path'][-1], data['isolated_path'][-1],
               start_ranks, end_ranks, strict=True)
    body_rows = ''.join(
        f'<tr><th scope="row">{e(bank)}</th><td>{number(start)}</td><td>{number(end)}</td>'
        f'<td>{number(uniform)}</td><td>{number(isolated)}</td><td>{start_rank} → {end_rank}</td></tr>'
        for bank, start, end, uniform, isolated, start_rank, end_rank in rows)
    results = f'''<div class="table-wrap" tabindex="0" role="region" aria-label="Scenario results">
      <table><caption id="scenario-caption">{e(default)} at 100% severity</caption>
        <thead><tr><th scope="col">Bank</th><th scope="col">Initial</th><th scope="col">Final</th>
          <th scope="col">Equal links</th><th scope="col">No spillover</th><th scope="col">Rank change</th></tr></thead>
        <tbody id="scenario-rows">{body_rows}</tbody>
      </table>
    </div><p id="leader-note"></p><p id="step-example"></p>'''
    body += section('transmission', 'How does the shock spread?', results)
    body += section('assumptions', 'What drives the result?',
                    f'<p>The recurrence runs for {data["steps"]} abstract steps. When every bank sends the full '
                    f'configured spillover and no bank hits the cap, total intensity grows by a factor of '
                    f'{number(multiplier, 3)} over those steps. The network determines how that intensity is distributed.</p>'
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
    return shell(c, 'scenarios', saved_analysis(c, body))


def research(c):
    m=c['manifest'];p=c['provenance'];base=m['case_url'];rows=[]
    for key in ['market','macro']:
        source=p[key]
        for series,date in source['quality']['last_observation'].items(): rows.append([source['provider'],series,date,source['retrieved_at']])
    saved=section('saved-data','Inputs to the saved case', '<p>The saved inputs carry the provider retrieval dates and file hashes. Market sessions with incomplete closes for any portfolio asset are excluded.</p>'+table(['Provider','Series','Last observed date','Retrieved UTC'],rows,'Observation dates differ from retrieval, feature and publication dates')+f'<p>Feature date: {m["feature_date"]}. Build time: {m["generated_at"]}. Tradable prices are not forward-filled; incomplete sessions are excluded. Macro observations are forward-aligned with an explicit one-market-session delay. Actual historical release timestamps remain unavailable.</p>')
    saved+=details('Completeness, staleness and source adjustments',f'<p>{len(p["quality"]["incomplete_dates"])} market dates lacked a required tradable or VIX observation and were excluded. At the feature cutoff, the oldest aligned macro observation was {p["macro_age_days_latest"]} calendar days old. Historical release timestamps remain unavailable.</p><p>Yahoo Finance Close is requested with auto_adjust=True. Vendor split/dividend adjustments are used; dividends are not separately credited. Portfolio prices are treated as CAD. USD oil, VIX and CAD/USD are contextual features, not USD portfolio holdings. Housing, CDS and ETF holdings templates are unused.</p><pre>{e(json.dumps(p["quality"]["missing_counts"],indent=2))}</pre>')
    body=saved_analysis(c, saved)
    body+=section('methodology','Which calculation answers which question?',table(['Mechanism','Question','Feeds the current proposal?'],[['Contagion risk score','How elevated are five historical market indicators?','Yes: regime rules and graph adjustment'],['Return-correlation graph','How closely do bank returns move?','Optimizer uses its own configured graph'],['CVaR optimizer','What allocation balances its objective under this mandate?','It generates the proposal'],['Scenario recurrence','What follows from an assumed shock and network?','No'],['Supervised classifier','Can future score rankings improve on persistence?','No'],['PPO historical comparator','Does a trained policy add evidence over simple allocations?','No'],['Bank attractiveness / standalone heuristic','What does an independent scoring rule suggest?','No']],'Actual computational dependencies'))
    body += section('glossary', 'Glossary', table(['Term', 'Meaning'], [
        ['Contagion', 'Stress spreading between institutions. This study measures shared stock-price moves and explores hypothetical transmission.'],
        ['Regime', 'A band of the contagion risk score. Higher bands tighten the limits on portfolio exposure.'],
        ['CVaR', 'Conditional value at risk, also called expected shortfall. It measures the average loss in the tail of a return distribution.'],
        ['PPO', 'Proximal policy optimization. This reinforcement learning algorithm trains an allocation policy against a specified reward.'],
        ['Drawdown', 'The percentage loss from a previous portfolio high. Recovery ends when the portfolio regains that high.']
    ], 'Terms used in the research'))
    body+=section('limitations','What the evidence cannot establish?', '<ul><li>Observed return correlations do not identify funding, counterparty or balance-sheet contagion.</li><li>ETF look-through is unavailable. Economic bank/issuer exposure remains unassessable.</li><li>Editorial guidance is not an optimized or empirically validated investment mandate.</li><li>Historical adjusted data lacks a complete vintage/release-time archive.</li><li>Zero cash interest, simplified 5-basis-point costs and next-close execution omit taxes, market impact and liquidity/slippage.</li><li>PPO retains allocation-independent market-risk reward terms; its architecture does not establish tactical value.</li><li>The classifier predicts the site’s own score, not bank failure or profitable timing.</li><li>Final-test coverage is one historical period, not evidence of future robustness.</li></ul>')
    body+=section('reproduce','Reproduce the same review', f'<p>Snapshot <code>{m["snapshot_id"]}</code> fixes the evidence used by the research pages and brief. Downloads include exact weights, dates, model identities, labels and NAV histories.</p><div class="actions"><a class="button secondary" href="{base}case.json" download>Case evidence JSON</a><a class="button secondary" href="{base}review.md" download>Review brief Markdown</a><a class="button secondary" href="{base}legacy-evidence.json" download>Legacy evidence</a></div>'+details('Source and artifact identities',f'<pre>{e(json.dumps(m,indent=2))}</pre><p>The source revision identifies the base commit; the source-tree hash additionally identifies the reviewed working implementation. Trained artifact and input hashes are preserved in the case evidence.</p>'))
    body+=section('references','Methods and owner operation', '<p>Yahoo Finance supplies adjusted prices and Bank of Canada Valet supplies macro observations. The update button fetches both sources and recalculates the current model-derived view. The saved case and its historical portfolio comparison stay available for reproduction.</p><div class="footer-links">'+''.join(f'<a href="{base}{name}" download>{label}</a>' for name,label in [('methodology.md','Current methodology'),('model-card.md','Current model card'),('interview-prep.md','Interview walkthrough'),('implementation-log.md','Change classification'),('verification.md','Verification record')])+'</div>')
    return shell(c, 'research', body)

def brief_markdown(c):
    m=c['manifest'];top='; '.join(f'{x["component"]}: {x["contribution"]:.1f} points' for x in c['components'][:3])
    r=c['benchmarks']['CVaR paper mandate'];p=c['proposal']
    return f'''# Northern Signal — research review\n\nCase: {m['snapshot_id']}\nFeatures through: {m['feature_date']}\nSource status: {m['source_status']}; historical release timestamps incomplete.\n\n## Question\nDoes the evidence support this indicative allocation under the existing paper mandate?\n\n## Observation\nContagion risk score: {c['score']:.1f}/100, not a crisis probability.\nLargest contributions: {top}.\n\n## Proposal and holdings\nProposal: {p['id']}; actual prior holdings and existing CVaR paper configuration.\nActual paper cash: {c['actual_weights'][-1]:.1%}; proposal cash: {p['weights'][-1]:.1%}.\nEditorial cash guidance: {c['guidance']['cash_text']}.\n\n## Review disposition\n{c['review']['status']}\n{chr(10).join('- '+x for x in c['review']['reasons'])}\nEconomic bank/issuer exposure: not assessable without dated ETF look-through.\nThis is not investment approval.\n\n## Historical evidence\nCorrected next-close comparison: {r['start']} to {r['end']}.\nCVaR ending wealth: {money(r['metrics']['ending_value'])}; maximum drawdown: {pct(r['metrics']['max_drawdown'])}.\nCompare PPO and development-fixed / equal-weight allocations on the Performance page.\nThe classifier predicts future composite-score rankings, not profitable timing.\n\n## What could change the review?\n{chr(10).join('- '+x for x in c['review']['next_evidence'])}\n\n## Supporting sensitivities\nScenarios do not condition the optimizer. A selected scenario can be attached to the on-screen brief with its exact URL parameters.\n\n## Reproduction\nPinned case: {m['case_url']}\nExact weights, labels, histories and hashes: case.json\n'''

def brief(c):
    body=f'<div class="actions no-print"><button id="print-brief">Print / save PDF</button><a class="button secondary" href="{c["manifest"]["case_url"]}review.md" download>Download brief</a></div>'+review(c)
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
        write_json(fresh/'legacy-evidence.json',c['legacy'])
        if 'results' in c:
            write_json(fresh/'results.json', c['results'])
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
