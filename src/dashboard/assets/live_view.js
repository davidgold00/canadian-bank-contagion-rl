import {scenarioResult} from './scenario.js';

const percent = value => (value * 100).toFixed(1) + '%';
const signed = value => (value >= .05 ? '+' : '') + (Math.abs(value) < .05 ? '0.0' : value.toFixed(1));
const currency = new Intl.NumberFormat('en-CA', {
  style: 'currency', currency: 'CAD', maximumFractionDigits: 0
});
const easternTime = new Intl.DateTimeFormat('en-CA', {
  dateStyle: 'medium', timeStyle: 'short', timeZone: 'America/Toronto'
});
const longDate = new Intl.DateTimeFormat('en-CA', {
  month: 'short', day: 'numeric', year: 'numeric', timeZone: 'UTC'
});
const bankNames = {
  'RY.TO': 'Royal Bank', 'TD.TO': 'TD', 'BMO.TO': 'BMO',
  'BNS.TO': 'Scotiabank', 'CM.TO': 'CIBC', 'NA.TO': 'National Bank'
};
const bankName = ticker => bankNames[ticker] ?? ticker;
const mean = values => values.reduce((total, value) => total + value, 0) / values.length;
const disposition = review => review.status.replace(' — ', ', ');
const checkedAt = value => easternTime.format(new Date(value)) + ' ET';

function element(tag, value, className) {
  const node = document.createElement(tag);
  if (value !== undefined) node.textContent = value;
  if (className) node.className = className;
  return node;
}

function link(target, label) {
  const anchor = element('a', label + ' →', 'text-link');
  anchor.href = target;
  return anchor;
}

function explain(target, label, fallback) {
  const anchor = element('a', label, 'explain-link');
  anchor.href = fallback;
  anchor.dataset.dialog = target;
  anchor.setAttribute('aria-haspopup', 'dialog');
  return anchor;
}

function table(headers, rows, label, colorize) {
  const wrapper = element('div', undefined, 'table-wrap');
  wrapper.tabIndex = 0;
  wrapper.setAttribute('role', 'region');
  wrapper.setAttribute('aria-label', label);
  const grid = element('table');
  grid.append(element('caption', label));
  const heading = grid.createTHead().insertRow();
  for (const header of headers) {
    const cell = element('th', header);
    cell.scope = 'col';
    heading.append(cell);
  }
  const body = grid.createTBody();
  rows.forEach(([labelValue, ...columns], rowIndex) => {
    const row = body.insertRow();
    const title = element('th', labelValue);
    title.scope = 'row';
    row.append(title);
    columns.forEach((value, index) => {
      const cell = row.insertCell();
      cell.textContent = value;
      if (colorize) colorize(cell, rowIndex, index);
    });
  });
  wrapper.append(grid);
  return wrapper;
}

function details(title, ...content) {
  const group = element('details');
  const body = element('div', undefined, 'detail-body');
  body.append(...content);
  group.append(element('summary', title), body);
  return group;
}

function metric(label, value, note) {
  const card = element('div', undefined, 'metric');
  card.append(element('span', label), element('strong', value));
  if (note) card.append(element('small', note));
  return card;
}

function metrics(...items) {
  const grid = element('div', undefined, 'metrics');
  grid.append(...items.map(item => metric(...item)));
  return grid;
}

function windowText(history) {
  return history.length + ' complete sessions · ' + longDate.format(new Date(history[0].date))
    + ' to ' + longDate.format(new Date(history.at(-1).date));
}

function trend(history, range = '21') {
  const section = element('div', undefined, 'score-chart');
  const label = element('label', 'Score history', 'chart-range');
  const select = element('select');
  select.className = 'history-range';
  for (const [name, count] of [['1 month', 21], ['1 year', 252], ['Full record', history.length]]) {
    select.add(new Option(name, name === 'Full record' ? 'all' : String(count)));
  }
  select.value = range;
  label.append(select);
  const chart = element('div', undefined, 'stress-plot');
  const scale = element('div', undefined, 'trend-scale');
  scale.append(...['100', '80', '60', '30', '0'].map(value => {
    const tick = element('span', value);
    tick.style.top = (100 - Number(value)) + '%';
    return tick;
  }));
  scale.setAttribute('aria-hidden', 'true');
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('viewBox', '0 0 500 100');
  svg.setAttribute('preserveAspectRatio', 'none');
  svg.setAttribute('role', 'img');
  const path = document.createElementNS(svg.namespaceURI, 'polyline');
  path.setAttribute('vector-effect', 'non-scaling-stroke');
  svg.append(path);
  chart.append(scale, svg);
  const caption = element('p', undefined, 'chart-caption');
  const stats = element('p', undefined, 'chart-stats');
  function draw() {
    const visible = select.value === 'all' ? history : history.slice(-Number(select.value));
    const points = visible.map((row, i) => [
      (500 * i / Math.max(1, visible.length - 1)).toFixed(1), (100 - row.score).toFixed(2)
    ].join(','));
    path.setAttribute('points', points.join(' '));
    caption.textContent = windowText(visible);
    svg.setAttribute('aria-label', 'Contagion score trend over ' + caption.textContent);
    const values = visible.map(row => row.score);
    stats.textContent = 'Range ' + Math.min(...values).toFixed(1) + '–' + Math.max(...values).toFixed(1)
      + ' · Dotted lines mark the regime thresholds.';
  }
  select.addEventListener('change', draw);
  draw();
  section.append(label, chart, caption, stats);
  return section;
}

function largestPair(update) {
  const banks = update.scenarios.banks;
  let pair = {label: '', value: -Infinity};
  banks.forEach((origin, index) => {
    for (const target of banks.slice(index + 1)) {
      const value = update.correlations[origin][target];
      if (value > pair.value) pair = {label: bankName(origin) + ' and ' + bankName(target), value};
    }
  });
  return pair;
}

function cashSummary(portfolio) {
  return 'The proposal holds ' + percent(portfolio.target_cash) + ' cash, versus '
    + percent(portfolio.cash) + ' in the simulated holdings. The editorial guidance is '
    + portfolio.cash_guidance + '.';
}

function overview(container, update, base) {
  const range = container.querySelector('.history-range')?.value;
  const previous = update.history.at(-2);
  const lead = element('section', undefined, 'market-lead');
  const scorePanel = element('article', undefined, 'stress-panel');
  const score = element('div', undefined, 'metric-number');
  score.append(element('strong', update.score.toFixed(1)), element('small', '/ 100'));
  const scoreRow = element('div', undefined, 'score-row');
  const regime = element('span', update.regime, 'regime');
  regime.dataset.regime = update.regime.toLowerCase();
  scoreRow.append(score, regime);
  scorePanel.append(element('h2', 'Contagion risk score'), scoreRow);
  if (previous) {
    scorePanel.append(element('p', signed(update.score - previous.score) + ' points since '
      + longDate.format(new Date(previous.date)), 'score-change'));
  }
  scorePanel.append(trend(update.score_record.history, range),
    explain('score-explanation', 'How to read the score', base + 'models#score-method'));

  const context = element('article', undefined, 'decision-panel history-panel');
  const record = update.score_record;
  const pair = largestPair(update);
  const driver = update.components[0];
  context.append(element('h2', 'How unusual is today?'),
    element('strong', 'Above ' + percent(record.pct_below) + ' of earlier readings', 'history-rank'),
    element('p', 'Historical median ' + record.median.toFixed(1) + ' across '
      + record.prior_sessions.toLocaleString('en-CA') + ' complete sessions since '
      + longDate.format(new Date(record.history[0].date)) + '.', 'muted'));
  const drivers = element('div', undefined, 'history-drivers');
  drivers.append(element('h3', 'What drove the score'),
    element('p', driver.component + ' led with ' + driver.contribution.toFixed(1)
      + ' points. ' + pair.label + ' had the highest return correlation at ' + pair.value.toFixed(2)
      + ' over ' + update.correlation_lookback + ' sessions.'),
    link(base + 'risk#composite-score', 'See the five inputs'));
  context.append(drivers);

  const source = document.querySelector('#stress-study');
  if (source) {
    const study = JSON.parse(source.textContent);
    const matched = study.history.bands[update.regime];
    const heldOut = study.test.bands[update.regime];
    const analog = element('div', undefined, 'history-drivers');
    analog.append(element('h3', 'What followed similar readings'));
    if (matched.sessions) {
      analog.append(element('p', 'In the historical record, ' + matched.elevated + ' of ' + matched.sessions
        + ' ' + update.regime + ' sessions (' + percent(matched.elevated / matched.sessions)
        + ') were followed ' + study.horizon + ' sessions later by a score of '
        + study.threshold.toFixed(2) + ' or higher.'));
    }
    if (!heldOut.sessions) {
      analog.append(element('p', 'The held-out test had zero ' + update.regime + ' starting sessions.', 'muted'));
    }
    analog.append(link(base + 'risk#forward-test', 'See sample sizes and validation'));
    context.append(analog);
  }
  lead.append(scorePanel, context);
  container.replaceChildren(lead);
}

function scoreDrivers(update, base, range) {
  const fractional = ['avg_bank_vol_21d', 'XFN.TO_drawdown_63d'];
  const drivers = table(['Indicator', 'Observed', 'Window', 'Stress percentile', 'Index points'],
    update.components.map(row => [
      row.component,
      (fractional.includes(row.feature) ? percent(row.raw) : row.raw.toFixed(2)) + ' ' + row.unit,
      row.window, row.percentile.toFixed(1), row.contribution.toFixed(1)
    ]), 'Contributions to ' + update.score.toFixed(1) + ' / 100 on ' + update.feature_date);
  return [
    element('p', 'The index averages the indicators’ historical stress percentiles. Its 0–100 scale measures market stress ranks.'),
    trend(update.score_record.history, range ?? '252'), drivers,
    explain('score-explanation', 'How to read the score', base + 'models#score-method'),
    details('Dated stress scores', table(['Session', 'Score'], update.history.map(row =>
      [row.date, row.score.toFixed(1)]), 'Recent complete sessions'))
  ];
}

function network(update, base) {
  const banks = update.scenarios.banks;
  const pair = largestPair(update);
  const matrix = table(['Bank', ...banks.map(bankName)], banks.map(origin =>
    [bankName(origin), ...banks.map(target => update.correlations[origin][target].toFixed(2))]),
  'Adjusted daily return correlations over ' + update.correlation_lookback + ' sessions', (cell, row, col) => {
    if (row === col) return;
    const value = update.correlations[banks[row]][banks[col]];
    cell.className = value >= 0 ? 'positive' : 'negative';
    cell.style.setProperty('--strength', Math.abs(value));
  });
  return [
    element('p', 'The average pairwise correlation was ' + update.mean_correlation.toFixed(2) + '. '
      + pair.label + ' moved most closely, at ' + pair.value.toFixed(2)
      + '. Strong co-movement reduces diversification across these stocks.'),
    matrix, link(base + 'scenarios', 'Test hypothetical spillovers')
  ];
}

function researchReview({portfolio}, base) {
  const panel = element('div', undefined, 'callout warning');
  const reasons = element('ul');
  reasons.append(...portfolio.review.reasons.map(reason => element('li', reason)));
  panel.append(element('strong', disposition(portfolio.review)), element('p', cashSummary(portfolio)), reasons);
  return [
    panel,
    element('p', 'Dated ETF holdings would be needed to assess total bank and issuer exposure. The review applies to a simulated portfolio.'),
    explain('cash-explanation', 'Why does the simulation hold cash?', base + 'models#cvar-strategy'),
    metrics(['Cash held', percent(portfolio.cash)], ['Proposed cash', percent(portfolio.target_cash)],
      ['Proposed daily expected shortfall', percent(portfolio.target_daily_shortfall), 'Historical tail loss at 95% confidence'])
  ];
}

function allocation({portfolio}) {
  return [
    element('p', 'The proposal uses the most recent adjusted prices and the paper portfolio’s existing holdings. The changes below are indicative.'),
    table(['Asset', 'Simulated holding', 'Proposed weight', 'Change', 'Interpretation'],
      portfolio.allocation.map(row => [row.asset, percent(row.current), percent(row.target),
        signed(row.delta * 100) + ' pp', row.action]), 'Current paper weights and off-cycle CVaR proposal')
  ];
}

function constraints({portfolio, regime}) {
  return [
    element('p', 'The ' + regime.toLowerCase() + ' regime determines which exposure and cash limits apply. '
      + 'The modeled financial proxy includes direct Big Six holdings and XFN. '
      + 'The review checks editorial cash guidance separately.'),
    table(['Rule', 'Proposed', 'Limit', 'Check'], portfolio.constraints.map(row => [
      row.Constraint.replace('total financial exposure', 'modeled financial proxy'), percent(row.Value),
      typeof row.Limit === 'number' ? percent(row.Limit) : row.Limit, row.Status
    ]), 'Constraints checked against the proposed allocation')
  ];
}

function paperPortfolio({portfolio, feature_date}, base) {
  return [
    element('p', 'Simulated holdings marked through ' + feature_date + '. The replay starts on ' + portfolio.start
      + ' with ' + currency.format(portfolio.initial_capital) + ' CAD.'),
    metrics(['Paper value (CAD)', currency.format(portfolio.value)],
      ['Return since start', percent(portfolio.value / portfolio.initial_capital - 1)],
      ['Maximum drawdown', percent(Math.abs(portfolio.max_drawdown))]),
    details('Latest simulated holdings', table(['Asset', 'Held'], portfolio.allocation.map(row =>
      [row.asset, percent(row.current)]), 'Simulated holdings on ' + feature_date)),
    link(base + 'decision#allocation', 'Compare with the latest proposal')
  ];
}

function scenarios({scenarios: data, feature_date}, oldSelection) {
  const select = element('select');
  select.id = 'live-preset';
  for (const name of Object.keys(data.presets)) select.add(new Option(name, name));
  select.value = Object.hasOwn(data.presets, oldSelection.name) ? oldSelection.name : data.default;
  const label = element('label', 'Scenario preset', 'control');
  label.append(select);
  const severity = element('input');
  severity.id = 'live-severity';
  severity.type = 'range';
  severity.min = '50';
  severity.max = '150';
  severity.step = '10';
  severity.value = oldSelection.severity ?? '100';
  const sliderLabel = element('label', undefined, 'control');
  const severityValue = element('span');
  sliderLabel.append(severityValue, severity);
  const controls = element('div', undefined, 'controls');
  controls.append(label, sliderLabel);
  const results = element('div');
  const summary = element('p', undefined, 'callout');
  summary.setAttribute('role', 'status');

  function update() {
    severityValue.textContent = 'Severity ' + severity.value + '%';
    severity.setAttribute('aria-valuetext', severity.value + '%');
    const {path, uniform, noSpill} = scenarioResult(data, select.value, Number(severity.value) / 100);
    const final = path.at(-1);
    const rows = data.banks.map((bank, i) => [
      bankName(bank), ...[path[0], final, uniform.at(-1), noSpill.at(-1)].map(values => values[i].toFixed(1))
    ]);
    const most = Math.max(...final).toFixed(1);
    const leaders = data.banks.filter((_, i) => final[i].toFixed(1) === most).map(bankName);
    const leaderText = leaders.length === data.banks.length
      ? 'All six banks tie for the highest intensity at ' + most + '.'
      : leaders.join(', ') + ' reach the highest intensity at ' + most + '.';
    summary.textContent = select.value + ' at ' + severity.value + '% raises mean modeled intensity from '
      + mean(path[0]).toFixed(1) + ' to ' + mean(final).toFixed(1) + ' over ' + data.steps + ' steps. ' + leaderText;
    results.replaceChildren(metrics(['Mean final intensity', mean(final).toFixed(1)],
      ['Mean with no spillover', mean(noSpill.at(-1)).toFixed(1)],
      ['Banks at intensity cap', final.filter(value => value >= data.cap).length + ' / ' + final.length]),
    table(['Bank', 'Initial', 'Final', 'Equal links', 'No spillover'], rows,
      'Simulated intensity by bank on the ' + feature_date + ' network'));
  }

  select.addEventListener('change', update);
  severity.addEventListener('input', update);
  update();
  return [element('p', 'Change the starting shock and compare the fitted return network with two reference cases. '
    + 'Intensity is measured on a 0–100 scale under the chosen assumptions.'), controls, summary, results];
}

function providerEvidence(update) {
  const macro = table(['Series', 'Observation used', 'Value'], [
    ['Policy rate', 'policy_rate'], ['2-year government yield', 'ca_2y'],
    ['5-year government yield', 'ca_5y'], ['10-year government yield', 'ca_10y']
  ].map(([label, key]) => [label, update.macro_dates_used[key], update.macro[key].toFixed(2) + '%']),
  'Bank of Canada inputs applied with a one-session lag');
  const inputs = Object.values(update.sources).flatMap(source =>
    Object.entries(source.last_observation).map(([series, date]) => [series, date, source.provider]));
  const ids = Object.values(update.sources).map(source =>
    [source.provider, source.retrieved_at, source.sha256]);
  return [
    macro,
    table(['Series', 'Latest available', 'Provider'], inputs, 'Provider observations from this check'),
    details('Retrieval timestamps and input hashes',
      table(['Provider', 'Retrieved (UTC)', 'SHA-256'], ids, 'Downloaded input files'))
  ];
}

function liveModel({portfolio}, base) {
  return [
    element('p', 'On the latest input history, the proposed weights imply a historical daily expected shortfall of '
      + percent(portfolio.target_daily_shortfall) + ' at the 95% level. This averages the worst tail of historical portfolio returns.'),
    link(base + 'decision#constraints', 'Inspect the latest constraint checks')
  ];
}

export function showLiveView(container, update, page, base) {
  if (page === 'overview') {
    overview(container, update, base);
  } else {
    const views = {
      'composite-score': (view, url) => scoreDrivers(view, url, container.querySelector('.history-range')?.value),
      network,
      review: researchReview, allocation, constraints,
      'paper-portfolio': paperPortfolio, 'live-cvar': liveModel,
      'live-scenarios': view => scenarios(view, {
        name: container.querySelector('#live-preset')?.value,
        severity: container.querySelector('#live-severity')?.value
      }),
      data: providerEvidence
    };
    for (const slot of container.querySelectorAll('[data-live-section]')) {
      slot.replaceChildren(...views[slot.dataset.liveSection](update, base));
    }
  }
  const cashEvidence = document.querySelector('#cash-evidence');
  if (cashEvidence) {
    const {portfolio, regime} = update;
    cashEvidence.textContent = 'The current ' + regime.toLowerCase() + ' regime allows '
      + percent(portfolio.cash_limits.min) + ' to ' + percent(portfolio.cash_limits.max)
      + ' cash. The latest solve chose ' + percent(portfolio.target_cash) + '.';
  }
  container.hidden = false;
}

export function showAgentReceipt(container, update) {
  const check = element('p', 'Providers checked ' + checkedAt(update.checked_at)
    + '. Complete inputs through ' + update.feature_date + '.');
  const sources = element('p', update.sources.market.provider + ' · ' + update.sources.macro.provider);
  const id = element('p', 'Input revision ');
  id.append(element('code', update.refresh_id));
  container.replaceChildren(check, sources, id);
}
