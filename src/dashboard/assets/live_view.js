import {scenarioResult} from './scenario.js';

const percent = value => (value * 100).toFixed(1) + '%';
const currency = new Intl.NumberFormat('en-CA', {
  style: 'currency', currency: 'CAD', maximumFractionDigits: 0
});
const easternTime = new Intl.DateTimeFormat('en-CA', {
  dateStyle: 'medium', timeStyle: 'short', timeZone: 'America/Toronto'
});

function element(tag, value, className) {
  const node = document.createElement(tag);
  if (value !== undefined) node.textContent = value;
  if (className) node.className = className;
  return node;
}

function table(headers, rows, label) {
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
  for (const [labelValue, ...columns] of rows) {
    const row = body.insertRow();
    const title = element('th', labelValue);
    title.scope = 'row';
    row.append(title);
    for (const value of columns) row.insertCell().textContent = value;
  }
  wrapper.append(grid);
  return wrapper;
}

function details(title, ...content) {
  const group = element('details');
  group.append(element('summary', title), ...content);
  return group;
}

function metric(label, value) {
  const card = element('div', undefined, 'metric');
  card.append(element('span', label), element('strong', value));
  return card;
}

function scenarios(data) {
  const select = element('select');
  for (const name of Object.keys(data.presets)) select.add(new Option(name, name));
  select.value = data.default;
  const label = element('label', 'Scenario ');
  label.append(select);
  const severity = element('input');
  severity.type = 'range';
  severity.min = '50';
  severity.max = '150';
  severity.step = '10';
  severity.value = '100';
  const sliderLabel = element('label');
  const severityValue = element('span', 'Severity 100%');
  sliderLabel.append(severityValue, severity);
  const controls = element('div', undefined, 'live-scenario-controls');
  controls.append(label, sliderLabel);
  const results = element('div');

  function update() {
    severityValue.textContent = 'Severity ' + severity.value + '%';
    const {path, uniform, noSpill} = scenarioResult(data, select.value, Number(severity.value) / 100);
    const rows = data.banks.map((bank, i) => [
      bank, ...[path[0], path.at(-1), uniform.at(-1), noSpill.at(-1)].map(values => values[i].toFixed(1))
    ]);
    results.replaceChildren(table(['Bank', 'Initial', 'Final', 'Equal links', 'No spillover'], rows,
      select.value + ' at ' + severity.value + '%'));
  }

  select.addEventListener('change', update);
  severity.addEventListener('input', update);
  update();
  return details('Hypothetical shocks on the refreshed network', controls, results,
    element('p', 'Outputs are model-derived intensity scores under the selected assumptions.'));
}

export function showLiveView(container, update) {
  const {portfolio} = update;
  const metrics = element('div', undefined, 'metrics');
  metrics.append(metric('Contagion risk score', update.score.toFixed(1) + ' / 100'),
    metric('Stress regime', update.regime),
    metric('CVaR paper value', currency.format(portfolio.value)),
    metric('Proposed cash weight', percent(portfolio.target_cash)));

  const drivers = table(['Driver', 'Contribution'],
    update.components.map(component => [component.component, component.contribution.toFixed(1) + ' points']),
    'Score contributions');
  const banks = update.scenarios.banks;
  const network = table(['Bank', ...banks], banks.map(origin =>
    [origin, ...banks.map(target => update.correlations[origin][target].toFixed(2))]),
  'Bank return correlations over ' + update.correlation_lookback + ' sessions');
  const holdings = table(['Asset', 'Held', 'Proposed', 'Change'], portfolio.allocation.map(row => [
    row.asset, percent(row.current), percent(row.target), (row.delta * 100).toFixed(1) + ' pp'
  ]), 'Simulated CVaR holdings and indicative proposal');
  const review = portfolio.review.status.replace(' — ', ', ');

  const macro = table(['Series', 'Observation used', 'Value'], [
    ['Policy rate', 'policy_rate'], ['2-year government yield', 'ca_2y'],
    ['5-year government yield', 'ca_5y'], ['10-year government yield', 'ca_10y']
  ].map(([label, key]) => [label, update.macro_dates_used[key], update.macro[key].toFixed(2) + '%']),
  'Lagged Bank of Canada observations');

  container.replaceChildren(
    element('h2', 'Latest complete session · ' + update.feature_date),
    element('p', 'Providers checked ' + easternTime.format(new Date(update.checked_at)) + ' ET.'),
    metrics,
    details('Risk score and bank network', drivers, element('p', 'Mean pairwise correlation ' +
      update.mean_correlation.toFixed(2) + '.'), network),
    details('Simulated CVaR portfolio and proposal', element('p',
      'Replayed from ' + portfolio.start + ' using the current adjusted history. ' + review + '.'),
    ...portfolio.review.reasons.map(reason => element('p', reason)), holdings),
    scenarios(update.scenarios),
    details('Data sources and lag', element('p', 'Adjusted market closes from ' + update.sources.market.provider +
      '. Macro data from ' + update.sources.macro.provider + '.'), macro),
    element('p', 'The saved historical comparison ends on ' + update.frozen_through + '.', 'muted')
  );
  container.hidden = false;
}
