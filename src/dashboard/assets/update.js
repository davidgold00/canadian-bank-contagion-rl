import {showAgentReceipt, showLiveView} from './live_view.js';

const SESSION_KEY = 'northern-signal-live-v3';
const RECHECK_AFTER_MS = 15 * 60 * 1000;
const isDate = value => typeof value === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(value)
  && !Number.isNaN(Date.parse(value));
const isText = value => typeof value === 'string';
const timestamp = new Intl.DateTimeFormat('en-CA', {
  dateStyle: 'medium', timeStyle: 'short', timeZone: 'America/Toronto'
});

export function validateRefresh(data) {
  const scenario = data?.scenarios;
  const portfolio = data?.portfolio;
  const record = data?.score_record;
  const banks = scenario?.banks;
  const finite = Number.isFinite;
  if (data?.schema_version !== 1 || !isText(data.refresh_id) || !isDate(data.feature_date) || !isDate(data.frozen_through) ||
      !finite(Date.parse(data.checked_at)) || !finite(data.score) || data.score < 0 || data.score > 100 ||
      !isText(data.regime) || !finite(data.mean_correlation) || !finite(data.correlation_lookback) ||
      !Array.isArray(data.history) || data.history.at(-1)?.date !== data.feature_date ||
      !data.history.every(row => isDate(row?.date) && finite(row.score) && row.score >= 0 && row.score <= 100) ||
      !Array.isArray(record?.history) || record.history.length < 2 ||
      record.prior_sessions !== record.history.length - 1 || record.history.at(-1)?.date !== data.feature_date ||
      record.history.at(-1).score !== data.score || !finite(record.median) ||
      !finite(record.pct_below) || record.pct_below < 0 || record.pct_below > 1 ||
      !record.history.every(row => isDate(row?.date) && finite(row.score) && row.score >= 0 && row.score <= 100) ||
      !Array.isArray(data.components) || !data.components.length ||
      !data.components.every(row => isText(row?.component) && isText(row.feature) && isText(row.unit) && isText(row.window) &&
        [row.raw, row.percentile, row.contribution].every(finite)) ||
      !Array.isArray(banks) || banks.length !== 6 || !Object.hasOwn(scenario.presets ?? {}, scenario.default) ||
      !Array.isArray(scenario.matrix) || scenario.matrix.length !== banks.length ||
      !scenario.matrix.every(row => Array.isArray(row) && row.length === banks.length && row.every(finite)) ||
      !finite(scenario.cap) || !finite(scenario.spillover) || !finite(scenario.persistence) ||
      !Number.isInteger(scenario.steps) || scenario.steps < 1 || scenario.steps > 20 ||
      !Object.values(scenario.presets).every(row => Array.isArray(row) && row.length === banks.length && row.every(finite)) ||
      !banks.every(origin => banks.every(target => finite(data.correlations?.[origin]?.[target]))) ||
      !isDate(portfolio?.start) || ![portfolio.value, portfolio.initial_capital, portfolio.cash,
        portfolio.target_cash, portfolio.target_daily_shortfall, portfolio.max_drawdown].every(finite) ||
      portfolio.initial_capital <= 0 || !isText(portfolio.cash_guidance) ||
      ![portfolio.cash_limits?.min, portfolio.cash_limits?.max].every(finite) ||
      !isText(portfolio.review?.status) || !Array.isArray(portfolio.review.reasons) ||
      !portfolio.review.reasons.every(isText) ||
      !Array.isArray(portfolio.constraints) || !portfolio.constraints.length ||
      !portfolio.constraints.every(row => isText(row?.Constraint) && finite(row.Value) &&
        (finite(row.Limit) || isText(row.Limit)) && isText(row.Status)) ||
      !Array.isArray(portfolio.allocation) || !portfolio.allocation.length ||
      !portfolio.allocation.every(row => isText(row?.asset) && isText(row.action) &&
        [row.current, row.target, row.delta].every(finite)) ||
      !['policy_rate', 'ca_2y', 'ca_5y', 'ca_10y'].every(key =>
        isDate(data.macro_dates_used?.[key]) && finite(data.macro?.[key])) ||
      !['market', 'macro'].every(key => {
        const source = data.sources?.[key];
        return isText(source?.provider) && isText(source.sha256) && finite(Date.parse(source.retrieved_at)) &&
          source.last_observation && Object.values(source.last_observation).every(isDate);
      })) {
    throw new Error('The refresh service returned incomplete evidence.');
  }
  return data;
}

export async function refreshData(fetcher = fetch, signal) {
  const response = await fetcher('/api/refresh', {cache: 'no-store', signal});
  let data;
  try {
    data = await response.json();
  } catch {
    throw new Error('The refresh service is unavailable. Try again shortly.');
  }
  if (!response.ok) throw new Error(data?.error || 'The refresh could not be completed. Try again shortly.');
  return validateRefresh(data);
}

function mountRefresh() {
  const button = document.querySelector('#check-update');
  const status = document.querySelector('#update-status');
  const results = document.querySelector('#live-results');
  if (!button || !status || !results) return;
  const section = button.closest('.update-box');
  const session = document.querySelector('#live-session');
  const receipt = document.querySelector('#agent-receipt');
  const {featureDate, page, caseUrl, publishedMarket} = document.body.dataset;
  const publishedScore = document.querySelector('#published-market');
  const earliestDate = publishedMarket || featureDate;
  section.hidden = false;
  let current;
  const lastChecked = update => 'Providers checked ' + timestamp.format(new Date(update.checked_at)) + ' ET.';

  function display(update, published = false) {
    const firstDisplay = !current;
    showLiveView(results, update, page, caseUrl);
    showAgentReceipt(receipt, update);
    session.textContent = (published ? 'Last verified close ' : 'Complete inputs through ') + update.feature_date;
    publishedScore?.remove();
    current = update;
    const fragment = document.getElementById(location.hash.slice(1));
    if (firstDisplay && fragment?.closest('#live-results')) fragment.scrollIntoView();
  }

  try {
    const saved = validateRefresh(JSON.parse(sessionStorage.getItem(SESSION_KEY)));
    if (saved.feature_date >= earliestDate) {
      display(saved);
      status.textContent = lastChecked(saved);
    }
  } catch {
    // The refresh works with storage disabled or when starting a new tab.
  }

  async function displayPublished() {
    try {
      const response = await fetch(caseUrl + 'market-snapshot.json');
      if (!response.ok) return;
      const baseline = validateRefresh(await response.json());
      if (!current && baseline.feature_date === publishedMarket) display(baseline, true);
    } catch {
      // The provider check and the static market reading remain available.
    }
  }

  async function check() {
    button.disabled = true;
    section.setAttribute('aria-busy', 'true');
    status.textContent = 'Checking Yahoo Finance and Bank of Canada Valet and recalculating the results…';
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 65000);
    try {
      const update = await refreshData(fetch, controller.signal);
      const previousDate = current?.feature_date || earliestDate;
      const previousId = current?.refresh_id;
      if (previousDate && update.feature_date < previousDate) {
        throw new Error('The provider response was older than the displayed session.');
      }
      display(update);
      try { sessionStorage.setItem(SESSION_KEY, JSON.stringify(update)); } catch { /* optional */ }
      status.textContent = (update.refresh_id === previousId ? 'No input changes. ' : '') + lastChecked(update);
    } catch (error) {
      const message = error.name === 'AbortError' ? 'The refresh timed out.' : error.message;
      status.textContent = (navigator.onLine === false ? 'You appear to be offline.' : message)
        + (current ? ' Showing the previous successful check. ' + lastChecked(current)
          : ' Try checking again.');
    } finally {
      clearTimeout(timer);
      section.removeAttribute('aria-busy');
      button.disabled = false;
    }
  }

  button.addEventListener('click', check);
  if (!current && publishedMarket) displayPublished();
  if (!current || Date.now() - Date.parse(current.checked_at) >= RECHECK_AFTER_MS) check();
}

if (typeof document !== 'undefined') {
  document.documentElement.classList.add('has-js');
  document.addEventListener('click', event => {
    const opener = event.target.closest('a[data-dialog]');
    if (!opener || event.button || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    const dialog = document.getElementById(opener.dataset.dialog);
    if (typeof dialog?.showModal === 'function') {
      event.preventDefault();
      dialog.showModal();
    }
  });
  const fragment = document.getElementById(location.hash.slice(1));
  const saved = fragment?.closest('details') ??
    (new URLSearchParams(location.search).has('scenario') && document.querySelector('.saved-analysis'));
  if (saved) {
    saved.open = true;
    fragment?.scrollIntoView();
  }
  mountRefresh();
  const toggle = document.querySelector('#nav-toggle');
  const nav = document.querySelector('#nav-links');
  toggle?.addEventListener('click', () => {
    const open = toggle.getAttribute('aria-expanded') !== 'true';
    toggle.setAttribute('aria-expanded', String(open));
    nav.classList.toggle('open', open);
  });
  document.querySelector('#print-brief')?.addEventListener('click', () => window.print());
}
