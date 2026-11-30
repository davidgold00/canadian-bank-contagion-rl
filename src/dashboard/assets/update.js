import {showLiveView} from './live_view.js';

const SESSION_KEY = 'northern-signal-live-v1';
const isDate = value => typeof value === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(value)
  && !Number.isNaN(Date.parse(value));

export function validateRefresh(data) {
  const scenario = data?.scenarios;
  const portfolio = data?.portfolio;
  const banks = scenario?.banks;
  const finite = Number.isFinite;
  if (data?.schema_version !== 1 || !isDate(data.feature_date) || !isDate(data.frozen_through) ||
      !finite(Date.parse(data.checked_at)) || !finite(data.score) || data.score < 0 || data.score > 100 ||
      typeof data.regime !== 'string' || !finite(data.mean_correlation) || !finite(data.correlation_lookback) ||
      !Array.isArray(data.components) || !data.components.length ||
      !data.components.every(row => typeof row?.component === 'string' && finite(row.contribution)) ||
      !Array.isArray(banks) || banks.length !== 6 || !Object.hasOwn(scenario.presets ?? {}, scenario.default) ||
      !Array.isArray(scenario.matrix) || scenario.matrix.length !== banks.length ||
      !scenario.matrix.every(row => Array.isArray(row) && row.length === banks.length && row.every(finite)) ||
      !finite(scenario.cap) || !finite(scenario.spillover) || !finite(scenario.persistence) ||
      !Number.isInteger(scenario.steps) || scenario.steps < 1 || scenario.steps > 20 ||
      !Object.values(scenario.presets).every(row => Array.isArray(row) && row.length === banks.length && row.every(finite)) ||
      !banks.every(origin => banks.every(target => finite(data.correlations?.[origin]?.[target]))) ||
      !isDate(portfolio?.start) || !finite(portfolio.value) || !finite(portfolio.target_cash) ||
      typeof portfolio.review?.status !== 'string' || !Array.isArray(portfolio.review.reasons) ||
      !Array.isArray(portfolio.allocation) || !portfolio.allocation.length ||
      !portfolio.allocation.every(row => typeof row?.asset === 'string' &&
        [row.current, row.target, row.delta].every(finite)) ||
      !['policy_rate', 'ca_2y', 'ca_5y', 'ca_10y'].every(key =>
        isDate(data.macro_dates_used?.[key]) && finite(data.macro?.[key])) ||
      !['market', 'macro'].every(key => typeof data.sources?.[key]?.provider === 'string')) {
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
  section.hidden = false;
  let current;
  try {
    const saved = validateRefresh(JSON.parse(sessionStorage.getItem(SESSION_KEY)));
    if (saved.feature_date >= document.body.dataset.featureDate) {
      showLiveView(results, saved);
      current = saved;
    }
  } catch {
    // The refresh works with storage disabled or when starting a new tab.
  }

  button.addEventListener('click', async () => {
    button.disabled = true;
    section.setAttribute('aria-busy', 'true');
    status.textContent = 'Fetching market closes and Bank of Canada observations…';
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 65000);
    try {
      const update = await refreshData(fetch, controller.signal);
      const previousDate = current?.feature_date || document.body.dataset.featureDate;
      if (previousDate && update.feature_date < previousDate) {
        throw new Error('The provider response was older than the displayed session.');
      }
      showLiveView(results, update);
      current = update;
      try { sessionStorage.setItem(SESSION_KEY, JSON.stringify(update)); } catch { /* optional */ }
      status.textContent = update.feature_date === previousDate
        ? 'Checked the providers. The latest complete session is ' + update.feature_date + '.'
        : 'Updated through ' + update.feature_date + '.';
    } catch (error) {
      const message = error.name === 'AbortError' ? 'The refresh timed out.' : error.message;
      status.textContent = navigator.onLine === false
        ? 'You appear to be offline. The last displayed evidence is still available.'
        : message + ' The last displayed evidence is still available.';
    } finally {
      clearTimeout(timer);
      section.removeAttribute('aria-busy');
      button.disabled = false;
    }
  });
}

if (typeof document !== 'undefined') {
  document.documentElement.classList.add('has-js');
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
