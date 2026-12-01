/* Run against the site with Playwright installed locally or on NODE_PATH. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { chromium } = require('playwright');

async function main() {
  const base = process.env.BASE_URL || 'http://127.0.0.1:8765';
  const output = process.env.QA_OUTPUT || 'build/browser-check';
  fs.mkdirSync(output, {recursive: true});
  const browser = await chromium.launch({
    headless: true,
    executablePath: process.env.CHROME_EXECUTABLE || undefined
  });
  const routes = ['', 'risk', 'decision', 'scenarios', 'models', 'performance', 'research', 'review'];
  const current = JSON.parse(fs.readFileSync('artifacts/current/case.json', 'utf8'));
  const date = current.live_snapshot?.feature_date ?? new Date(Date.now() - 86400000).toISOString().slice(0, 10);
  const severeScore = 85;
  const scoreRecord = {
    ...current.score_record,
    history: [...current.score_record.history.slice(0, -1), {date, score: severeScore}]
  };
  const fixture = {
    schema_version: 1, refresh_id: 'live-test', feature_date: date, frozen_through: current.results.end,
    checked_at: new Date().toISOString(), score: severeScore, regime: 'Severe',
    history: [...current.history.slice(-20), {date, score: severeScore}],
    score_record: scoreRecord,
    components: current.components, correlations: current.correlation,
    mean_correlation: current.mean_correlation, correlation_lookback: current.correlation_lookback,
    scenarios: current.scenarios,
    sources: Object.fromEntries(['market', 'macro'].map(key => {
      const source = current.provenance[key];
      return [key, {...source, last_observation: source.quality.last_observation}];
    })),
    portfolio: {start: current.paper_run.start, value: current.paper_run.metrics.ending_value,
      initial_capital: current.paper_run.capital, max_drawdown: current.paper_run.metrics.max_drawdown,
      cash: current.actual_weights.at(-1), target_daily_shortfall: current.proposal.daily_cvar_95,
      cash_limits: {min: current.proposal.constraints.min_cash_weight, max: current.proposal.constraints.max_cash_weight},
      cash_guidance: current.guidance.cash_text, constraints: current.proposal.constraint_checks,
      target_cash: current.proposal.weights.at(-1), allocation: current.allocation_rows, review: current.review},
    macro: {...current.macro, ca_5y: 3},
    macro_dates_used: Object.fromEntries(['policy_rate', 'ca_2y', 'ca_5y', 'ca_10y'].map(key => [key, date]))
  };
  const errors = [];
  try {
    for (const width of [320, 390, 768, 1280]) {
      const page = await browser.newPage({ viewport: { width, height: 900 } });
      page.on('pageerror', error => errors.push(error.message));
      let calls = 0;
      let payload = fixture;
      await page.route('**/api/refresh', async route => {
        calls++;
        assert.equal(route.request().method(), 'GET');
        await route.fulfill(payload ? {json: payload} : {status: 503, json: {error: 'Provider unavailable.'}});
      });
      for (const slug of routes) {
        const response = await page.goto(base + '/' + slug);
        assert.equal(response.status(), 200);
        assert.equal(await page.locator('h1').count(), 1);
        if (slug !== 'review') await page.locator('#live-results').waitFor({state: 'visible'});
        assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), slug + ' overflows at ' + width);
        await page.keyboard.press('Tab');
        assert.equal(await page.locator(':focus').innerText(), 'Skip to main content');
        await page.keyboard.press('Enter');
        assert.equal(await page.locator(':focus').getAttribute('id'), 'main-content');
        if (!slug) {
          assert.match(await page.locator('#ppo-follow-up').innerText(), /2024–25.*slightly smaller tail losses/);
          assert.match(await page.locator('#market-analog').innerText(),
            /historical record, 356 of 367 Severe sessions \(97.0%\).*zero Severe starting sessions/si);
          assert.ok(!(await page.locator('main').innerText()).includes('Outcomes observed through'));
          assert.equal(await page.locator('main .saved-analysis').count(), 0);
        } else if (slug === 'performance') {
          const chart = page.locator('.study-visuals');
          assert.equal(await chart.locator('.interval-row').count(), 4);
          assert.match(await chart.innerText(), /-34.84 \[-73.37, -3.03\].*\+1.21 \[\+0.71, \+1.77\]/s);
          const [a, b] = await chart.locator('figure').evaluateAll(nodes => nodes.map(node => {
            const {x, y} = node.getBoundingClientRect();
            return {x, y};
          }));
          assert.ok(width <= 760 ? b.y > a.y : b.x > a.x);
          await page.getByText('Exposure in every period', {exact: true}).focus();
          await page.keyboard.press('Enter');
          assert.equal(await page.getByText('No observations', {exact: true}).count(), 4);
          await page.keyboard.press('Enter');
          assert.match(await page.locator('#fixed-cash-study').innerText(), /inconclusive.*-10.37 \[-23.00, \+1.10\]/s);
        } else if (slug === 'decision') {
          assert.equal(await page.locator('#september-case > details').getAttribute('open'), null);
          assert.match(await page.locator('#review').innerText(), /Model inputs through.*worst 5% of historical daily outcomes/s);
        } else if (slug === 'review') {
          assert.match(await page.locator('h1').innerText(), /Sep 4, 2026 case study/);
          assert.match(await page.locator('main').innerText(), /proposed 10% cash against 20–35%/);
        }
        await page.screenshot({path: path.join(output, width + '-' + (slug || 'overview') + '.png')});
      }
      assert.equal(calls, 1, 'The initial provider check is shared across navigation.');
      await page.goto(base + '/');
      const menu = page.locator('#nav-toggle');
      if (await menu.isVisible()) {
        await menu.focus();
        await page.keyboard.press('Enter');
        assert.equal(await menu.getAttribute('aria-expanded'), 'true');
        await page.keyboard.press('Tab');
        await page.keyboard.press('Tab');
        assert.equal(await page.locator(':focus').innerText(), 'Score history');
        await Promise.all([page.waitForURL('**/risk'), page.keyboard.press('Enter')]);
      }
      await page.goto(base + '/scenarios');
      const liveDifference = page.locator('#live-scenarios tbody tr td:first-of-type');
      const initialDifferences = await liveDifference.allTextContents();
      const alternate = (await page.locator('#live-preset option').allTextContents())
        .find(name => name !== fixture.scenarios.default);
      await page.selectOption('#live-preset', {label: alternate});
      assert.notDeepEqual(await liveDifference.allTextContents(), initialDifferences);
      await page.selectOption('#live-preset', {label: 'Liquidity squeeze'});
      const beforeSeverity = await liveDifference.allTextContents();
      await page.locator('#live-severity').focus();
      await page.keyboard.press('End');
      assert.match(await page.locator('#live-scenarios [role=status]').innerText(), /Liquidity squeeze at 150%/);
      assert.notDeepEqual(await liveDifference.allTextContents(), beforeSeverity);
      await page.locator('.saved-analysis > summary').click();
      for (const preset of await page.locator('#scenario-preset option').allTextContents()) {
        await page.selectOption('#scenario-preset', {label: preset});
        const slider = page.locator('#severity');
        await slider.focus();
        for (const key of ['Home', 'End']) {
          await page.keyboard.press(key);
          const expected = key === 'Home' ? '50' : '150';
          assert.equal(await slider.inputValue(), expected);
          assert.equal(await page.locator('#scenario-rows tr').count(), 6);
          assert.ok((await page.locator('#scenario-status').innerText()).includes(preset + ' at ' + expected + '%'));
        }
      }
      const sharedScenario = page.url();
      const checks = await browser.newPage({javaScriptEnabled: false, viewport: { width, height: 900 }});
      await checks.goto(base + '/scenarios');
      assert.equal(await checks.locator('#scenario-rows tr').count(), 6);
      assert.ok(await checks.getByRole('link', {name: 'Score history', exact: true}).isVisible());
      await checks.close();
      await page.reload();
      assert.equal(page.url(), sharedScenario);
      await page.locator('#scenario-status').filter({hasText: '150%'}).waitFor();
      assert.match(await page.locator('#scenario-status').innerText(), /150%/);
      await page.locator('#scenario-review').click();
      await page.locator('#attached-scenario').waitFor({state: 'visible'});
      assert.match(await page.locator('#attached-scenario').innerText(), /150%/);
      await page.goto(base + '/scenarios' + new URL(sharedScenario).search);
      await page.locator('#scenario-reset').click();
      assert.equal(await page.locator('#severity').inputValue(), '100');
      await page.goto(base + '/');
      const agentLink = page.getByRole('link', {name: 'Learn about the refresh agent'});
      await agentLink.click();
      const dialog = page.getByRole('dialog', {name: 'How the data refresh agent works'});
      assert.ok(await dialog.isVisible());
      assert.match(await dialog.innerText(), /Yahoo Finance.*Bank of Canada Valet/);
      await page.keyboard.press('Escape');
      assert.ok(!(await dialog.isVisible()));
      assert.equal(await page.locator(':focus').innerText(), await agentLink.innerText());
      await page.selectOption('.history-range', 'all');
      assert.match(await page.locator('.chart-caption').innerText(), new RegExp(scoreRecord.history.length + ' complete'));
      await page.getByRole('link', {name: 'How to read the score'}).click();
      await page.getByRole('dialog', {name: 'How to read the contagion score'}).getByRole('button', {name: 'Close'}).click();
      await page.getByRole('link', {name: 'How to read the forward test'}).click();
      await page.getByRole('dialog', {name: 'How the forward test works'}).getByRole('button', {name: 'Close'}).click();
      await page.getByRole('link', {name: 'Learn about the PPO agents'}).click();
      await page.getByRole('dialog', {name: 'How to read the PPO backtest'}).getByRole('button', {name: 'Close'}).click();
      assert.equal(await page.locator('#live-results').getByText('Research disposition').count(), 0);
      const next = new Date(Date.parse(date) + 86400000).toISOString().slice(0, 10);
      payload = {...fixture, refresh_id: 'live-new-inputs', feature_date: next, score: 99.9,
        history: [...fixture.history, {date: next, score: 99.9}],
        score_record: {pct_below: 1, median: scoreRecord.median, prior_sessions: scoreRecord.history.length,
          history: [...scoreRecord.history, {date: next, score: 99.9}]}};
      await page.locator('#check-update').click();
      await page.locator('#live-session').filter({hasText: next}).waitFor();
      assert.match(await page.locator('#live-results .metric-number').innerText(), /99\.9/);
      assert.equal(await page.locator('.history-range').inputValue(), 'all');
      assert.ok(!(await page.locator('.page-heading').innerText()).includes(current.manifest.feature_date));
      await page.goto(base + '/risk#composite-score');
      await page.locator('#live-results').waitFor({state: 'visible'});
      await page.locator('#composite-score caption').filter({hasText: '99.9 / 100'}).waitFor();
      await page.locator('#check-update').click();
      await page.locator('#update-status').filter({hasText: 'No input changes'}).waitFor();
      payload = null;
      await page.locator('#check-update').click();
      await page.locator('#update-status').filter({hasText: 'Provider unavailable.'}).waitFor();
      assert.equal(calls, 4);
      assert.ok(await page.locator('#live-results').isVisible());
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
      await page.close();
    }
    const page = await browser.newPage();
    await page.route('**/api/refresh', route => route.fulfill({json: fixture}));
    for (const {source, destination} of require('../vercel.json').redirects) {
      const response = await page.goto(base + source);
      assert.equal(response.status(), 200, source);
      const url = new URL(page.url());
      assert.equal(url.pathname + url.hash, destination);
      if (url.hash) assert.equal(await page.locator(url.hash).count(), 1, destination);
    }
    const manifest = await (await page.request.get(base + '/snapshot-manifest.json')).json();
    const catalogue = await (await page.request.get(base + '/publication-catalog.json')).json();
    const paths = ['case.json', 'ppo-stress-study.json', 'ppo-stress-exposure.json',
      'fixed-cash-evidence.json', 'fixed-cash-results.csv', 'review.md'];
    if (current.live_snapshot) {
      paths.push('market-snapshot.json');
      const fallback = await browser.newPage({viewport: {width: 390, height: 900}});
      await fallback.route('**/api/refresh', route => route.fulfill({status: 503, json: {error: 'Providers unavailable'}}));
      await fallback.goto(base + '/');
      await fallback.locator('#live-session').filter({hasText: 'Last verified close ' + date}).waitFor();
      await fallback.locator('#update-status').filter({hasText: 'Providers unavailable'}).waitFor();
      await fallback.locator('#live-results').waitFor({state: 'visible'});
      assert.match(await fallback.locator('#live-results .metric-number').innerText(),
        new RegExp(current.live_snapshot.score.toFixed(1)));
      await fallback.close();

      const withoutScripts = await browser.newPage({javaScriptEnabled: false, viewport: {width: 390, height: 900}});
      await withoutScripts.goto(base + '/');
      assert.equal(await withoutScripts.locator('#published-market time').getAttribute('datetime'), date);
      await withoutScripts.close();
    }
    for (const file of paths) {
      const location = manifest.case_url + file;
      const response = await page.request.get(base + location);
      assert.equal(response.status(), 200, location);
      assert.equal(require('node:crypto').createHash('sha256').update(await response.body()).digest('hex'),
        catalogue.files[location.slice(1)], file);
    }
    const old = Object.keys(catalogue.files).find(file =>
      file.endsWith('/ppo-stress-study.json') && !file.startsWith(manifest.case_url.slice(1)));
    assert.ok(old, 'Prior PPO snapshot remains available.');
    const previous = await page.request.get(base + '/' + old);
    assert.equal(previous.status(), 200);
    assert.equal(require('node:crypto').createHash('sha256').update(await previous.body()).digest('hex'), catalogue.files[old]);
    assert.deepEqual(errors, []);
    console.log('Eight routes passed at four widths. Repeated checks, failed refresh, keyboard navigation, scenarios and legacy redirects passed.');
    if (process.env.LIVE_REFRESH === '1') {
      const live = await browser.newPage({viewport: {width: 390, height: 900}});
      const firstCheck = live.waitForResponse(result => new URL(result.url()).pathname === '/api/refresh');
      await live.goto(base + '/');
      const initial = await firstCheck;
      assert.equal(initial.status(), 200, await initial.text());
      await live.locator('#live-results').waitFor({state: 'visible'});
      const response = live.waitForResponse(result => new URL(result.url()).pathname === '/api/refresh');
      await live.getByRole('button', {name: 'Check for updated data'}).click();
      const reply = await response;
      const data = await reply.json();
      assert.equal(reply.status(), 200, JSON.stringify(data));
      await live.locator('#live-session').filter({hasText: data.feature_date}).waitFor();
      assert.ok(await live.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
      assert.equal(data.frozen_through, current.results.end);
      await live.screenshot({path: path.join(output, 'live-refresh-390.png')});
      await live.goto(base + '/decision#review');
      await live.locator('#review .callout').waitFor();
      assert.match(await live.locator('#review').innerText(), new RegExp((data.portfolio.target_cash * 100).toFixed(1)));
      await live.getByRole('link', {name: 'Why does the simulation hold cash?'}).first().click();
      assert.match(await live.locator('#cash-evidence').innerText(),
        new RegExp((data.portfolio.target_cash * 100).toFixed(1)));
      await live.keyboard.press('Escape');
      await live.goto(base + '/scenarios');
      assert.equal(await live.locator('#live-scenarios tbody tr').count(), 6);
      console.log('The live button returned ' + data.feature_date + ', score ' + data.score.toFixed(1)
        + ' (' + data.regime + '), proposed cash ' + (data.portfolio.target_cash * 100).toFixed(1) + '%.');
    }
  } finally {
    await browser.close();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
