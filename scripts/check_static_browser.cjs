/* Run against the read-only site with Playwright installed locally or on NODE_PATH. */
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
  const errors = [];
  try {
    for (const width of [320, 390, 768, 1280]) {
      const page = await browser.newPage({ viewport: { width, height: 900 } });
      page.on('pageerror', error => errors.push(error.message));
      for (const slug of routes) {
        const response = await page.goto(base + '/' + slug);
        assert.equal(response.status(), 200);
        assert.equal(await page.locator('h1').count(), 1);
        assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), slug + ' overflows at ' + width);
        await page.keyboard.press('Tab');
        assert.equal(await page.locator(':focus').innerText(), 'Skip to main content');
        await page.keyboard.press('Enter');
        assert.equal(await page.locator(':focus').getAttribute('id'), 'main-content');
        await page.screenshot({path: path.join(output, width + '-' + (slug || 'overview') + '.png')});
      }
      await page.goto(base + '/');
      const menu = page.locator('#nav-toggle');
      if (await menu.isVisible()) {
        await menu.focus();
        await page.keyboard.press('Enter');
        assert.equal(await menu.getAttribute('aria-expanded'), 'true');
        await page.keyboard.press('Tab');
        await page.keyboard.press('Tab');
        assert.equal(await page.locator(':focus').innerText(), 'Risk');
        await Promise.all([page.waitForURL('**/risk'), page.keyboard.press('Enter')]);
      }
      await page.goto(base + '/scenarios');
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
      assert.ok(await checks.getByRole('link', {name: 'Risk', exact: true}).isVisible());
      await checks.close();
      await page.reload();
      assert.equal(page.url(), sharedScenario);
      assert.match(await page.locator('#scenario-status').innerText(), /150%/);
      await page.locator('#scenario-review').click();
      assert.match(await page.locator('#attached-scenario').innerText(), /150%/);
      await page.goto(base + '/scenarios' + new URL(sharedScenario).search);
      await page.locator('#scenario-reset').click();
      assert.equal(await page.locator('#severity').inputValue(), '100');
      await page.locator('#check-update').click();
      await page.locator('#update-status').filter({hasText: 'latest published case'}).waitFor();
      await page.close();
    }
    const page = await browser.newPage();
    for (const {source, destination} of require('../vercel.json').redirects) {
      const response = await page.goto(base + source);
      assert.equal(response.status(), 200, source);
      const url = new URL(page.url());
      assert.equal(url.pathname + url.hash, destination);
      if (url.hash) assert.equal(await page.locator(url.hash).count(), 1, destination);
    }
    assert.deepEqual(errors, []);
    console.log('All eight pages passed at four widths. Keyboard navigation, shared scenarios, no-script layouts, update and all twelve redirects passed.');
  } finally {
    await browser.close();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
