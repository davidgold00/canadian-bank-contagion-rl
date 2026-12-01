import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {refreshData, validateRefresh} from '../src/dashboard/assets/update.js';
import {propagate, scenarioResult} from '../src/dashboard/assets/scenario.js';
const saved = JSON.parse(await readFile(new URL('../artifacts/current/case.json', import.meta.url), 'utf8'));
const featureDate = saved.manifest.feature_date;
const example = {
  schema_version: 1, refresh_id: 'live-test', feature_date: featureDate, frozen_through: saved.results.end,
  checked_at: saved.manifest.generated_at, score: saved.score, regime: saved.regime,
  history: saved.history.slice(-21),
  score_record: saved.score_record,
  components: saved.components, correlations: saved.correlation, correlation_lookback: 63,
  mean_correlation: saved.mean_correlation, scenarios: saved.scenarios,
  portfolio: {start: saved.paper_run.start, value: saved.paper_run.metrics.ending_value,
    initial_capital: saved.paper_run.capital, max_drawdown: saved.paper_run.metrics.max_drawdown,
    cash: saved.actual_weights.at(-1), target_daily_shortfall: saved.proposal.daily_cvar_95,
    cash_limits: {min: saved.proposal.constraints.min_cash_weight, max: saved.proposal.constraints.max_cash_weight},
    cash_guidance: saved.guidance.cash_text, constraints: saved.proposal.constraint_checks,
    target_cash: saved.proposal.weights.at(-1), review: saved.review, allocation: saved.allocation_rows},
  sources: Object.fromEntries(['market', 'macro'].map(key => {
    const source = saved.provenance[key];
    return [key, {...source, last_observation: source.quality.last_observation}];
  })),
  macro: {...saved.macro, ca_5y: 3.5},
  macro_dates_used: Object.fromEntries(['policy_rate', 'ca_2y', 'ca_5y', 'ca_10y'].map(key => [key, featureDate]))
};

test('each check reaches the live provider endpoint', async () => {
  const calls = [];
  const fetcher = async (url, options) => {
    calls.push({url, cache: options.cache});
    return {ok: true, json: async () => example};
  };
  assert.equal(await refreshData(fetcher), example);
  assert.equal(await refreshData(fetcher), example);
  assert.deepEqual(calls, Array.from({length: 2}, () => ({url: '/api/refresh', cache: 'no-store'})));
});

test('bad upstream and incomplete responses cannot report success', async () => {
  for (const payload of [{}, null, {...example, portfolio: null}, {...example, score: null},
    {...example, history: []}, {...example, score_record: null},
    {...example, portfolio: {...example.portfolio, constraints: []}}]) {
    assert.throws(() => validateRefresh(payload), /incomplete/);
  }
  await assert.rejects(refreshData(async () => ({ok: false, json: async () => ({error: 'Provider unavailable'})})), /unavailable/);
  await assert.rejects(refreshData(async () => ({ok: false, json: async () => {throw new SyntaxError()}})), /unavailable/);
  await assert.rejects(refreshData(async () => {throw new TypeError('offline')}), /offline/);
});

test('scenario recurrence agrees with saved Python output and saturation',async()=>{
 const c=JSON.parse(await readFile(new URL('../artifacts/current/case.json',import.meta.url),'utf8'));const d=c.scenarios;
 const selected = scenarioResult(d, d.default, 1);
 for (const [actual, expected] of [[selected.path, d.default_path],
   [selected.uniform, d.uniform_path], [selected.noSpill, d.isolated_path]]) {
   assert.equal(actual.length, expected.length);
   for (let i = 0; i < expected.length; i++) {
     assert.equal(actual[i].length, expected[i].length);
     for (let j = 0; j < expected[i].length; j++) {
       assert.ok(Math.abs(actual[i][j] - expected[i][j]) < 1e-10);
     }
   }
 }
 const uniform=Array.from({length:6},(_,i)=>Array.from({length:6},(_,j)=>i===j?0:.2));
 for(const initial of Object.values(d.presets))for(const severity of [.5,1,1.5]){
   const run=propagate(uniform,initial.map(x=>x*severity));
   for(let i=1;i<run.length;i++)if(Math.max(...run[i])<100)assert.ok(Math.abs(run[i].reduce((a,b)=>a+b)-1.15*run[i-1].reduce((a,b)=>a+b))<1e-8);
 }
 assert.deepEqual(propagate(uniform,d.presets['Liquidity squeeze'].map(x=>1.5*x)).at(-1),[100,100,100,100,100,100]);
});


test('scenario difference compares the same shock under either network at each setting', () => {
  const data = saved.scenarios;
  const cases = Object.keys(data.presets).flatMap(preset => [.5, 1, 1.5].map(severity => [preset, severity]));
  const differences = cases.map(([preset, severity]) => {
    const {path, uniform, noSpill, comparison} = scenarioResult(data, preset, severity);
    assert.deepEqual(path[0], uniform[0]);
    assert.deepEqual(path[0], noSpill[0]);
    for (const [i, row] of comparison.entries()) {
      assert.equal(row.bank, data.banks[i]);
      assert.equal(row.difference, path.at(-1)[i] - uniform.at(-1)[i]);
      assert.equal(row.isolated, noSpill.at(-1)[i]);
    }
    return comparison.map(row => row.difference);
  });
  assert.notDeepEqual(differences[0], differences[1]);
  assert.notDeepEqual(differences[0], differences[3]);
  assert.ok(differences.some(values => values.some(value => value < 0) && values.some(value => value > 0)));
});
