const DEFAULTS = {steps: 5, persistence: .70, cap: 100};
const sum = values => values.reduce((total, value) => total + value, 0);
const mean = values => sum(values) / values.length;
const draw = value => value.toFixed(1);

export function propagate(matrix, initial, severity = 1, spillover = .45, options = DEFAULTS) {
  const {steps, persistence, cap} = options;
  const clip = value => Math.min(cap, Math.max(0, value));
  let stress = initial.map(value => clip(value * severity));
  const path = [stress];
  for (let step = 0; step < steps; step++) {
    stress = stress.map((value, target) => {
      const arrival = matrix.reduce((total, row, origin) => total + row[target] * stress[origin], 0);
      return clip(persistence * value + spillover * arrival);
    });
    path.push(stress);
  }
  return path;
}

export function scenarioResult(data, name, severity) {
  if (!Object.hasOwn(data.presets, name) || !Number.isFinite(severity) || severity < .5 || severity > 1.5) {
    throw new Error('Invalid scenario');
  }
  const initial = data.presets[name];
  const uniform = data.matrix.map((row, i) => row.map((_, j) => i === j ? 0 : 1 / (row.length - 1)));
  const options = {...DEFAULTS, ...data};
  const path = propagate(data.matrix, initial, severity, data.spillover, options);
  const equalLinks = propagate(uniform, initial, severity, data.spillover, options);
  const noSpill = propagate(data.matrix, initial, severity, 0, options);
  const comparison = data.banks.map((bank, i) => {
    const observed = path.at(-1)[i];
    const equal = equalLinks.at(-1)[i];
    return {bank, observed, equal, difference: observed - equal, isolated: noSpill.at(-1)[i]};
  });
  return {path, uniform: equalLinks, noSpill, comparison};
}

export function scenarioCells({difference, observed, equal, isolated}) {
  const signed = Math.abs(difference) < .05 ? '0.0' : (difference > 0 ? '+' : '') + draw(difference);
  return [signed, draw(observed), draw(equal), draw(isolated)];
}

export function propagationNote({steps, persistence, spillover}) {
  const growth = ((persistence + spillover) ** steps).toFixed(3);
  return 'Each step retains ' + Math.round(persistence * 100) + '% of prior stress and transmits '
    + Math.round(spillover * 100) + '% through outgoing links. If every bank sends its full share '
    + 'and the cap never binds, total intensity ends at ' + growth + ' times its starting level after '
    + steps + ' steps. The network redistributes that intensity among banks.';
}

function displayScenario(data, selection, result) {
  const {name, severity} = selection;
  const first = result.path[0];
  const final = result.path.at(-1);
  const capCount = final.filter(value => value >= data.cap).length;
  const set = (id, value) => { document.getElementById(id).textContent = value; };
  set('severity-label', severity + '%');
  set('scenario-caption', name + ' at ' + severity + '% severity');
  set('scenario-status', name + ' at ' + severity + '% severity. Outputs updated.');
  set('initial-mean', draw(mean(first)));
  set('final-mean', draw(mean(final)));
  set('cap-count', capCount + ' / ' + final.length);

  const tbody = document.getElementById('scenario-rows');
  tbody.replaceChildren();
  result.comparison.forEach(comparison => {
    const row = tbody.insertRow();
    const heading = document.createElement('th');
    heading.scope = 'row';
    heading.textContent = comparison.bank;
    row.append(heading);
    for (const value of scenarioCells(comparison)) row.insertCell().textContent = value;
  });

  const leaders = data.banks.filter((_, i) => draw(final[i]) === draw(Math.max(...final)));
  set('leader-note', capCount === final.length
    ? 'Every bank reaches the intensity cap, leaving a tie at the final step.'
    : 'The highest final intensity is ' + draw(Math.max(...final)) + ' for ' + leaders.join(', ') + '.');
  const incoming = data.spillover * data.matrix.reduce((total, row, i) => total + row[0] * first[i], 0);
  const retained = data.persistence * first[0];
  set('step-example', 'In the first step, ' + data.banks[0] + ' retains ' + retained.toFixed(2)
    + ' points of its own stress and receives ' + incoming.toFixed(2)
    + ' points from peers. Its final first-step intensity is ' + result.path[1][0].toFixed(2) + '.');

  const path = document.getElementById('scenario-paths');
  path.replaceChildren(...result.path.map((step, i) => {
    const line = document.createElement('p');
    line.textContent = 'Step ' + i + ' · ' + data.banks.map((bank, j) => bank + ' ' + draw(step[j])).join(' · ');
    return line;
  }));
}

function mountScenario(source) {
  const data = JSON.parse(source.textContent);
  const params = new URLSearchParams(location.search);
  const preset = document.getElementById('scenario-preset');
  const slider = document.getElementById('severity');
  const requested = Number(params.get('severity') || 100);
  const validSeverity = Number.isFinite(requested) && requested >= 50 && requested <= 150;
  let selection = {
    name: Object.hasOwn(data.presets, params.get('scenario')) ? params.get('scenario') : data.default,
    severity: validSeverity ? Math.round(requested / 10) * 10 : 100
  };

  if (!preset) {
    const attached = document.getElementById('attached-scenario');
    if (attached && Object.hasOwn(data.presets, params.get('scenario'))) {
      const {path} = scenarioResult(data, selection.name, selection.severity / 100);
      attached.hidden = false;
      attached.textContent = selection.name + ' at ' + selection.severity + '% severity. Mean modeled intensity rises from '
        + draw(mean(path[0])) + ' to ' + draw(mean(path.at(-1))) + ' over ' + data.steps + ' steps.';
    }
    return;
  }

  function update(writeUrl = false) {
    selection = {name: preset.value, severity: Number(slider.value)};
    const result = scenarioResult(data, selection.name, selection.severity / 100);
    displayScenario(data, selection, result);
    const query = new URLSearchParams({scenario: selection.name, severity: String(selection.severity)});
    const review = document.getElementById('scenario-review');
    review.search = query.toString();
    if (writeUrl) history.replaceState(null, '', location.pathname + '?' + query);
  }

  preset.value = selection.name;
  slider.value = selection.severity;
  preset.addEventListener('change', () => update(true));
  slider.addEventListener('input', () => update(true));
  document.getElementById('scenario-reset').addEventListener('click', () => {
    preset.value = data.default;
    slider.value = 100;
    update(true);
  });
  document.getElementById('copy-scenario').addEventListener('click', async () => {
    update(true);
    const status = document.getElementById('scenario-status');
    try {
      await navigator.clipboard.writeText(location.href);
      status.textContent = 'Scenario link copied.';
    } catch {
      status.textContent = 'The address bar contains the shareable scenario link.';
    }
  });
  update();
  document.getElementById('scenario-controls').hidden = false;
}

if (typeof document !== 'undefined') {
  const source = document.getElementById('scenario-data');
  if (source) mountScenario(source);
}
