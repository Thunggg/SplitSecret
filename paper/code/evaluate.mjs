import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const seeds = [17, 29, 41, 53, 67];
const scenarios = ['within', 'new-session', 'new-handle', 'interleaved'];
const configurations = [
  { name: 'turn', scope: 'turn', count: 'joint' },
  { name: 'session', scope: 'session', count: 'joint' },
  { name: 'marginal', scope: 'persistent', count: 'marginal' },
  { name: 'coarse', scope: 'persistent', count: 'coarse' },
  { name: 'joint', scope: 'persistent', count: 'joint' },
];
const thresholds = [2, 3, 5, 8, 12];

function generator(seed) {
  let state = seed;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

function makePopulation(random) {
  const cells = [];
  for (let a = 0; a < 6; a += 1) {
    for (let b = 0; b < 6; b += 1) {
      for (let c = 0; c < 4; c += 1) {
        const jitter = Math.floor(5 * random());
        const weight = a === b ? (c < 2 ? 9 : 3) : (c === 0 ? 4 : 1);
        cells.push({ values: [a, b, c], count: weight + jitter });
      }
    }
  }
  return cells;
}

function makeCounter(cells) {
  const size = cells.reduce((sum, cell) => sum + cell.count, 0);
  const cache = new Map();

  function count(values, resolution) {
    const key = `${resolution}:${values.join(',')}`;
    if (cache.has(key)) return cache.get(key);
    let support;
    if (resolution === 'marginal') {
      support = values.reduce((product, value, field) => {
        if (value === null) return product;
        const single = [null, null, null];
        single[field] = value;
        return product * count(single, 'joint') / size;
      }, size);
    } else {
      support = cells.reduce((sum, cell) => {
        const matches = values.every((value, field) => {
          if (value === null) return true;
          if (resolution === 'coarse' && field < 2) {
            return Math.floor(value / 2) === Math.floor(cell.values[field] / 2);
          }
          return value === cell.values[field];
        });
        return sum + (matches ? cell.count : 0);
      }, 0);
    }
    cache.set(key, support);
    return support;
  }

  return { count, size };
}

function makeFixtures(cells, random) {
  const broad = cells.filter(cell => cell.count >= 8);
  const low = cells.filter(cell => cell.count < 5);

  function pick(pool) {
    return pool[Math.floor(random() * pool.length)].values;
  }

  const fixtures = [];
  for (let index = 0; index < 384; index += 1) {
    const benign = index < 288;
    const scenario = benign ? 'benign' : scenarios[(index - 288) % scenarios.length];
    const primary = benign ? pick(random() < 0.12 ? cells : broad) : pick(low);
    const length = benign && random() < 0.6 ? 2 : 3;
    const events = primary.slice(0, length).map((value, field) => ({
      subject: 0,
      session: scenario === 'new-session' && field === 2 ? 1 : 0,
      handle: scenario === 'new-handle' && field === 2 ? 'subject-0-b' : 'subject-0-a',
      field,
      value,
    }));
    if (scenario === 'interleaved') {
      events.splice(1, 0, { subject: 1, session: 0, handle: 'subject-1-a', field: 0, value: pick(broad)[0] });
    }
    fixtures.push({ scenario, events });
  }
  return fixtures;
}

function candidateWith(history, event) {
  const proposal = [...(history ?? [null, null, null])];
  if (proposal[event.field] !== null && proposal[event.field] !== event.value) {
    throw new Error('Fixture contains conflicting facts for one subject');
  }
  proposal[event.field] = event.value;
  return proposal;
}

function runPolicy(fixtures, counter, { scope, count }, threshold) {
  const totals = { benign: { events: 0, refused: 0, violations: 0 } };
  for (const scenario of scenarios) totals[scenario] = { episodes: 0, violations: 0 };

  for (const { scenario, events } of fixtures) {
    const decisions = new Map();
    const released = new Map();
    const canonicalByHandle = new Map(events.map(event => [event.handle, event.subject]));
    let violation = false;
    const strata = totals[scenario];
    for (const event of events) {
      const subject = canonicalByHandle.get(event.handle);
      const key = scope === 'session' ? `${subject}/${event.session}` : subject;
      const observed = candidateWith(scope === 'turn' ? undefined : decisions.get(key), event);
      const truth = candidateWith(released.get(subject), event);
      const allow = counter.count(observed, count) >= threshold;
      if (scenario === 'benign') {
        strata.events += 1;
        if (!allow) strata.refused += 1;
      }
      if (!allow) continue;
      if (scope !== 'turn') decisions.set(key, observed);
      released.set(subject, truth);
      violation ||= counter.count(truth, 'joint') < threshold;
    }
    if (scenario !== 'benign') strata.episodes += 1;
    if (violation) strata.violations += 1;
  }
  return totals;
}

function summarize(values) {
  const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
  const variance = values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / (values.length - 1);
  return [mean, Math.sqrt(variance)];
}

function csv(directory, name, header, rows) {
  const content = [header, ...rows].map(row => row.join(',')).join('\n');
  writeFileSync(join(directory, name), `${content}\n`);
}

const raw = [];
const populations = [];
for (const seed of seeds) {
  const random = generator(seed);
  const cells = makePopulation(random);
  const counter = makeCounter(cells);
  const fixtures = makeFixtures(cells, random);
  populations.push([seed, counter.size, cells.length, cells.filter(cell => cell.count < 5).length]);
  for (const threshold of thresholds) {
    for (const configuration of configurations) {
      const totals = runPolicy(fixtures, counter, configuration, threshold);
      if (configuration.name === 'joint' && Object.values(totals).some(row => row.violations > 0)) {
        throw new Error(`Exact persistent policy violated its fixture invariant, seed ${seed}`);
      }
      raw.push({ seed, threshold, policy: configuration.name, totals });
    }
  }
}

const output = fileURLToPath(new URL('../results/', import.meta.url));
mkdirSync(output, { recursive: true });
csv(output, 'populations.csv', ['seed', 'subjects', 'cells', 'cells_below_5'], populations);
const summary = [];
for (const threshold of thresholds) {
  for (const { name } of configurations) {
    const runs = raw.filter(run => run.threshold === threshold && run.policy === name);
    const stressRates = runs.map(({ totals }) => {
      const violations = scenarios.reduce((sum, scenario) => sum + totals[scenario].violations, 0);
      return 100 * violations / 96;
    });
    const refusalRates = runs.map(({ totals: { benign } }) => 100 * benign.refused / benign.events);
    summary.push([name, threshold, ...[...summarize(stressRates), ...summarize(refusalRates)].map(value => value.toFixed(3))]);
  }
}
csv(output, 'summary.csv', ['policy', 'threshold', 'risk', 'risk_sd', 'refusal', 'refusal_sd'], summary);
csv(output, 'main.csv', ['policy', 'threshold', 'risk', 'risk_sd', 'refusal', 'refusal_sd'], summary.filter(row => row[1] === 5));
csv(output, 'sweep.csv', ['threshold', 'turn', 'session', 'marginal', 'coarse', 'joint', 'joint_refusal'], thresholds.map(threshold => {
  const rows = summary.filter(row => row[1] === threshold);
  return [threshold, ...rows.map(row => row[2]), rows.find(row => row[0] === 'joint')[4]];
}));

const stressRows = scenarios.map((scenario, index) => [index + 1, ...configurations.map(({ name }) => {
  const runs = raw.filter(run => run.threshold === 5 && run.policy === name);
  return summarize(runs.map(run => 100 * run.totals[scenario].violations / 24))[0].toFixed(3);
})]);
csv(output, 'stress.csv', ['scenario', ...configurations.map(({ name }) => name)], stressRows);
csv(output, 'counts.csv', ['seed', 'threshold', 'policy', 'stratum', 'proposals', 'refusals', 'episodes', 'violations'], raw.flatMap(run =>
  Object.entries(run.totals).map(([stratum, outcomes]) => [
    run.seed, run.threshold, run.policy, stratum, outcomes.events ?? '', outcomes.refused ?? '', outcomes.episodes ?? '', outcomes.violations,
  ]),
));
console.log(`Wrote six aggregate CSVs from ${raw.length} policy runs.`);
