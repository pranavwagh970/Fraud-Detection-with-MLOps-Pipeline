import { readFile } from 'node:fs/promises';

const base = (process.argv[2] || 'https://triage-studio.vercel.app').replace(/\/$/, '');
const examples = JSON.parse(await readFile(new URL('../frontend/src/examples.json', import.meta.url), 'utf8'));

async function request(path, body) {
  const response = await fetch(`${base}${path}`, {
    method: body ? 'POST' : 'GET',
    headers: body ? { 'Content-Type': 'application/json' } : undefined,
    body: body ? JSON.stringify(body) : undefined,
    signal: AbortSignal.timeout(120_000),
  });
  const contentType = response.headers.get('content-type') || '';
  if (!response.ok || !contentType.includes('application/json')) {
    throw new Error(`${path} returned HTTP ${response.status} (${contentType || 'unknown content type'}).`);
  }
  return response.json();
}

try {
  const health = await request('/api/health');
  if (health.status !== 'ok') throw new Error('API health check did not report ok.');
  console.log('Health:', health);
  for (const name of ['routine', 'review']) {
    const result = await request('/api/predict', examples[name]);
    if (!['approve', 'review'].includes(result.action) || typeof result.risk_score !== 'number') {
      throw new Error(`Unexpected prediction for ${name}.`);
    }
    console.log(`${name}:`, result);
  }
} catch (error) {
  console.error(error.message);
  process.exitCode = 1;
}
