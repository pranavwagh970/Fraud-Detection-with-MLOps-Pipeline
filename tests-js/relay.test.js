import assert from 'node:assert/strict';
import test from 'node:test';
import { relay } from '../api/_backend.js';

function response() {
  return {
    code: null, body: null, headers: {},
    setHeader(name, value) { this.headers[name] = value; },
    status(code) { this.code = code; return this; },
    json(body) { this.body = body; return this; },
  };
}

test('rejects methods that do not match the route', async () => {
  const res = response();
  await relay({ method: 'GET' }, res, 'predict', 'POST');
  assert.equal(res.code, 405);
  assert.equal(res.headers.Allow, 'POST');
});

test('reports an unconfigured backend', async () => {
  const original = process.env.RENDER_API_URL;
  delete process.env.RENDER_API_URL;
  try {
    const res = response();
    await relay({ method: 'GET' }, res, 'health', 'GET');
    assert.equal(res.code, 503);
  } finally {
    if (original !== undefined) process.env.RENDER_API_URL = original;
  }
});

test('forwards a prediction and returns the model response', async (context) => {
  const original = process.env.RENDER_API_URL;
  process.env.RENDER_API_URL = 'https://example.test/';
  context.mock.method(globalThis, 'fetch', async (url, options) => {
    assert.equal(url, 'https://example.test/predict');
    assert.equal(options.method, 'POST');
    assert.deepEqual(JSON.parse(options.body), { Amount: 12 });
    return { status: 200, json: async () => ({ action: 'review', risk_score: 0.2 }) };
  });
  try {
    const res = response();
    await relay({ method: 'POST', body: { Amount: 12 } }, res, 'predict', 'POST');
    assert.equal(res.code, 200);
    assert.equal(res.body.action, 'review');
  } finally {
    if (original === undefined) delete process.env.RENDER_API_URL;
    else process.env.RENDER_API_URL = original;
  }
});
