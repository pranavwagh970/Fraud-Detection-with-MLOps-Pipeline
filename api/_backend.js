export async function relay(req, res, path, method) {
  if (req.method !== method) {
    res.setHeader('Allow', method);
    return res.status(405).json({ detail: 'Method not allowed.' });
  }
  const base = process.env.RENDER_API_URL;
  if (!base) return res.status(503).json({ detail: 'The scoring API is not configured yet.' });

  try {
    const response = await fetch(`${base.replace(/\/$/, '')}/${path}`, {
      method,
      headers: method === 'POST' ? { 'Content-Type': 'application/json' } : undefined,
      body: method === 'POST' ? JSON.stringify(req.body) : undefined,
      signal: AbortSignal.timeout(110_000),
    });
    return res.status(response.status).json(await response.json());
  } catch {
    return res.status(503).json({ detail: 'The scoring API is waking up or unavailable. Try again shortly.' });
  }
}
