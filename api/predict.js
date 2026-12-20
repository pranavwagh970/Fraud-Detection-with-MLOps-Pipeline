import { relay } from './_backend.js';

export default function handler(req, res) {
  return relay(req, res, 'predict', 'POST');
}
