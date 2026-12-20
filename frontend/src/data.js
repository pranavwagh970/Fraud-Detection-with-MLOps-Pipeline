import evaluation from '../../reports/final-evaluation.json';
import drift from '../../reports/drift-summary.json';
import latency from '../../reports/latency-docker.json';
import examples from './examples.json';

export { evaluation, drift, latency, examples };

export const validation = [
  { capacity: 0.1, precision: 97.6, recall: 73.2, reviews: 42, caught: 41, falseAlerts: 1, missed: 15 },
  { capacity: 0.2, precision: 64.0, recall: 85.7, reviews: 75, caught: 48, falseAlerts: 27, missed: 8 },
  { capacity: 0.5, precision: 40.3, recall: 89.3, reviews: 124, caught: 50, falseAlerts: 74, missed: 6 },
  { capacity: 1.0, precision: 12.3, recall: 91.1, reviews: 415, caught: 51, falseAlerts: 364, missed: 5 },
];

export const formatNumber = (value) => new Intl.NumberFormat('en-US').format(value);
export const percent = (value) => `${(value * 100).toFixed(1)}%`;
