import { useId } from 'react';
import { ArrowRight } from 'lucide-react';

export function BrandMark({ small = false }) {
  return (
    <span className={`brand-mark ${small ? 'brand-mark-small' : ''}`} aria-hidden="true">
      <svg viewBox="0 0 48 48" fill="none">
        <path d="M7 27h8l5-13 7 22 5-14h9" stroke="currentColor" strokeWidth="3.5" strokeLinecap="round" strokeLinejoin="round" />
      </svg>
    </span>
  );
}

function surfacePoint(u, v) {
  const z = Math.exp(-((u - 0.1) ** 2 * 2.4 + (v + 0.12) ** 2 * 3.2))
    + 0.14 * Math.sin(3.1 * u + 1.7 * v);
  return [195 + (u - v) * 88, 118 + (u + v) * 30 - z * 66];
}

export function SignalSurface() {
  const gradient = useId().replaceAll(':', '');
  const lines = [];
  for (let i = 0; i <= 24; i += 1) {
    const fixed = -1 + (2 * i) / 24;
    for (const axis of [0, 1]) {
      const points = Array.from({ length: 65 }, (_, j) => {
        const moving = -1 + (2 * j) / 64;
        const [x, y] = surfacePoint(axis ? moving : fixed, axis ? fixed : moving);
        return `${j ? 'L' : 'M'}${x.toFixed(1)},${y.toFixed(1)}`;
      }).join(' ');
      lines.push(<path key={`${i}-${axis}`} d={points} stroke={`url(#${gradient})`} strokeWidth={axis ? 0.85 : 1.1} />);
    }
  }
  return (
    <svg className="signal-surface" viewBox="0 0 390 210" fill="none" aria-hidden="true">
      <defs>
        <linearGradient id={gradient} x1="35" y1="140" x2="360" y2="35" gradientUnits="userSpaceOnUse">
          <stop stopColor="#3c9e91" stopOpacity=".25" />
          <stop offset=".5" stopColor="#83efcf" stopOpacity=".95" />
          <stop offset="1" stopColor="#73cfb5" stopOpacity=".35" />
        </linearGradient>
      </defs>
      {lines}
    </svg>
  );
}

export function SectionHeading({ eyebrow, title, description, action }) {
  return (
    <div className="section-heading">
      <div>
        {eyebrow && <div className="eyebrow">{eyebrow}</div>}
        <h2>{title}</h2>
        {description && <p>{description}</p>}
      </div>
      {action}
    </div>
  );
}

export function TextAction({ children, onClick }) {
  return <button className="text-action" type="button" onClick={onClick}>{children} <ArrowRight size={16} /></button>;
}

export function MetricCard({ icon: Icon, label, value, unit, note, tone = 'teal' }) {
  return (
    <article className="metric-card">
      <div className="metric-top"><span>{label}</span><span className={`metric-icon ${tone}`}><Icon size={18} strokeWidth={1.8} /></span></div>
      <div className="metric-value">{value}{unit && <span className="metric-unit">{unit}</span>}</div>
      <div className="metric-note">{note}</div>
    </article>
  );
}

export function TradeoffChart({ rows }) {
  return (
    <div className="tradeoff-chart" role="img" aria-label="Validation precision and recall by maximum review capacity">
      <div className="chart-legend"><span><i className="legend-dot precision" /> Precision</span><span><i className="legend-dot recall" /> Recall</span></div>
      <div className="chart-rows">
        {rows.map((row) => (
          <div className={`chart-row ${row.capacity === 0.5 ? 'selected' : ''}`} key={row.capacity}>
            <div className="chart-label">{row.capacity.toFixed(1)}% {row.capacity === 0.5 && <span className="selected-dot" />}</div>
            <div className="chart-bars">
              <div className="bar-track"><div className="bar precision" style={{ width: `${row.precision}%` }} /><span>{row.precision.toFixed(1)}%</span></div>
              <div className="bar-track"><div className="bar recall" style={{ width: `${row.recall}%` }} /><span>{row.recall.toFixed(1)}%</span></div>
            </div>
          </div>
        ))}
      </div>
      <div className="chart-foot">Maximum review capacity · validation set</div>
    </div>
  );
}

export function FeatureGrid({ drifted = [] }) {
  const features = [...Array.from({ length: 28 }, (_, i) => `V${i + 1}`), 'Amount'];
  return <div className="feature-grid" aria-label={`${drifted.length} of 29 features drifted`}>
    {features.map((name) => <span key={name} title={name} className={drifted.includes(name) ? 'drifted' : ''} />)}
  </div>;
}

export function Panel({ children, className = '' }) {
  return <section className={`panel ${className}`}>{children}</section>;
}
