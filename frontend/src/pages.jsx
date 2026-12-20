import { useState } from 'react';
import {
  Activity, ArrowRight, BarChart3, Check, CheckCircle2, Clock3, Database, Gauge,
  GitBranch, Layers3, Play, RefreshCw, SlidersHorizontal, Target, TriangleAlert,
} from 'lucide-react';
import { drift, evaluation, examples, formatNumber, latency, percent, validation } from './data.js';
import { FeatureGrid, MetricCard, Panel, SectionHeading, SignalSurface, TextAction, TradeoffChart } from './components.jsx';

function StatusPill({ children, tone = 'teal' }) {
  return <span className={`status-pill ${tone}`}><i />{children}</span>;
}

function Metrics() {
  return (
    <div className="metrics-grid">
      <MetricCard icon={BarChart3} label="Average precision" value={evaluation.average_precision.toFixed(3)} note="Final holdout · ranking" />
      <MetricCard icon={Target} label="Fraud recall" value={percent(evaluation.recall)} note={`${evaluation.true_positives} of ${evaluation.fraud_cases} frauds caught`} tone="blue" />
      <MetricCard icon={Gauge} label="Review precision" value={percent(evaluation.precision)} note={`${evaluation.true_positives} of ${evaluation.review_count} reviews`} tone="amber" />
      <MetricCard icon={Clock3} label="API latency" value={latency.latency_ms.p95.toFixed(1)} unit="ms" note="P95 · local Docker benchmark" tone="violet" />
    </div>
  );
}

function DriftSnapshot({ navigate }) {
  return (
    <Panel className="drift-snapshot">
      <div className="panel-heading"><div><div className="eyebrow">MONITORING</div><h3>Drift snapshot</h3></div><span className="panel-icon"><Activity size={19} /></span></div>
      <p className="panel-description">Feature shifts across two demonstration batches.</p>
      {Object.entries(drift.batches).map(([name, batch]) => (
        <div className="drift-row" key={name}>
          <div className="drift-row-head"><strong>{name === 'normal' ? 'Normal batch' : 'Shifted batch'}</strong><StatusPill tone={batch.dataset_drift ? 'amber' : 'teal'}>{batch.dataset_drift ? 'Drift detected' : 'Stable'}</StatusPill></div>
          <FeatureGrid drifted={batch.drifted_features} />
          <div className="small-muted">{batch.drifted_count} of {batch.feature_count} features drifted</div>
        </div>
      ))}
      <TextAction onClick={() => navigate('drift')}>Explore drift monitoring</TextAction>
    </Panel>
  );
}

export function Overview({ navigate }) {
  return (
    <>
      <section className="hero">
        <div className="hero-copy">
          <div className="hero-eyebrow"><span className="hero-dot" /> MODEL WORKSPACE</div>
          <h1>Fraud detection overview</h1>
          <p>Explore model performance, review decisions and monitor feature drift in one workspace.</p>
          <div className="hero-actions">
            <button className="button button-mint" onClick={() => navigate('score')}>Test a transaction <ArrowRight size={17} /></button>
            <span className="hero-model"><span /> XGBoost · v{evaluation.model_version}</span>
          </div>
        </div>
        <div className="hero-art"><SignalSurface /><span>ILLUSTRATIVE SIGNAL SURFACE</span></div>
      </section>

      <section className="snapshot-section">
        <SectionHeading eyebrow="PERFORMANCE" title="Performance snapshot" description={`Chronological holdout · ${formatNumber(evaluation.test_rows)} transactions`} />
        <Metrics />
      </section>

      <div className="overview-panels">
        <Panel className="tradeoff-panel">
          <div className="panel-heading"><div><div className="eyebrow">DECISION POLICY</div><h3>Review capacity trade-off</h3></div><span className="panel-icon"><SlidersHorizontal size={19} /></span></div>
          <p className="panel-description">How review capacity changes precision and recall on validation data.</p>
          <TradeoffChart rows={validation} />
          <TextAction onClick={() => navigate('evaluation')}>View full evaluation</TextAction>
        </Panel>
        <DriftSnapshot navigate={navigate} />
      </div>
    </>
  );
}

export function Evaluation() {
  return (
    <>
      <PageIntro eyebrow="MODEL QUALITY" title="Model evaluation" description="Review the frozen candidate on the chronological holdout and the threshold choices made on validation data." />
      <Metrics />
      <div className="page-grid evaluation-grid">
        <Panel><div className="panel-heading"><div><div className="eyebrow">VALIDATION</div><h3>Review capacity trade-off</h3></div></div><TradeoffChart rows={validation} /></Panel>
        <Panel>
          <div className="eyebrow">HOLDOUT</div><h3>Decision outcomes</h3>
          <p className="panel-description">Results at the fixed validation threshold.</p>
          <div className="outcome-grid">
            <div><span>Fraud caught</span><strong className="text-teal">{evaluation.true_positives}</strong></div>
            <div><span>False alerts</span><strong className="text-amber">{evaluation.false_positives}</strong></div>
            <div><span>Fraud missed</span><strong className="text-amber">{evaluation.false_negatives}</strong></div>
            <div><span>Correct approvals</span><strong>{formatNumber(evaluation.true_negatives)}</strong></div>
          </div>
          <div className="detail-line"><span>Score threshold</span><strong className="mono">{evaluation.threshold.toFixed(5)}</strong></div>
          <div className="detail-line"><span>Review rate</span><strong>{percent(evaluation.review_rate)}</strong></div>
        </Panel>
      </div>
      <Panel className="table-panel">
        <div className="eyebrow">VALIDATION DETAIL</div><h3>Operating points</h3>
        <p className="panel-description">The 0.5% maximum review capacity was used to select the deployed threshold.</p>
        <div className="table-scroll"><table><thead><tr><th>Capacity</th><th>Reviews</th><th>Fraud caught</th><th>False alerts</th><th>Missed</th><th>Precision</th><th>Recall</th></tr></thead>
          <tbody>{validation.map((row) => <tr key={row.capacity} className={row.capacity === 0.5 ? 'active-table-row' : ''}>
            <td>{row.capacity.toFixed(1)}% {row.capacity === 0.5 && <span className="inline-tag">Selected</span>}</td><td>{row.reviews}</td><td>{row.caught}</td><td>{row.falseAlerts}</td><td>{row.missed}</td><td>{row.precision.toFixed(1)}%</td><td>{row.recall.toFixed(1)}%</td>
          </tr>)}</tbody></table></div>
      </Panel>
    </>
  );
}

function PageIntro({ eyebrow, title, description }) {
  return <div className="page-intro"><div className="eyebrow">{eyebrow}</div><h1>{title}</h1><p>{description}</p></div>;
}

export function LiveScoring() {
  const [transaction, setTransaction] = useState({ ...examples.routine });
  const [selected, setSelected] = useState('routine');
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);

  function choose(name) {
    setTransaction({ ...examples[name] });
    setSelected(name);
    setResult(null);
    setError('');
  }

  function update(name, value) {
    setTransaction((previous) => ({ ...previous, [name]: value === '' ? '' : Number(value) }));
    setSelected('custom');
    setResult(null);
    setError('');
  }

  async function submit(event) {
    event.preventDefault();
    setLoading(true);
    setError('');
    setResult(null);
    try {
      const response = await fetch('/api/predict', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(transaction), signal: AbortSignal.timeout(115_000),
      });
      const body = await response.json();
      if (!response.ok) throw new Error(typeof body.detail === 'string' ? body.detail : 'The API could not score this transaction. Check the inputs.');
      setResult(body);
    } catch (failure) {
      setError(failure.name === 'TimeoutError' ? 'The API is taking longer than expected. Please try again.' : failure.message || 'Unable to reach the scoring API.');
    } finally {
      setLoading(false);
    }
  }

  const input = (name) => <label className="field" key={name}><span>{name}</span><input type="number" step="any" min={['Time', 'Amount'].includes(name) ? 0 : undefined} required value={transaction[name]} onChange={(event) => update(name, event.target.value)} disabled={loading} /></label>;
  return (
    <>
      <PageIntro eyebrow="INTERACTIVE DEMO" title="Live transaction scoring" description="Send a synthetic transaction to the deployed model and inspect its review decision." />
      <div className="page-grid score-grid">
        <Panel>
          <div className="panel-heading"><div><div className="eyebrow">INPUT</div><h3>Transaction features</h3></div><span className="panel-icon"><SlidersHorizontal size={19} /></span></div>
          <p className="panel-description">Choose a synthetic example or edit its values before scoring.</p>
          <div className="preset-buttons">
            <button type="button" className={selected === 'routine' ? 'chosen' : ''} disabled={loading} onClick={() => choose('routine')}>Routine example</button>
            <button type="button" className={selected === 'review' ? 'chosen' : ''} disabled={loading} onClick={() => choose('review')}>Review example</button>
          </div>
          <form onSubmit={submit}>
            <div className="field-grid">{['Time', 'Amount'].map(input)}</div>
            <details className="feature-details"><summary>Advanced PCA features <span>28 values</span></summary>
              <div className="field-grid advanced-fields">{Array.from({ length: 28 }, (_, i) => input(`V${i + 1}`))}</div>
            </details>
            <button className="button button-dark" type="submit" disabled={loading}>{loading ? <RefreshCw className="spin" size={17} /> : <Play size={17} />}{loading ? 'Waiting for API…' : 'Score transaction'}</button>
          </form>
        </Panel>
        <Panel className="result-panel">
          <div className="eyebrow">MODEL RESPONSE</div><h3>Scoring result</h3>
          {result ? <>
            <div className={`result-action ${result.action}`}>
              {result.action === 'review' ? <TriangleAlert size={21} /> : <CheckCircle2 size={21} />}
              {result.action === 'review' ? 'Send to review' : 'Approve'}
            </div>
            <div className="score-value">{result.risk_score.toFixed(5)}</div><div className="small-muted">Model risk score</div>
            <div className="score-track"><span style={{ width: `${Math.min(100, result.risk_score * 100)}%` }} /></div>
            <div className="detail-line"><span>Decision threshold</span><strong className="mono">{result.threshold.toFixed(5)}</strong></div>
            <div className="detail-line"><span>Model version</span><strong>v{result.model_version}</strong></div>
          </> : <div className="empty-result"><span><Activity size={24} /></span><strong>{loading ? 'Waiting for the model' : 'Ready for a request'}</strong><p>{loading ? 'Free hosting can take a minute to wake up.' : 'Submit an example to see the actual model response.'}</p></div>}
          {error && <div className="error-message" role="alert">{error}</div>}
        </Panel>
      </div>
      <div className="info-note"><Database size={17} /><span>These are synthetic PCA features. The score is a model output, and the review action uses the fixed validation threshold.</span></div>
    </>
  );
}

export function DriftMonitor() {
  return (
    <>
      <PageIntro eyebrow="MODEL MONITORING" title="Drift monitor" description="Compare reference feature distributions with incoming batches using Evidently." />
      <div className="page-grid drift-grid">
        {Object.entries(drift.batches).map(([name, batch]) => <Panel key={name}>
          <div className="panel-heading"><div><div className="eyebrow">DEMONSTRATION BATCH</div><h3>{name === 'normal' ? 'Normal batch' : 'Shifted batch'}</h3></div><StatusPill tone={batch.dataset_drift ? 'amber' : 'teal'}>{batch.dataset_drift ? 'Drift detected' : 'Stable'}</StatusPill></div>
          <div className="drift-big">{batch.drifted_count}<span> / {batch.feature_count}</span></div><div className="small-muted">Features with detected drift</div>
          <FeatureGrid drifted={batch.drifted_features} />
          <div className="detail-line"><span>Batch size</span><strong>{formatNumber(batch.rows)}</strong></div>
          <div className="detail-line"><span>Drifted features</span><strong className="mono">{batch.drifted_features.join(', ') || 'None'}</strong></div>
        </Panel>)}
      </div>
      <Panel className="explain-panel"><div className="eyebrow">HOW TO READ THIS</div><h3>Distribution change monitoring</h3>
        <p>The demo compares two disjoint samples of {formatNumber(drift.reference_rows)} training transactions. The shifted batch deliberately changes Amount and four influential PCA features. The dataset alert threshold is {percent(drift.dataset_drift_share_threshold)} of monitored features.</p>
        <p>Drift is a signal to investigate. Confirm any effect on model quality with fresh labels. The project also supports local CSV batch comparisons.</p>
      </Panel>
    </>
  );
}

const steps = [
  { icon: Database, title: 'Data preparation', text: '284,807 transactions, chronological splits and training-only preprocessing.', tag: 'Pandas · scikit-learn' },
  { icon: BarChart3, title: 'Experiment tracking', text: '18 configurations compared with validation average precision and review trade-offs.', tag: 'XGBoost · SMOTE' },
  { icon: Layers3, title: 'Model registry', text: 'The selected candidate was registered in local MLflow as fraud-triage version 2.', tag: 'MLflow' },
  { icon: Play, title: 'Inference service', text: 'A standalone model bundle serves real-time scores through FastAPI and Docker.', tag: 'FastAPI · Docker' },
  { icon: Activity, title: 'Drift reporting', text: 'Evidently compares reference and incoming feature distributions in batches.', tag: 'Evidently' },
  { icon: GitBranch, title: 'Continuous integration', text: 'Data-free checks run linting, synthetic tests and a Docker image build.', tag: 'GitHub Actions' },
];

export function Pipeline() {
  return (
    <>
      <PageIntro eyebrow="MLOPS LIFECYCLE" title="Pipeline milestones" description="From raw transactions to a versioned scoring service and repeatable monitoring." />
      <div className="milestone-grid">{steps.map(({ icon: Icon, title, text, tag }, index) => <Panel className="milestone" key={title}>
        <div className="milestone-top"><span className="panel-icon"><Icon size={20} /></span><span className="step-number">0{index + 1}</span></div>
        <h3>{title}</h3><p>{text}</p><span className="inline-tag"><Check size={13} /> {tag}</span>
      </Panel>)}</div>
      <div className="info-note"><CheckCircle2 size={17} /><span>Training and benchmark results were produced locally. The hosted API serves the exported candidate.</span></div>
    </>
  );
}
