import React, { useMemo, useState } from 'react';
import { EpochRecord } from '../types';

interface Props {
  history: EpochRecord[];
}

export const LossCurveChart: React.FC<Props> = ({ history }) => {
  const [logScale, setLogScale] = useState(true);
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const width = 760;
  const height = 280;
  const pad = { top: 20, right: 56, bottom: 38, left: 58 };
  const innerW = width - pad.left - pad.right;
  const innerH = height - pad.top - pad.bottom;

  const { lossPath, cerPath, werPath, yTicks, points } = useMemo(() => {
    if (!history.length) {
      return { lossPath: '', cerPath: '', werPath: '', yTicks: [], points: [] };
    }
    const maxEpoch = history[history.length - 1].epoch;
    const minEpoch = history[0].epoch;
    const epochSpan = Math.max(1, maxEpoch - minEpoch);

    const losses = history.map((h) => Math.max(1e-4, h.ctc_loss));
    const maxLoss = Math.max(...losses);
    const minLoss = Math.min(...losses);

    const yLoss = (val: number) => {
      const clamped = Math.max(1e-4, val);
      if (logScale) {
        const lMax = Math.log10(Math.max(maxLoss, 1e-3));
        const lMin = Math.log10(Math.max(minLoss, 1e-4));
        const norm = (Math.log10(clamped) - lMin) / Math.max(1e-5, lMax - lMin);
        return pad.top + innerH * (1 - norm);
      }
      const norm = (clamped - minLoss) / Math.max(1e-5, maxLoss - minLoss);
      return pad.top + innerH * (1 - norm);
    };

    const yRate = (rate: number) => pad.top + innerH * (1 - Math.min(1, Math.max(0, rate)));
    const xPos = (ep: number) => pad.left + ((ep - minEpoch) / epochSpan) * innerW;

    const pts = history.map((h) => ({
      x: xPos(h.epoch),
      yLoss: yLoss(h.ctc_loss),
      yCer: yRate(h.cer),
      yWer: yRate(h.wer),
      record: h,
    }));

    const buildPath = (coords: { x: number; y: number }[]) =>
      coords.map((c, idx) => `${idx === 0 ? 'M' : 'L'} ${c.x.toFixed(1)} ${c.y.toFixed(1)}`).join(' ');

    const ticks = logScale
      ? [maxLoss, Math.sqrt(maxLoss * minLoss), minLoss]
      : [maxLoss, maxLoss * 0.5, minLoss];

    return {
      lossPath: buildPath(pts.map((p) => ({ x: p.x, y: p.yLoss }))),
      cerPath: buildPath(pts.map((p) => ({ x: p.x, y: p.yCer }))),
      werPath: buildPath(pts.map((p) => ({ x: p.x, y: p.yWer }))),
      yTicks: ticks.map((v) => ({ val: v, y: yLoss(v) })),
      points: pts,
    };
  }, [history, logScale, innerW, innerH]);

  const activePoint = hoverIdx !== null ? points[hoverIdx] : points[points.length - 1];

  return (
    <div className="panel-card">
      <div className="panel-header">
        <div>
          <span>CTC Overfit Convergence Curve</span>
          <span className="sub-caption"> · Loss, CER & WER across epochs</span>
        </div>
        <button className="ghost-btn" onClick={() => setLogScale((v) => !v)}>
          Y-Axis: {logScale ? 'Log₁₀ Scale' : 'Linear Scale'}
        </button>
      </div>

      <div className="chart-legend">
        <span className="legend-item">
          <i style={{ background: '#22d3ee' }} /> CTC Loss
        </span>
        <span className="legend-item">
          <i style={{ background: '#10b981' }} /> CER (%)
        </span>
        <span className="legend-item">
          <i style={{ background: '#f59e0b' }} /> WER (%)
        </span>
        {activePoint && (
          <span className="mono-badge" style={{ marginLeft: 'auto' }}>
            Epoch {activePoint.record.epoch} · Loss {activePoint.record.ctc_loss.toFixed(5)} · CER{' '}
            {(activePoint.record.cer * 100).toFixed(1)}% · Exact {activePoint.record.exact_matches}/
            {activePoint.record.total_samples}
          </span>
        )}
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="loss-svg"
        onMouseLeave={() => setHoverIdx(null)}
        onMouseMove={(e) => {
          if (!points.length) return;
          const rect = e.currentTarget.getBoundingClientRect();
          const relX = ((e.clientX - rect.left) / rect.width) * width;
          let best = 0;
          let bestDist = Infinity;
          points.forEach((p, idx) => {
            const d = Math.abs(p.x - relX);
            if (d < bestDist) {
              bestDist = d;
              best = idx;
            }
          });
          setHoverIdx(best);
        }}
      >
        {yTicks.map((t, i) => (
          <g key={i}>
            <line
              x1={pad.left}
              x2={width - pad.right}
              y1={t.y}
              y2={t.y}
              stroke="#1e293b"
              strokeDasharray="4 4"
            />
            <text x={pad.left - 8} y={t.y + 4} textAnchor="end" className="svg-label">
              {t.val < 0.01 ? t.val.toExponential(1) : t.val.toFixed(2)}
            </text>
          </g>
        ))}

        {/* Right axis 0% / 50% / 100% */}
        {[0, 0.5, 1].map((r) => {
          const y = pad.top + innerH * (1 - r);
          return (
            <text key={r} x={width - pad.right + 8} y={y + 4} textAnchor="start" className="svg-label">
              {Math.round(r * 100)}%
            </text>
          );
        })}

        <path d={werPath} fill="none" stroke="#f59e0b" strokeWidth="1.6" strokeOpacity="0.7" />
        <path d={cerPath} fill="none" stroke="#10b981" strokeWidth="2" />
        <path d={lossPath} fill="none" stroke="#22d3ee" strokeWidth="2.5" />

        {activePoint && (
          <g>
            <line
              x1={activePoint.x}
              x2={activePoint.x}
              y1={pad.top}
              y2={height - pad.bottom}
              stroke="#475569"
              strokeDasharray="3 3"
            />
            <circle cx={activePoint.x} cy={activePoint.yLoss} r="4.5" fill="#22d3ee" />
            <circle cx={activePoint.x} cy={activePoint.yCer} r="4" fill="#10b981" />
          </g>
        )}

        <text x={width / 2} y={height - 8} textAnchor="middle" className="svg-label">
          Training Epochs
        </text>
      </svg>
    </div>
  );
};
