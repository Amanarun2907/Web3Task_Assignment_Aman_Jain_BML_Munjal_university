import React, { useEffect, useRef } from 'react';

interface Props {
  melMatrix: number[][]; // [time_steps, mel_bins]
  title?: string;
}

function colorMap(norm: number): [number, number, number] {
  const t = Math.max(0, Math.min(1, norm));
  if (t < 0.25) {
    const k = t / 0.25;
    return [11 + k * 14, 15 + k * 25, 25 + k * 85];
  }
  if (t < 0.55) {
    const k = (t - 0.25) / 0.3;
    return [25 - k * 19, 40 + k * 142, 110 + k * 102];
  }
  if (t < 0.82) {
    const k = (t - 0.55) / 0.27;
    return [6 + k * 34, 182 + k * 45, 212 - k * 32];
  }
  const k = (t - 0.82) / 0.18;
  return [40 + k * 213, 227 + k * 18, 180 - k * 105];
}

export const SpectrogramCanvas: React.FC<Props> = ({ melMatrix, title }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !melMatrix.length || !melMatrix[0]?.length) return;

    const timeSteps = melMatrix.length;
    const melBins = melMatrix[0].length;
    canvas.width = timeSteps;
    canvas.height = melBins;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let minVal = Infinity;
    let maxVal = -Infinity;
    for (let t = 0; t < timeSteps; t++) {
      for (let m = 0; m < melBins; m++) {
        const v = melMatrix[t][m];
        if (v < minVal) minVal = v;
        if (v > maxVal) maxVal = v;
      }
    }
    const span = Math.max(1e-5, maxVal - minVal);
    const imgData = ctx.createImageData(timeSteps, melBins);

    for (let t = 0; t < timeSteps; t++) {
      for (let m = 0; m < melBins; m++) {
        // Flip vertical axis so low frequencies sit at the bottom
        const y = melBins - 1 - m;
        const norm = (melMatrix[t][m] - minVal) / span;
        const [r, g, b] = colorMap(norm);
        const idx = (y * timeSteps + t) * 4;
        imgData.data[idx] = Math.round(r);
        imgData.data[idx + 1] = Math.round(g);
        imgData.data[idx + 2] = Math.round(b);
        imgData.data[idx + 3] = 255;
      }
    }
    ctx.putImageData(imgData, 0, 0);
  }, [melMatrix]);

  return (
    <div className="panel-card">
      <div className="panel-header">
        <span>{title || 'Log-Mel Spectrogram (80 bins, normalized)'}</span>
        <span className="mono-badge">16 kHz · 25ms win · 10ms hop</span>
      </div>
      <div className="spec-wrapper">
        <canvas ref={canvasRef} className="spec-canvas" />
        <div className="spec-axis-row">
          <span>t = 0s</span>
          <span>Time Frames →</span>
          <span>End</span>
        </div>
      </div>
    </div>
  );
};
