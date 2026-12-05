import React from 'react';

interface Props {
  rawTokens: string[];
  collapsedTokens: string[];
  prediction: string;
  groundTruth?: string;
  frameConfidences?: number[];
}

export const CTCAlignmentView: React.FC<Props> = ({
  rawTokens,
  collapsedTokens,
  prediction,
  groundTruth,
  frameConfidences,
}) => {
  return (
    <div className="panel-card">
      <div className="panel-header">
        <span>Greedy CTC Decoding Pipeline (Argmax → Collapse → Strip [BLANK])</span>
        <span className="mono-badge">{rawTokens.length} downsampled frames (40ms/frame)</span>
      </div>

      <div className="ctc-stage">
        <div className="ctc-stage-label">
          1. Frame-level Argmax ({rawTokens.length} frames — <code>_</code> = [BLANK], <code>␣</code> = space)
        </div>
        <div className="token-ribbon">
          {rawTokens.map((tok, idx) => {
            const isBlank = tok === '_';
            const isSpace = tok === ' ';
            const conf = frameConfidences?.[idx];
            return (
              <span
                key={idx}
                className={`ctc-pill ${isBlank ? 'blank' : isSpace ? 'space' : 'char'}`}
                title={`Frame ${idx} (t=${(idx * 0.04).toFixed(2)}s)${conf !== undefined ? ` · p=${(conf * 100).toFixed(1)}%` : ''}`}
              >
                {isSpace ? '␣' : tok}
              </span>
            );
          })}
        </div>
      </div>

      <div className="ctc-stage">
        <div className="ctc-stage-label">
          2. Collapse Consecutive Repeats ({collapsedTokens.length} tokens)
        </div>
        <div className="token-ribbon">
          {collapsedTokens.map((tok, idx) => {
            const isBlank = tok === '_';
            const isSpace = tok === ' ';
            return (
              <span
                key={idx}
                className={`ctc-pill ${isBlank ? 'blank' : isSpace ? 'space' : 'char'}`}
              >
                {isSpace ? '␣' : tok}
              </span>
            );
          })}
        </div>
      </div>

      <div className="ctc-stage">
        <div className="ctc-stage-label">3. Remove [BLANK] Tokens → Final Decoded Transcript</div>
        <div className="transcript-compare">
          <div className="transcript-box pred">
            <span className="box-tag">PREDICTION</span>
            <p>{prediction || '(empty)'}</p>
          </div>
          {groundTruth !== undefined && (
            <div className="transcript-box gt">
              <span className="box-tag">GROUND TRUTH</span>
              <p>{groundTruth}</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
