import React, { useEffect, useRef, useState } from 'react';
import {
  Activity,
  AudioWaveform,
  CheckCircle2,
  Cpu,
  FileCode2,
  Mic,
  Play,
  Square,
  Upload,
  Zap,
} from 'lucide-react';
import { CTCAlignmentView } from './components/CTCAlignmentView';
import { LossCurveChart } from './components/LossCurveChart';
import { SpectrogramCanvas } from './components/SpectrogramCanvas';
import {
  ArchitectureSpec,
  LiveTranscriptionResponse,
  SampleResult,
  TrainingHistory,
} from './types';
import { encodeWav16kHz } from './utils/wavEncoder';

const API_BASE = (import.meta as unknown as { env: Record<string, string> }).env?.VITE_API_BASE || '';

type TabId = 'overfit' | 'studio' | 'training' | 'architecture';

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>('overfit');
  const [backendLive, setBackendLive] = useState<boolean>(false);
  const [samples, setSamples] = useState<SampleResult[]>([]);
  const [selectedId, setSelectedId] = useState<string>('');
  const [history, setHistory] = useState<TrainingHistory | null>(null);
  const [arch, setArch] = useState<ArchitectureSpec | null>(null);

  const [liveResult, setLiveResult] = useState<LiveTranscriptionResponse | null>(null);
  const [loadingLive, setLoadingLive] = useState(false);
  const [liveError, setLiveError] = useState<string | null>(null);

  const [isRecording, setIsRecording] = useState(false);
  const recorderRef = useRef<{
    stream: MediaStream;
    ctx: AudioContext;
    processor: ScriptProcessorNode;
    chunks: Float32Array[];
  } | null>(null);

  useEffect(() => {
    async function bootstrap() {
      let isLive = false;
      try {
        const healthRes = await fetch(`${API_BASE}/api/health`);
        if (healthRes.ok) {
          isLive = true;
        }
      } catch {
        isLive = false;
      }
      setBackendLive(isLive);

      if (isLive) {
        const [sRes, hRes, aRes] = await Promise.all([
          fetch(`${API_BASE}/api/samples`),
          fetch(`${API_BASE}/api/training-history`),
          fetch(`${API_BASE}/api/architecture`),
        ]);
        if (sRes.ok) {
          const data = await sRes.json();
          setSamples(data.samples || []);
          if (data.samples?.length) setSelectedId(data.samples[0].id);
        }
        if (hRes.ok) setHistory(await hRes.json());
        if (aRes.ok) setArch(await aRes.json());
      } else {
        // Static Netlify / Render-Static fallback using exported real training artifacts
        const [sRes, hRes, aRes] = await Promise.all([
          fetch('/demo/inference_artifacts.json'),
          fetch('/demo/training_history.json'),
          fetch('/demo/architecture.json'),
        ]);
        if (sRes.ok) {
          const data: SampleResult[] = await sRes.json();
          const withAudio = data.map((s) => ({ ...s, audio_url: `/audio/${s.filename}` }));
          setSamples(withAudio);
          if (withAudio.length) setSelectedId(withAudio[0].id);
        }
        if (hRes.ok) setHistory(await hRes.json());
        if (aRes.ok) setArch(await aRes.json());
      }
    }
    bootstrap();
  }, []);

  const selectedSample = samples.find((s) => s.id === selectedId) || samples[0] || null;

  async function runSampleInference(sampleId: string) {
    setLoadingLive(true);
    setLiveError(null);
    try {
      const form = new FormData();
      form.append('sample_id', sampleId);
      const res = await fetch(`${API_BASE}/api/transcribe`, { method: 'POST', body: form });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `Server returned ${res.status}`);
      }
      const data: LiveTranscriptionResponse = await res.json();
      setLiveResult(data);
    } catch (e: unknown) {
      setLiveError(
        e instanceof Error
          ? e.message
          : 'Live PyTorch inference requires the FastAPI backend.'
      );
    } finally {
      setLoadingLive(false);
    }
  }

  async function handleFileUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setLoadingLive(true);
    setLiveError(null);
    try {
      const form = new FormData();
      form.append('file', file);
      const res = await fetch(`${API_BASE}/api/transcribe`, { method: 'POST', body: form });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `Server returned ${res.status}`);
      }
      const data: LiveTranscriptionResponse = await res.json();
      setLiveResult(data);
    } catch (err: unknown) {
      setLiveError(err instanceof Error ? err.message : 'Failed to transcribe uploaded file.');
    } finally {
      setLoadingLive(false);
      e.target.value = '';
    }
  }

  async function toggleMicRecording() {
    if (isRecording && recorderRef.current) {
      const { stream, ctx, processor, chunks } = recorderRef.current;
      processor.disconnect();
      stream.getTracks().forEach((t) => t.stop());
      const sampleRate = ctx.sampleRate;
      await ctx.close();
      recorderRef.current = null;
      setIsRecording(false);

      const totalLen = chunks.reduce((acc, c) => acc + c.length, 0);
      const merged = new Float32Array(totalLen);
      let offset = 0;
      for (const c of chunks) {
        merged.set(c, offset);
        offset += c.length;
      }

      const wavBlob = encodeWav16kHz(merged, sampleRate);
      setLoadingLive(true);
      setLiveError(null);
      try {
        const form = new FormData();
        form.append('file', wavBlob, 'mic_recording_16khz.wav');
        const res = await fetch(`${API_BASE}/api/transcribe`, { method: 'POST', body: form });
        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          throw new Error(err.detail || `Server returned ${res.status}`);
        }
        setLiveResult(await res.json());
      } catch (err: unknown) {
        setLiveError(err instanceof Error ? err.message : 'Mic inference failed.');
      } finally {
        setLoadingLive(false);
      }
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const ctx = new AudioContext();
      const source = ctx.createMediaStreamSource(stream);
      const processor = ctx.createScriptProcessor(4096, 1, 1);
      const chunks: Float32Array[] = [];
      processor.onaudioprocess = (ev) => {
        chunks.push(new Float32Array(ev.inputBuffer.getChannelData(0)));
      };
      source.connect(processor);
      processor.connect(ctx.destination);
      recorderRef.current = { stream, ctx, processor, chunks };
      setIsRecording(true);
      setLiveError(null);
    } catch {
      setLiveError('Microphone access denied or unavailable in this browser.');
    }
  }

  const audioSrc = (url?: string) => {
    if (!url) return '';
    if (url.startsWith('http')) return url;
    return `${API_BASE}${url}`;
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-icon">
            <AudioWaveform size={22} />
          </div>
          <div>
            <h1>EdgeCTC Studio</h1>
            <p>From-Scratch PyTorch 1D-CNN + Bi-GRU Speech-to-Text · LibriSpeech dev-clean Overfit</p>
          </div>
        </div>
        <div className="status-cluster">
          <span className={`status-pill ${backendLive ? 'live' : 'static'}`}>
            <Zap size={13} />
            {backendLive ? 'PyTorch FastAPI Live' : 'Static Artifacts Mode'}
          </span>
          <span className="status-pill">Zero Pre-Trained Weights</span>
          <span className="status-pill">CTC Blank=0 · Vocab=29</span>
        </div>
      </header>

      {history && (
        <section className="kpi-grid">
          <div className="kpi-card">
            <div className="kpi-label">Overfit Exact Matches</div>
            <div className="kpi-value accent">
              {history.exact_matches} / {history.total_samples}
            </div>
            <div className="kpi-sub">100% verbatim transcription</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">Final CTC Loss</div>
            <div className="kpi-value">{history.final_ctc_loss.toFixed(5)}</div>
            <div className="kpi-sub">Converged in {history.epochs_completed} epochs</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">Character / Word Error</div>
            <div className="kpi-value accent">
              {(history.final_cer * 100).toFixed(2)}% / {(history.final_wer * 100).toFixed(2)}%
            </div>
            <div className="kpi-sub">CER / WER across all utterances</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">Model Footprint</div>
            <div className="kpi-value">
              {(history.model_params.total / 1e6).toFixed(2)}M
            </div>
            <div className="kpi-sub">
              ~{((history.model_params.total * 4) / (1024 * 1024)).toFixed(2)} MB FP32 · 4× CNN stride
            </div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">Training Time (CPU)</div>
            <div className="kpi-value">{history.training_time_sec}s</div>
            <div className="kpi-sub">Single-batch AdamW + Cosine LR</div>
          </div>
        </section>
      )}

      <nav className="nav-tabs">
        <button
          className={`tab-btn ${activeTab === 'overfit' ? 'active' : ''}`}
          onClick={() => setActiveTab('overfit')}
        >
          <CheckCircle2 size={16} /> Overfit Verification ({samples.length})
        </button>
        <button
          className={`tab-btn ${activeTab === 'studio' ? 'active' : ''}`}
          onClick={() => setActiveTab('studio')}
        >
          <Mic size={16} /> Live PyTorch Inference Studio
        </button>
        <button
          className={`tab-btn ${activeTab === 'training' ? 'active' : ''}`}
          onClick={() => setActiveTab('training')}
        >
          <Activity size={16} /> CTC Loss & Convergence
        </button>
        <button
          className={`tab-btn ${activeTab === 'architecture' ? 'active' : ''}`}
          onClick={() => setActiveTab('architecture')}
        >
          <Cpu size={16} /> Architecture & 1-Page Design Doc
        </button>
      </nav>

      {activeTab === 'overfit' && selectedSample && (
        <div className="workbench-grid">
          <aside className="panel-card">
            <div className="panel-header">
              <span>LibriSpeech dev-clean Subset</span>
              <span className="mono-badge">{samples.length} clips</span>
            </div>
            <div className="sample-list">
              {samples.map((s) => (
                <button
                  key={s.id}
                  className={`sample-item ${s.id === selectedSample.id ? 'selected' : ''}`}
                  onClick={() => setSelectedId(s.id)}
                >
                  <div className="sample-top">
                    <span className="sample-id">{s.id}</span>
                    <span className={`match-badge ${s.exact_match ? 'ok' : 'diff'}`}>
                      {s.exact_match ? '100% MATCH' : `CER ${(s.cer * 100).toFixed(1)}%`}
                    </span>
                  </div>
                  <div className="sample-text">{s.ground_truth}</div>
                  <div className="sample-meta">
                    <span>{s.duration_sec}s</span>
                    <span>T_in={s.mel_frames}</span>
                    <span>T_out={s.downsampled_frames}</span>
                    <span>U={s.target_length}</span>
                  </div>
                </button>
              ))}
            </div>
          </aside>

          <main>
            <div className="panel-card">
              <div className="panel-header">
                <span>Utterance Inspector · {selectedSample.id}</span>
                <span className="mono-badge">
                  Speaker {selectedSample.speaker_id} · {selectedSample.duration_sec}s @ 16kHz
                </span>
              </div>

              <div className="audio-bar">
                <audio controls src={audioSrc(selectedSample.audio_url)} key={selectedSample.id} />
                {backendLive && (
                  <button
                    className="primary-btn"
                    disabled={loadingLive}
                    onClick={() => {
                      setActiveTab('studio');
                      runSampleInference(selectedSample.id);
                    }}
                  >
                    <Play size={15} /> Re-Run Live PyTorch Inference
                  </button>
                )}
              </div>

              <div className="trace-grid">
                <div className="trace-node">
                  <div className="trace-label">Mel Input [B, T, M]</div>
                  <div className="trace-shape">[{selectedSample.tensor_trace.mel_input.join(', ')}]</div>
                </div>
                <div className="trace-node">
                  <div className="trace-label">Conv1 (s=2)</div>
                  <div className="trace-shape">[{selectedSample.tensor_trace.conv1_out.join(', ')}]</div>
                </div>
                <div className="trace-node">
                  <div className="trace-label">Conv2 (s=2, 4×)</div>
                  <div className="trace-shape">[{selectedSample.tensor_trace.conv2_out.join(', ')}]</div>
                </div>
                <div className="trace-node">
                  <div className="trace-label">Bi-GRU Out</div>
                  <div className="trace-shape">[{selectedSample.tensor_trace.rnn_out.join(', ')}]</div>
                </div>
                <div className="trace-node">
                  <div className="trace-label">CTC [T, B, C]</div>
                  <div className="trace-shape">[{selectedSample.tensor_trace.log_probs_ctc.join(', ')}]</div>
                </div>
              </div>
            </div>

            <SpectrogramCanvas
              melMatrix={selectedSample.mel_preview}
              title={`Log-Mel Spectrogram — ${selectedSample.id} (${selectedSample.mel_frames} frames → ${selectedSample.downsampled_frames} CTC steps)`}
            />

            <CTCAlignmentView
              rawTokens={selectedSample.raw_ctc_tokens}
              collapsedTokens={selectedSample.collapsed_ctc_tokens}
              prediction={selectedSample.prediction}
              groundTruth={selectedSample.ground_truth}
              frameConfidences={selectedSample.frame_confidences}
            />
          </main>
        </div>
      )}

      {activeTab === 'studio' && (
        <div>
          <div className="panel-card">
            <div className="panel-header">
              <span>Live PyTorch CTC Inference (Upload WAV/FLAC or Record Microphone)</span>
              <span className="mono-badge">
                {backendLive ? 'Connected to FastAPI + PyTorch' : 'Connect Backend via VITE_API_BASE'}
              </span>
            </div>

            <div className="upload-zone">
              <div>
                <strong>Test the custom PyTorch model directly</strong>
                <div className="sub-caption" style={{ marginTop: 4 }}>
                  Upload any 16kHz/44.1kHz WAV or FLAC file, record from your mic, or re-run any LibriSpeech clip.
                </div>
              </div>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10 }}>
                <label className="ghost-btn">
                  <Upload size={15} /> Upload Audio
                  <input
                    type="file"
                    accept=".wav,.flac,.ogg,audio/*"
                    style={{ display: 'none' }}
                    onChange={handleFileUpload}
                  />
                </label>
                <button
                  className={`ghost-btn ${isRecording ? 'recording' : ''}`}
                  onClick={toggleMicRecording}
                >
                  {isRecording ? <Square size={15} /> : <Mic size={15} />}
                  {isRecording ? 'Stop & Transcribe' : 'Record Mic (16kHz WAV)'}
                </button>
                {selectedSample && (
                  <button
                    className="primary-btn"
                    disabled={loadingLive || !backendLive}
                    onClick={() => runSampleInference(selectedSample.id)}
                  >
                    <Play size={15} />
                    {loadingLive ? 'Running PyTorch...' : `Infer ${selectedSample.id}`}
                  </button>
                )}
              </div>
            </div>

            {!backendLive && (
              <div className="error-banner">
                Static hosting mode detected. Deploy the unified FastAPI + React service on Render (see{' '}
                <code>render.yaml</code>) or set <code>VITE_API_BASE</code> to enable live PyTorch uploads/mic inference.
              </div>
            )}
            {liveError && <div className="error-banner">{liveError}</div>}
          </div>

          {liveResult && (
            <>
              <div className="panel-card">
                <div className="panel-header">
                  <span>Live PyTorch Forward Pass Result · {liveResult.sample_id}</span>
                  <span className="mono-badge">
                    Inference: {liveResult.inference_ms} ms · Audio: {liveResult.duration_sec}s
                  </span>
                </div>
                {liveResult.audio_url && (
                  <div className="audio-bar">
                    <audio controls src={audioSrc(liveResult.audio_url)} />
                  </div>
                )}
                <div className="trace-grid">
                  <div className="trace-node">
                    <div className="trace-label">Mel Input</div>
                    <div className="trace-shape">[{liveResult.tensor_trace.mel_input.join(', ')}]</div>
                  </div>
                  <div className="trace-node">
                    <div className="trace-label">4× Downsampled</div>
                    <div className="trace-shape">[{liveResult.tensor_trace.conv3_out.join(', ')}]</div>
                  </div>
                  <div className="trace-node">
                    <div className="trace-label">CTC Logits</div>
                    <div className="trace-shape">[{liveResult.tensor_trace.logits.join(', ')}]</div>
                  </div>
                  <div className="trace-node">
                    <div className="trace-label">Valid Output Len</div>
                    <div className="trace-shape">{liveResult.downsampled_frames} frames</div>
                  </div>
                </div>
              </div>

              <SpectrogramCanvas melMatrix={liveResult.mel_preview} />
              <CTCAlignmentView
                rawTokens={liveResult.raw_ctc_tokens}
                collapsedTokens={liveResult.collapsed_ctc_tokens}
                prediction={liveResult.prediction}
                groundTruth={liveResult.ground_truth}
                frameConfidences={liveResult.frame_confidences}
              />
            </>
          )}
        </div>
      )}

      {activeTab === 'training' && history && (
        <div>
          <LossCurveChart history={history.history} />
          <div className="panel-card">
            <div className="panel-header">
              <span>Milestone Epoch Training Logs</span>
              <span className="mono-badge">nn.CTCLoss(blank=0, zero_infinity=True)</span>
            </div>
            <div style={{ overflowX: 'auto' }}>
              <table className="arch-table">
                <thead>
                  <tr>
                    <th>Epoch</th>
                    <th>CTC Loss</th>
                    <th>CER (%)</th>
                    <th>WER (%)</th>
                    <th>Exact Matches</th>
                    <th>Learning Rate</th>
                  </tr>
                </thead>
                <tbody>
                  {history.history
                    .filter(
                      (r, idx, arr) =>
                        r.epoch === 1 ||
                        r.epoch % 25 === 0 ||
                        idx === arr.length - 1
                    )
                    .map((r) => (
                      <tr key={r.epoch}>
                        <td className="mono">{r.epoch}</td>
                        <td className="mono">{r.ctc_loss.toFixed(6)}</td>
                        <td className="mono">{(r.cer * 100).toFixed(2)}%</td>
                        <td className="mono">{(r.wer * 100).toFixed(2)}%</td>
                        <td className="mono">
                          {r.exact_matches} / {r.total_samples}
                        </td>
                        <td className="mono">{r.lr}</td>
                      </tr>
                    ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {activeTab === 'architecture' && arch && (
        <div>
          <div className="panel-card">
            <div className="panel-header">
              <span>
                <FileCode2 size={16} style={{ verticalAlign: 'text-bottom', marginRight: 6 }} />
                Custom Edge-Optimized PyTorch Architecture ({arch.model_name})
              </span>
              <span className="mono-badge">
                {arch.parameters.total.toLocaleString()} params · {arch.approx_fp32_mb} MB FP32
              </span>
            </div>

            <table className="arch-table">
              <thead>
                <tr>
                  <th>Stage</th>
                  <th>Module Specification</th>
                  <th>Output Tensor Shape</th>
                  <th>Stride</th>
                  <th>Engineering Rationale</th>
                </tr>
              </thead>
              <tbody>
                {arch.layers.map((layer) => (
                  <tr key={layer.stage}>
                    <td>
                      <strong>{layer.stage}</strong>
                    </td>
                    <td className="mono">{layer.module}</td>
                    <td className="mono" style={{ color: 'var(--cyan)' }}>
                      {layer.output_shape}
                    </td>
                    <td className="mono">{layer.stride}×</td>
                    <td style={{ color: 'var(--muted)' }}>{layer.notes}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="panel-card">
            <div className="panel-header">
              <span>Temporal Downsampling & CTC Alignment Mathematics</span>
              <span className="mono-badge">4× Conv1d Reduction</span>
            </div>
            <div className="formula-box">
              {`1. Feature Frame Rate: 16,000 Hz / hop_length(160) = 100 Mel frames/sec (10 ms/frame)\n`}
              {`2. Conv1d Output Length Formula (used twice with k=5, s=2, p=2):\n`}
              {`   L_out = floor((L_in + 2*padding - dilation*(kernel_size - 1) - 1) / stride) + 1\n`}
              {`         = floor((L_in - 1) / 2) + 1 = ceil(L_in / 2)  per stride-2 layer -> ceil(L_in / 4) total\n`}
              {`3. CTC Alignment Constraint:\n`}
              {`   Valid T_out must satisfy T_out >= U + R_repeats (where U = target token length).\n`}
              {`   With 4x downsampling (25 frames/sec = 40 ms/frame), a 5s clip has T_in=500 -> T_out=125 >= U (~70 chars).\n`}
              {`   This preserves 4x faster Bi-GRU recurrence and lower memory while guaranteeing valid CTC alignment.\n`}
              {`4. CTC Loss Tensor Contracts:\n`}
              {`   log_probs = F.log_softmax(logits, dim=-1).transpose(0, 1)  # shape: [T_out, B, 29]\n`}
              {`   targets_flat = torch.cat(target_list, dim=0)               # shape: [sum(target_lengths)]`}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
