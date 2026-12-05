export interface TensorTrace {
  mel_input: number[];
  conv1_out: number[];
  conv2_out: number[];
  conv3_out: number[];
  rnn_out: number[];
  logits: number[];
  log_probs_ctc: number[];
}

export interface SampleResult {
  id: string;
  filename: string;
  audio_url?: string;
  speaker_id: string;
  chapter_id: string;
  duration_sec: number;
  ground_truth: string;
  prediction: string;
  exact_match: boolean;
  cer: number;
  wer: number;
  mel_frames: number;
  downsampled_frames: number;
  target_length: number;
  tensor_trace: TensorTrace;
  raw_ctc_tokens: string[];
  collapsed_ctc_tokens: string[];
  frame_confidences: number[];
  mel_preview: number[][];
}

export interface EpochRecord {
  epoch: number;
  ctc_loss: number;
  cer: number;
  wer: number;
  exact_matches: number;
  total_samples: number;
  lr: number;
}

export interface TrainingHistory {
  training_time_sec: number;
  epochs_completed: number;
  final_ctc_loss: number;
  final_cer: number;
  final_wer: number;
  exact_matches: number;
  total_samples: number;
  model_params: {
    conv_frontend: number;
    bi_gru_encoder: number;
    ctc_head: number;
    total: number;
  };
  history: EpochRecord[];
}

export interface LiveTranscriptionResponse {
  sample_id: string;
  prediction: string;
  ground_truth?: string;
  exact_match?: boolean;
  cer?: number;
  wer?: number;
  audio_url?: string;
  duration_sec: number;
  inference_ms: number;
  mel_frames: number;
  downsampled_frames: number;
  tensor_trace: TensorTrace;
  raw_ctc_tokens: string[];
  collapsed_ctc_tokens: string[];
  frame_confidences: number[];
  mel_preview: number[][];
  posterior_matrix: number[][];
  vocab: string[];
}

export interface ArchitectureLayer {
  stage: string;
  module: string;
  output_shape: string;
  stride: number;
  notes: string;
}

export interface ArchitectureSpec {
  model_name: string;
  zero_pretrained_weights: boolean;
  stack: string;
  downsample_factor: number;
  parameters: {
    conv_frontend: number;
    bi_gru_encoder: number;
    ctc_head: number;
    total: number;
  };
  approx_fp32_mb: number;
  feature_extraction: {
    sample_rate_hz: number;
    n_fft: number;
    hop_length: number;
    frame_step_ms: number;
    n_mels: number;
    normalization: string;
  };
  layers: ArchitectureLayer[];
}
