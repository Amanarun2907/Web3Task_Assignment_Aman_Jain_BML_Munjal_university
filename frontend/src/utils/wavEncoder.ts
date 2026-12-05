/**
 * Downsample mono Float32 PCM samples to 16kHz and encode as standard RIFF WAV (PCM_16).
 */
export function encodeWav16kHz(samples: Float32Array, inputSampleRate: number): Blob {
  const targetRate = 16000;
  let pcm: Float32Array;

  if (inputSampleRate === targetRate) {
    pcm = samples;
  } else {
    const ratio = inputSampleRate / targetRate;
    const newLength = Math.max(1, Math.round(samples.length / ratio));
    pcm = new Float32Array(newLength);
    for (let i = 0; i < newLength; i++) {
      const srcIdx = i * ratio;
      const idx0 = Math.floor(srcIdx);
      const idx1 = Math.min(samples.length - 1, idx0 + 1);
      const frac = srcIdx - idx0;
      pcm[i] = samples[idx0] * (1 - frac) + samples[idx1] * frac;
    }
  }

  const buffer = new ArrayBuffer(44 + pcm.length * 2);
  const view = new DataView(buffer);

  const writeStr = (offset: number, str: string) => {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + pcm.length * 2, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true); // PCM chunk size
  view.setUint16(20, 1, true); // PCM format
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, targetRate, true);
  view.setUint32(28, targetRate * 2, true); // byte rate
  view.setUint16(32, 2, true); // block align
  view.setUint16(34, 16, true); // bits per sample
  writeStr(36, 'data');
  view.setUint32(40, pcm.length * 2, true);

  let offset = 44;
  for (let i = 0; i < pcm.length; i++) {
    const clamped = Math.max(-1, Math.min(1, pcm[i]));
    view.setInt16(offset, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true);
    offset += 2;
  }

  return new Blob([buffer], { type: 'audio/wav' });
}
