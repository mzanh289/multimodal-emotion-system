let mediaStream = null;
let detectionInterval = null;
let isProcessing = false;
const offscreenCanvas = document.createElement('canvas');

// Web Audio API WAV PCM Recorder Variables
let audioCtx = null;
let audioSource = null;
let audioProcessor = null;
let pcmSamples = [];

function startAudioRecording(stream) {
  try {
    audioCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 16000 });
    audioSource = audioCtx.createMediaStreamSource(stream);
    audioProcessor = audioCtx.createScriptProcessor(4096, 1, 1);
    pcmSamples = [];

    audioProcessor.onaudioprocess = (e) => {
      const channelData = e.inputBuffer.getChannelData(0);
      pcmSamples.push(new Float32Array(channelData));
    };

    audioSource.connect(audioProcessor);
    audioProcessor.connect(audioCtx.destination);
    console.log('[REALTIME AUDIO STAGE 1: CAPTURE] Web Audio API 16kHz PCM WAV recorder initialized successfully.');
  } catch (err) {
    console.warn('[REALTIME AUDIO STAGE 1: CAPTURE ERROR] Web Audio API init failed:', err);
  }
}

function stopAudioRecording() {
  if (audioProcessor) {
    try { audioProcessor.disconnect(); } catch (e) {}
    audioProcessor = null;
  }
  if (audioSource) {
    try { audioSource.disconnect(); } catch (e) {}
    audioSource = null;
  }
  if (audioCtx) {
    try { audioCtx.close(); } catch (e) {}
    audioCtx = null;
  }
  pcmSamples = [];
  console.log('[REALTIME AUDIO STAGE 1: CAPTURE] Web Audio API recorder stopped.');
}

function getAudioWavBlob() {
  if (pcmSamples.length === 0) return null;

  let totalLength = pcmSamples.reduce((acc, curr) => acc + curr.length, 0);
  if (totalLength === 0) return null;

  let mergedPCM = new Float32Array(totalLength);
  let offset = 0;
  for (let chunk of pcmSamples) {
    mergedPCM.set(chunk, offset);
    offset += chunk.length;
  }
  pcmSamples = []; // Reset sample buffer

  // Convert Float32 PCM to 16-bit PCM WAV
  const buffer = new ArrayBuffer(44 + mergedPCM.length * 2);
  const view = new DataView(buffer);

  function writeString(off, str) {
    for (let i = 0; i < str.length; i++) view.setUint8(off + i, str.charCodeAt(i));
  }

  writeString(0, 'RIFF');
  view.setUint32(4, 36 + mergedPCM.length * 2, true);
  writeString(8, 'WAVE');
  writeString(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, 16000, true);
  view.setUint32(28, 16000 * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeString(36, 'data');
  view.setUint32(40, mergedPCM.length * 2, true);

  let index = 44;
  for (let i = 0; i < mergedPCM.length; i++) {
    let s = Math.max(-1, Math.min(1, mergedPCM[i]));
    view.setInt16(index, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
    index += 2;
  }

  const wavBlob = new Blob([view], { type: 'audio/wav' });
  console.log('[REALTIME AUDIO STAGE 1: CAPTURE] Exported PCM WAV Blob:', wavBlob.size, 'bytes, duration:', (totalLength / 16000).toFixed(2), 's');
  return wavBlob;
}

async function startDetection() {
  clearError();
  try {
    // Reset backend frame buffer
    fetch('/api/reset_stream', { method: 'POST' }).catch(() => {});

    mediaStream = await navigator.mediaDevices.getUserMedia({ video: true, audio: true });
    const videoElem = document.getElementById('webcamVideo');
    videoElem.srcObject = mediaStream;

    document.getElementById('videoPlaceholder').classList.add('d-none');
    document.getElementById('liveBadge').classList.remove('d-none');
    document.getElementById('startBtn').disabled = true;
    document.getElementById('stopBtn').disabled = false;

    // Update microphone indicator
    const micIcon = document.getElementById('micIcon');
    micIcon.className = 'bi bi-mic-fill text-success fs-6';
    document.getElementById('micStatusText').textContent = 'Microphone Active';
    document.getElementById('ensembleStatusBadge').textContent = 'Live Streaming';
    document.getElementById('ensembleStatusBadge').className = 'badge text-bg-success small';

    // Initialize Web Audio API WAV Recorder
    startAudioRecording(mediaStream);

    const emptyRow = document.getElementById('emptyHistoryRow');
    if (emptyRow) emptyRow.remove();

    // Trigger continuous stream prediction at 10 FPS (every 100ms)
    detectionInterval = setInterval(captureAndPredict, 100);
  } catch (err) {
    showError('Could not access webcam/microphone: ' + err.message);
  }
}

function stopDetection() {
  if (detectionInterval) {
    clearInterval(detectionInterval);
    detectionInterval = null;
  }

  stopAudioRecording();

  if (mediaStream) {
    mediaStream.getTracks().forEach(track => track.stop());
    mediaStream = null;
  }

  const videoElem = document.getElementById('webcamVideo');
  videoElem.srcObject = null;
  isProcessing = false;

  document.getElementById('videoPlaceholder').classList.remove('d-none');
  document.getElementById('liveBadge').classList.add('d-none');
  document.getElementById('startBtn').disabled = false;
  document.getElementById('stopBtn').disabled = true;

  const micIcon = document.getElementById('micIcon');
  micIcon.className = 'bi bi-mic-mute-fill text-muted fs-6';
  document.getElementById('micStatusText').textContent = 'Microphone Disconnected';
  document.getElementById('ensembleStatusBadge').textContent = 'Standby';
  document.getElementById('ensembleStatusBadge').className = 'badge text-bg-light border text-secondary fw-normal small';
}

function captureAndPredict() {
  if (isProcessing) return;

  const videoElem = document.getElementById('webcamVideo');
  if (!videoElem || !videoElem.videoWidth || !videoElem.videoHeight) return;

  isProcessing = true;

  // Downscale frame to 320x240 for rapid transmission
  offscreenCanvas.width = 320;
  offscreenCanvas.height = 240;
  const ctx = offscreenCanvas.getContext('2d');
  ctx.drawImage(videoElem, 0, 0, offscreenCanvas.width, offscreenCanvas.height);

  offscreenCanvas.toBlob(async (imageBlob) => {
    if (!imageBlob) {
      isProcessing = false;
      return;
    }

    let audioBlob = getAudioWavBlob();

    const formData = new FormData();
    formData.append('frame', imageBlob, 'frame.jpg');
    if (audioBlob && audioBlob.size > 44) {
      console.log('[REALTIME AUDIO STAGE 2: TRANSMIT] Transmitting audio blob to backend:', audioBlob.size, 'bytes');
      formData.append('audio', audioBlob, 'audio.wav');
    } else {
      console.log('[REALTIME AUDIO STAGE 2: TRANSMIT] No audio chunk accumulated for this frame tick.');
    }

    try {
      const response = await fetch('/api/predict_realtime', {
        method: 'POST',
        body: formData
      });

      const data = await response.json();
      if (!response.ok || data.error) {
        showError(data.error || 'Server error during prediction execution.');
        isProcessing = false;
        return;
      }

      clearError();
      updateUI(data);
    } catch (err) {
      showError('Network error connecting to inference API: ' + err.message);
    } finally {
      isProcessing = false;
    }
  }, 'image/jpeg', 0.8);
}

function updateUI(data) {
  // Handle Buffering State
  if (data.status === 'buffering') {
    document.getElementById('rtVideoPred').textContent = data.video_prediction;
    document.getElementById('realtimeEnsemblePred').textContent = 'Buffering...';
    if (data.audio_prediction && data.audio_prediction !== 'buffering...') {
      document.getElementById('rtAudioPred').textContent = data.audio_prediction;
      renderProbabilityBars('rtAudioBars', data.audio_probabilities || {}, 'progress-bar-primary');
    }
    return;
  }

  // Active Inference State
  const audioPred = data.audio_prediction || '—';
  const videoPred = data.video_prediction || '—';
  const ensemblePred = data.ensemble_prediction || '—';

  document.getElementById('rtAudioPred').textContent = audioPred;
  document.getElementById('rtVideoPred').textContent = videoPred;
  document.getElementById('realtimeEnsemblePred').textContent = ensemblePred;

  // Confidence Bars
  renderProbabilityBars('rtAudioBars', data.audio_probabilities || {}, 'progress-bar-primary');
  renderProbabilityBars('rtVideoBars', data.video_probabilities || {}, 'progress-bar-navy');

  // History Table
  const tbody = document.getElementById('historyTableBody');
  const formattedTime = new Date(data.timestamp || Date.now()).toLocaleTimeString();
  const row = document.createElement('tr');
  row.innerHTML = `
    <td class="ps-3 font-monospace small text-muted">${formattedTime}</td>
    <td><span class="badge bg-light text-dark border text-capitalize fw-medium">${audioPred}</span></td>
    <td><span class="badge bg-light text-dark border text-capitalize fw-medium">${videoPred}</span></td>
    <td><span class="badge bg-primary text-capitalize fw-medium">${ensemblePred}</span></td>
  `;
  tbody.insertBefore(row, tbody.firstChild);

  // Keep maximum 15 rows
  while (tbody.children.length > 15) {
    tbody.removeChild(tbody.lastChild);
  }
}

function renderProbabilityBars(containerId, probMap, barClass) {
  const container = document.getElementById(containerId);
  const sortedEntries = Object.entries(probMap).sort((a, b) => b[1] - a[1]).slice(0, 3);

  if (sortedEntries.length === 0) return;

  let html = '';
  sortedEntries.forEach(([emotion, prob]) => {
    const pct = Math.round(prob * 100);
    html += `
      <div>
        <div class="d-flex justify-content-between align-items-center mb-1">
          <span class="small text-dark fw-medium text-capitalize">${emotion}</span>
          <span class="text-muted small font-monospace">${pct}%</span>
        </div>
        <div class="progress"><div class="progress-bar ${barClass}" style="width: ${pct}%"></div></div>
      </div>
    `;
  });
  container.innerHTML = html;
}

function showError(msg) {
  const container = document.getElementById('errorAlertContainer');
  container.innerHTML = `
    <div class="alert alert-danger alert-dismissible fade show border-danger-subtle rounded-3 p-3 mb-4" role="alert">
      <div class="d-flex align-items-center gap-2">
        <i class="bi bi-exclamation-octagon-fill text-danger fs-5"></i>
        <div><strong>Inference Error:</strong> ${msg}</div>
      </div>
      <button type="button" class="btn-close" data-bs-dismiss="alert" aria-label="Close"></button>
    </div>
  `;
}

function clearError() {
  const container = document.getElementById('errorAlertContainer');
  container.innerHTML = '';
}

function clearHistory() {
  const tbody = document.getElementById('historyTableBody');
  tbody.innerHTML = `
    <tr id="emptyHistoryRow">
      <td colspan="4" class="text-center py-4 text-muted small">
        No detection history available. Click "Start Detection" to stream predictions.
      </td>
    </tr>
  `;
}
