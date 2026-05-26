/* ─────────────────────────────────────────────
   EMOTIONLENS — REAL-TIME FRONTEND APPLICATION
   ───────────────────────────────────────────── */

// ─────────────────────────────────────────────
// STATE CONFIGURATION
// ─────────────────────────────────────────────
let stream = null;
let analysisTimer = null;
let sessionTimerInterval = null;
let isRunning = false;
let isInitializing = false;

// Session Metrics & Logs
let totalFrames = 0;
let latencyHistory = [];
let peakEmotion = { emotion: '—', score: 0 };
let sessionStartTime = null;
let historyLog = [];

// Emotion Colors (for drawing and styling)
const EMOTION_COLORS = {
    happy:    '#eab308', // Warm Gold/Yellow
    sad:      '#3b82f6', // Deep Soft Blue
    angry:    '#ef4444', // Electric Crimson
    surprise: '#0d9488', // Vivid Teal
    fear:     '#f97316', // Energetic Orange
    disgust:  '#a855f7', // Mystic Purple
    neutral:  '#64748b', // Sleek Slate Gray
};

// DOM Elements
const webcam = document.getElementById('webcam-stream');
const overlayCanvas = document.getElementById('overlay-canvas');
const selectCamera = document.getElementById('select-camera');
const btnStart = document.getElementById('btn-start');
const btnStop = document.getElementById('btn-stop');
const btnExport = document.getElementById('btn-export');
const btnClear = document.getElementById('btn-clear');
const sliderInterval = document.getElementById('slider-interval');
const valInterval = document.getElementById('val-interval');

const statusPulse = document.getElementById('status-pulse');
const statusLabel = document.getElementById('status-label');
const cameraFpsBadge = document.getElementById('camera-fps-badge');
const dominantBadge = document.getElementById('dominant-emotion-badge');

// Overlays
const standbyOverlay = document.getElementById('standby-overlay');
const loadingOverlay = document.getElementById('loading-overlay');
const loadingText = document.getElementById('loading-text');

// KPI metrics elements
const metricTimer = document.getElementById('metric-timer');
const metricFrames = document.getElementById('metric-frames');
const metricLatency = document.getElementById('metric-latency');
const metricPeak = document.getElementById('metric-peak');

// History log elements
const historyRows = document.getElementById('history-rows');
const noHistoryPlaceholder = document.getElementById('no-history-placeholder');
const chartBarsContainer = document.getElementById('chart-bars-container');

// ─────────────────────────────────────────────
// INITIALIZATION
// ─────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
    // 1. Enumerate available video inputs
    enumerateCameras();
    
    // 2. Set event listeners
    btnStart.addEventListener('click', startAnalysisSession);
    btnStop.addEventListener('click', stopAnalysisSession);
    btnExport.addEventListener('click', exportSessionData);
    btnClear.addEventListener('click', clearSessionData);
    
    selectCamera.addEventListener('change', () => {
        if (isRunning) {
            // Restart stream with new camera device ID
            stopWebcam();
            startWebcam().then(() => {
                drawStandbyOverlay(false);
            });
        }
    });
    
    sliderInterval.addEventListener('input', (e) => {
        const ms = e.target.value;
        valInterval.textContent = `${ms} ms`;
        
        // If running, dynamically adjust timer speed
        if (isRunning) {
            clearInterval(analysisTimer);
            analysisTimer = setInterval(captureAndAnalyzeFrame, ms);
        }
    });
});

// ─────────────────────────────────────────────
// CAMERA ENUMERATION & HANDLING
// ─────────────────────────────────────────────
async function enumerateCameras() {
    try {
        // Request access first so browser returns actual labels, not empty strings
        const tempStream = await navigator.mediaDevices.getUserMedia({ video: true });
        tempStream.getTracks().forEach(track => track.stop()); // release immediately
        
        const devices = await navigator.mediaDevices.enumerateDevices();
        const videoDevices = devices.filter(device => device.kind === 'videoinput');
        
        selectCamera.innerHTML = '';
        if (videoDevices.length === 0) {
            selectCamera.innerHTML = '<option value="">No cameras detected</option>';
            return;
        }
        
        videoDevices.forEach((device, index) => {
            const option = document.createElement('option');
            option.value = device.deviceId;
            option.textContent = device.label || `Camera ${index + 1}`;
            selectCamera.appendChild(option);
        });
    } catch (err) {
        console.error('Error enumerating cameras:', err);
        selectCamera.innerHTML = '<option value="">Permission denied / Camera blocked</option>';
    }
}

async function startWebcam() {
    const deviceId = selectCamera.value;
    const constraints = {
        video: deviceId ? { deviceId: { exact: deviceId } } : true,
        audio: false
    };
    
    try {
        stream = await navigator.mediaDevices.getUserMedia(constraints);
        webcam.srcObject = stream;
        
        // Wait for metadata to resolve to set canvas resolution
        await new Promise((resolve) => {
            webcam.onloadedmetadata = () => {
                adjustCanvasSize();
                resolve();
            };
        });
        
        return true;
    } catch (err) {
        console.error('Error starting camera stream:', err);
        alert('Could not access camera. Please verify permissions.');
        throw err;
    }
}

function stopWebcam() {
    if (stream) {
        stream.getTracks().forEach(track => track.stop());
        stream = null;
        webcam.srcObject = null;
    }
}

function adjustCanvasSize() {
    overlayCanvas.width = webcam.videoWidth;
    overlayCanvas.height = webcam.videoHeight;
}

// ─────────────────────────────────────────────
// FLOW CONTROLS
// ─────────────────────────────────────────────
async function startAnalysisSession() {
    isInitializing = true;
    btnStart.disabled = true;
    selectCamera.disabled = true;
    
    showOverlay(loadingOverlay, true, "Warming up backend & loading models...");
    
    try {
        // Start streaming video
        await startWebcam();
        
        // Quick health ping to backend
        const response = await fetch('/health');
        if (!response.ok) throw new Error("Backend offline");
        
        // We are initialized and streaming, clear overlay
        showOverlay(loadingOverlay, false);
        showOverlay(standbyOverlay, false);
        
        // Start timers
        isRunning = true;
        isInitializing = false;
        
        btnStop.disabled = false;
        btnExport.disabled = false;
        btnClear.disabled = false;
        
        statusPulse.className = 'pulse-dot live';
        statusLabel.textContent = 'LIVE';
        
        // Initialize session time
        sessionStartTime = Date.now();
        sessionTimerInterval = setInterval(updateSessionTimer, 1000);
        
        // Launch dynamic analyzer polling loop
        const interval = sliderInterval.value;
        analysisTimer = setInterval(captureAndAnalyzeFrame, interval);
        
        // Draw empty canvas overlay to avoid artifacts
        clearCanvas();
        
    } catch (err) {
        console.error('Session startup failure:', err);
        showOverlay(loadingOverlay, false);
        btnStart.disabled = false;
        selectCamera.disabled = false;
        stopWebcam();
        alert('Failed to initialize session. Make sure FastAPI server is running on Port 8000 and DeepFace models are active.');
    }
}

function stopAnalysisSession() {
    isRunning = false;
    clearInterval(analysisTimer);
    clearInterval(sessionTimerInterval);
    
    stopWebcam();
    clearCanvas();
    
    btnStart.disabled = false;
    btnStop.disabled = true;
    selectCamera.disabled = false;
    
    statusPulse.className = 'pulse-dot paused';
    statusLabel.textContent = 'PAUSED';
    cameraFpsBadge.textContent = '0.0 FPS';
    dominantBadge.textContent = 'NEUTRAL';
    dominantBadge.style.background = '#64748b';
    dominantBadge.style.boxShadow = 'none';
    
    showOverlay(standbyOverlay, true);
    
    // Clear dynamic chart highlights
    chartBarsContainer.classList.remove('active-detected');
    document.querySelectorAll('.emotion-bar-row').forEach(row => {
        row.classList.remove('highlighted');
    });
}

function showOverlay(el, show, text = "") {
    if (show) {
        el.classList.remove('hidden');
        if (text && el === loadingOverlay) {
            loadingText.textContent = text;
        }
    } else {
        el.classList.add('hidden');
    }
}

function drawStandbyOverlay(show) {
    showOverlay(standbyOverlay, show);
}

// ─────────────────────────────────────────────
// SESSION STATISTICS CALCULATORS
// ─────────────────────────────────────────────
function updateSessionTimer() {
    if (!sessionStartTime) return;
    const diff = Date.now() - sessionStartTime;
    const seconds = Math.floor((diff / 1000) % 60);
    const minutes = Math.floor((diff / 1000 / 60) % 60);
    metricTimer.textContent = `${minutes.toString().padStart(2, '0')}:${seconds.toString().padStart(2, '0')}`;
}

function updateMetricsUI(latencyMs) {
    metricFrames.textContent = totalFrames;
    
    // Track Latency
    latencyHistory.push(latencyMs);
    if (latencyHistory.length > 50) latencyHistory.shift();
    
    const sum = latencyHistory.reduce((a, b) => a + b, 0);
    const avg = Math.round(sum / latencyHistory.length);
    metricLatency.textContent = `${avg} ms`;
    cameraFpsBadge.textContent = `${(1000 / latencyMs).toFixed(1)} FPS`;
}

// ─────────────────────────────────────────────
// FRAME CAPTURE & ANALYSIS API LOOP
// ─────────────────────────────────────────────
async function captureAndAnalyzeFrame() {
    if (!isRunning || !stream) return;
    
    // Create in-memory offscreen canvas to scale and convert frame to JPEG blob
    const capCanvas = document.createElement('canvas');
    capCanvas.width = webcam.videoWidth;
    capCanvas.height = webcam.videoHeight;
    
    const ctx = capCanvas.getContext('2d');
    // Mirror standard rendering of frames
    ctx.drawImage(webcam, 0, 0, capCanvas.width, capCanvas.height);
    
    // Capture to Base64 (data-URI prefix must be stripped out for API compatibility)
    const base64DataUri = capCanvas.toDataURL('image/jpeg', 0.82);
    const rawBase64 = base64DataUri.replace(/^data:image\/jpeg;base64,/, "");
    
    const startTime = performance.now();
    
    try {
        const response = await fetch('/analyse/base64', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ image: rawBase64 })
        });
        
        const duration = Math.round(performance.now() - startTime);
        
        if (!response.ok) {
            // Unprocessable Entity (like face not found)
            if (response.status === 422) {
                clearCanvas();
                return;
            }
            throw new Error(`API error ${response.status}`);
        }
        
        const data = await response.json();
        
        totalFrames++;
        updateMetricsUI(data.processing_ms || duration);
        
        // Render Bounding Box and dynamic overlays
        renderAnalysisOverlays(data);
        
    } catch (err) {
        console.warn('Analysis polling error (e.g. face undetected):', err);
        clearCanvas(); // clear bounding box artifacts
    }
}

// ─────────────────────────────────────────────
// DRAW OVERLAYS (CANVAS AND CHARTS)
// ─────────────────────────────────────────────
function clearCanvas() {
    const ctx = overlayCanvas.getContext('2d');
    ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
}

function renderAnalysisOverlays(result) {
    const ctx = overlayCanvas.getContext('2d');
    clearCanvas();
    
    const dom = result.dominant_emotion;
    const conf = result.confidence;
    const scores = result.scores;
    const box = result.bounding_box;
    
    const domColor = EMOTION_COLORS[dom] || '#ffffff';
    
    // 1. Draw Canvas Face Box (scaling coordinates relative to the canvas aspect)
    if (box) {
        ctx.strokeStyle = domColor;
        ctx.lineWidth = 4;
        ctx.shadowColor = domColor;
        ctx.shadowBlur = 8;
        
        // Bounding Box
        ctx.strokeRect(box.x, box.y, box.w, box.h);
        
        // Add tag overlay above box
        ctx.fillStyle = domColor;
        ctx.shadowBlur = 0;
        ctx.font = '700 18px "Outfit", sans-serif';
        const label = `${dom.toUpperCase()} ${conf.toFixed(1)}%`;
        const textWidth = ctx.measureText(label).width;
        
        // Label background badge
        const badgeY = box.y - 30 > 0 ? box.y - 30 : box.y + box.h + 10;
        ctx.fillRect(box.x, badgeY, textWidth + 14, 26);
        
        // Label Text
        ctx.fillStyle = '#000000';
        ctx.fillText(label, box.x + 7, badgeY + 19);
    }
    
    // 2. Update Dominant Emotion Badge
    dominantBadge.textContent = dom.toUpperCase();
    dominantBadge.style.background = domColor;
    dominantBadge.style.boxShadow = `0 0 15px ${domColor}80`;
    
    // 3. Render Chart Progress Bars
    chartBarsContainer.classList.add('active-detected');
    
    Object.keys(scores).forEach(emotion => {
        const score = scores[emotion];
        const barFill = document.getElementById(`fill-${emotion}`);
        const scoreVal = document.getElementById(`score-${emotion}`);
        const barRow = document.querySelector(`.emotion-bar-row[data-emotion="${emotion}"]`);
        
        if (barFill && scoreVal && barRow) {
            // Smooth expand/retract animation via width
            barFill.style.width = `${score.toFixed(1)}%`;
            scoreVal.textContent = `${score.toFixed(1)}%`;
            
            // Highlight the dominant row
            if (emotion === dom) {
                barRow.classList.add('highlighted');
            } else {
                barRow.classList.remove('highlighted');
            }
        }
        
        // Track Peak Emotion
        if (score > peakEmotion.score) {
            peakEmotion = { emotion: emotion, score: score };
            metricPeak.textContent = `${peakEmotion.emotion.toUpperCase()} (${peakEmotion.score.toFixed(1)}%)`;
            metricPeak.style.color = EMOTION_COLORS[emotion];
        }
    });
    
    // 4. Log to history table
    logToHistory(dom, conf, result.processing_ms);
}

// ─────────────────────────────────────────────
// HISTORY LOG & TABLE APPENDS
// ─────────────────────────────────────────────
function logToHistory(emotion, confidence, latency) {
    const timestamp = new Date().toLocaleTimeString();
    
    const entry = {
        time: timestamp,
        emotion: emotion,
        confidence: confidence,
        latency: latency
    };
    
    historyLog.push(entry);
    if (historyLog.length > 50) historyLog.shift(); // keep last 50
    
    // Prepend row to table
    if (noHistoryPlaceholder) {
        noHistoryPlaceholder.remove();
    }
    
    const row = document.createElement('tr');
    
    const badgeClass = `history-badge hist-${emotion}`;
    row.innerHTML = `
        <td>${timestamp}</td>
        <td><span class="${badgeClass}">${emotion}</span></td>
        <td style="font-weight:700;">${confidence.toFixed(1)}%</td>
        <td style="color:var(--text-muted);">${latency ? latency.toFixed(0) : '—'} ms</td>
    `;
    
    // Insert at top
    historyRows.insertBefore(row, historyRows.firstChild);
    
    // Strip excess rows past 50 in DOM
    while (historyRows.children.length > 50) {
        historyRows.lastChild.remove();
    }
}

// ─────────────────────────────────────────────
// UTILITIES: EXPORT & CLEAR LOGS
// ─────────────────────────────────────────────
function exportSessionData() {
    if (historyLog.length === 0) {
        alert('No data to export.');
        return;
    }
    
    const dataStr = "data:text/json;charset=utf-8," + encodeURIComponent(JSON.stringify(historyLog, null, 2));
    const downloadAnchor = document.createElement('a');
    downloadAnchor.setAttribute("href", dataStr);
    downloadAnchor.setAttribute("download", `emotionlens_history_${Date.now()}.json`);
    document.body.appendChild(downloadAnchor);
    downloadAnchor.click();
    downloadAnchor.remove();
}

function clearSessionData() {
    if (!confirm('Are you sure you want to clear session statistics and history logs?')) return;
    
    // Reset memory counters
    totalFrames = 0;
    latencyHistory = [];
    peakEmotion = { emotion: '—', score: 0 };
    historyLog = [];
    
    // Clear DOM
    metricTimer.textContent = "00:00";
    metricFrames.textContent = "0";
    metricLatency.textContent = "0 ms";
    metricPeak.textContent = "—";
    metricPeak.style.color = 'var(--text-primary)';
    
    // Reset table
    historyRows.innerHTML = '';
    historyRows.appendChild(noHistoryPlaceholder);
    
    // Reset Chart Progress Bars
    document.querySelectorAll('.bar-fill').forEach(bar => {
        bar.style.width = '0%';
    });
    document.querySelectorAll('.bar-percentage').forEach(percentage => {
        percentage.textContent = '0.0%';
    });
    
    clearCanvas();
}
