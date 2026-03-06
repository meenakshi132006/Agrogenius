/* ═══════════════════════════════════════════
   AgroDetect AI — Frontend Logic
   ═══════════════════════════════════════════ */

// ─── DOM References ───────────────────────
const dropZone       = document.getElementById('dropZone');
const fileInput      = document.getElementById('fileInput');
const browseBtn      = document.getElementById('browseBtn');
const removeBtn      = document.getElementById('removeBtn');
const analyzeBtn     = document.getElementById('analyzeBtn');
const newAnalysisBtn = document.getElementById('newAnalysisBtn');
const previewImg     = document.getElementById('previewImg');
const uploadIdle     = document.getElementById('uploadIdle');
const uploadPreview  = document.getElementById('uploadPreview');
const uploadActions  = document.getElementById('uploadActions');
const analyzingState = document.getElementById('analyzingState');
const resultsPanel   = document.getElementById('resultsPanel');
const statusDot      = document.getElementById('statusDot');
const statusText     = document.getElementById('statusText');
const diseasesGrid   = document.getElementById('diseasesGrid');

let currentFile = null;

// ─── Health Check ─────────────────────────
async function checkHealth() {
  try {
    const res = await fetch('/api/health');
    const data = await res.json();
    if (data.status === 'online') {
      statusDot.className = 'status-dot online';
      statusText.textContent = data.model_loaded ? 'Model Ready' : 'Demo Mode';
    }
  } catch {
    statusDot.className = 'status-dot offline';
    statusText.textContent = 'Offline';
  }
}

// ─── File Handling ─────────────────────────
function handleFile(file) {
  if (!file || !file.type.startsWith('image/')) {
    showToast('Please upload a valid image file.');
    return;
  }
  if (file.size > 16 * 1024 * 1024) {
    showToast('File too large. Max 16MB.');
    return;
  }
  currentFile = file;
  const url = URL.createObjectURL(file);
  previewImg.src = url;
  uploadIdle.style.display = 'none';
  uploadPreview.style.display = 'block';
  uploadActions.style.display = 'block';
  resultsPanel.style.display = 'none';
}

browseBtn.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', e => handleFile(e.target.files[0]));
removeBtn.addEventListener('click', resetUpload);

// Drag and Drop
dropZone.addEventListener('dragover', e => {
  e.preventDefault();
  dropZone.classList.add('drag-over');
});
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
dropZone.addEventListener('drop', e => {
  e.preventDefault();
  dropZone.classList.remove('drag-over');
  handleFile(e.dataTransfer.files[0]);
});
dropZone.addEventListener('click', (e) => {
  if (e.target === dropZone || e.target.closest('#uploadIdle')) {
    if (!currentFile) fileInput.click();
  }
});

// ─── Reset ────────────────────────────────
function resetUpload() {
  currentFile = null;
  fileInput.value = '';
  previewImg.src = '';
  uploadIdle.style.display = 'flex';
  uploadPreview.style.display = 'none';
  uploadActions.style.display = 'none';
  analyzingState.style.display = 'none';
  resultsPanel.style.display = 'none';
  uploadPreview.classList.remove('scanning');
  resetSteps();
}
newAnalysisBtn.addEventListener('click', resetUpload);

// ─── Analysis ─────────────────────────────
analyzeBtn.addEventListener('click', runAnalysis);

async function runAnalysis() {
  if (!currentFile) return;

  // Show analyzing state
  uploadActions.style.display = 'none';
  analyzingState.style.display = 'flex';
  uploadPreview.classList.add('scanning');
  resultsPanel.style.display = 'none';
  resetSteps();

  // Animate steps
  await animateStep('step1', 300);
  await animateStep('step2', 600);
  await animateStep('step3', 800);

  // Send to API
  try {
    const formData = new FormData();
    formData.append('file', currentFile);

    const res = await fetch('/api/predict', {
      method: 'POST',
      body: formData
    });

    const data = await res.json();

    if (!res.ok || !data.success) {
      throw new Error(data.error || 'Analysis failed');
    }

    await animateStep('step4', 400);
    await sleep(300);

    showResults(data.prediction);

  } catch (err) {
    showToast(err.message || 'Analysis failed. Try again.');
    resetUpload();
    uploadActions.style.display = 'block';
  } finally {
    analyzingState.style.display = 'none';
    uploadPreview.classList.remove('scanning');
  }
}

async function animateStep(id, delay) {
  await sleep(delay);
  const el = document.getElementById(id);
  if (el) {
    // Mark previous done
    const prev = el.previousElementSibling;
    if (prev && prev.classList.contains('step')) {
      prev.classList.remove('active');
      prev.classList.add('done');
    }
    el.classList.add('active');
  }
}

function resetSteps() {
  ['step1','step2','step3','step4'].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.classList.remove('active','done');
  });
}

// ─── Display Results ──────────────────────
function showResults(pred) {
  resultsPanel.style.display = 'flex';

  // Severity Badge
  const sev = pred.severity;
  const severityDot  = document.getElementById('severityDot');
  const severityLabel = document.getElementById('severityLabel');
  const resultBadge  = document.getElementById('resultBadge');
  
  resultBadge.className = `result-badge severity-${sev.toLowerCase()}`;
  severityLabel.textContent = sev === 'None' ? '✓ Healthy' : `⚠ ${sev} Severity`;

  // Confidence
  const conf = pred.confidence;
  document.getElementById('confValue').textContent = `${conf}%`;
  
  // Animate fill bar
  setTimeout(() => {
    document.getElementById('confidenceFill').style.width = `${conf}%`;
  }, 100);

  // Name and plant
  document.getElementById('plantTag').textContent = `🌿 ${pred.plant}`;
  document.getElementById('diseaseName').textContent = pred.display_name;

  // Description
  document.getElementById('resultDescription').textContent = pred.description;

  // Treatment list
  const tList = document.getElementById('treatmentList');
  tList.innerHTML = pred.treatment.map(t => `<li>${t}</li>`).join('');

  // Prevention list
  const pList = document.getElementById('preventionList');
  pList.innerHTML = pred.prevention.map(p => `<li>${p}</li>`).join('');

  // Top predictions
  const barsEl = document.getElementById('predictionBars');
  barsEl.innerHTML = pred.top_predictions.map((p, i) => `
    <div class="pred-item">
      <span class="pred-label">${p.display || p.class}</span>
      <div class="pred-bar-bg">
        <div class="pred-bar-fill ${i === 0 ? 'primary' : ''}" 
             style="width:0" 
             data-width="${p.confidence}"></div>
      </div>
      <span class="pred-conf">${p.confidence}%</span>
    </div>
  `).join('');

  setTimeout(() => {
    barsEl.querySelectorAll('.pred-bar-fill').forEach(el => {
      el.style.width = el.dataset.width + '%';
    });
  }, 200);

  // Scroll to results
  resultsPanel.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

// ─── Disease Library ──────────────────────
let allDiseases = [];

async function loadDiseases() {
  try {
    const res = await fetch('/api/diseases');
    const data = await res.json();
    allDiseases = data.diseases;
    renderDiseases(allDiseases);
  } catch {
    console.warn('Could not load disease library');
  }
}

function renderDiseases(list) {
  diseasesGrid.innerHTML = list.map(d => `
    <div class="disease-card" style="--card-color:${d.color}" data-plant="${d.plant}">
      <div class="dc-plant">${d.plant}</div>
      <div class="dc-name">${d.display}</div>
      <span class="dc-severity sev-${d.severity}">${d.severity === 'None' ? '✓ Healthy' : d.severity}</span>
    </div>
  `).join('');
}

// Filter
document.querySelectorAll('.filter-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    const f = btn.dataset.filter;
    renderDiseases(f === 'all' ? allDiseases : allDiseases.filter(d => d.plant === f));
  });
});

// ─── Utilities ────────────────────────────
function sleep(ms) { return new Promise(r => setTimeout(r, ms)); }

function showToast(msg) {
  const existing = document.querySelector('.toast');
  if (existing) existing.remove();
  const toast = document.createElement('div');
  toast.className = 'toast';
  toast.textContent = msg;
  document.body.appendChild(toast);
  setTimeout(() => toast.remove(), 4000);
}

// Navbar active state on scroll
const sections = document.querySelectorAll('section[id]');
window.addEventListener('scroll', () => {
  const y = window.scrollY + 100;
  sections.forEach(sec => {
    const top = sec.offsetTop, h = sec.offsetHeight;
    const link = document.querySelector(`.nav-link[href="#${sec.id}"]`);
    if (link) link.classList.toggle('active', y >= top && y < top + h);
  });
});

// ─── Init ─────────────────────────────────
checkHealth();
loadDiseases();
