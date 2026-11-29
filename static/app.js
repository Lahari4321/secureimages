// CipherVision Production Frontend Engine
const schemeVal = document.getElementById("schemeVal");
const countVal = document.getElementById("countVal");
const vaultList = document.getElementById("vaultList");
const vaultRecordCount = document.getElementById("vaultRecordCount");
const searchOutput = document.getElementById("searchOutput");
const inspectorBody = document.getElementById("inspectorBody");

const btnLoadDemo = document.getElementById("btnLoadDemo");
const btnClearVault = document.getElementById("btnClearVault");
const enrollForm = document.getElementById("enrollForm");
const enrollFile = document.getElementById("enrollFile");
const enrollCategory = document.getElementById("enrollCategory");
const searchForm = document.getElementById("searchForm");
const searchFile = document.getElementById("searchFile");
const btnExecuteSearch = document.getElementById("btnExecuteSearch");

let selectedTopK = 3;

// Configure Top-K selector chips
document.querySelectorAll(".k-chip").forEach(chip => {
  chip.addEventListener("click", () => {
    document.querySelectorAll(".k-chip").forEach(c => c.classList.remove("active"));
    chip.classList.add("active");
    selectedTopK = parseInt(chip.dataset.k, 10) || 3;
  });
});

// Dropzone file trigger
const dropzoneCard = document.querySelector(".dropzone-card");
if (dropzoneCard && enrollFile) {
  dropzoneCard.addEventListener("click", (e) => {
    if (e.target.tagName !== "INPUT" && e.target.tagName !== "BUTTON") {
      enrollFile.click();
    }
  });

  enrollFile.addEventListener("change", () => {
    if (enrollFile.files.length > 0) {
      const fileName = enrollFile.files[0].name;
      dropzoneCard.querySelector(".drop-text strong").textContent = fileName;
      dropzoneCard.querySelector(".drop-text span").textContent = `${formatBytes(enrollFile.files[0].size)} selected for encryption`;
    }
  });
}

async function api(url, options = {}) {
  const resp = await fetch(url, options);
  const data = await resp.json();
  if (!resp.ok) {
    throw new Error(data.detail || `Request failed (${resp.status})`);
  }
  return data;
}

async function refreshVaultAndStats() {
  const [status, vault] = await Promise.all([
    api("/api/status"),
    api("/api/vault")
  ]);

  schemeVal.textContent = `${status.he_scheme} • ${status.cnn_backbone}`;
  countVal.textContent = `${vault.count} Records`;
  vaultRecordCount.textContent = `${vault.count} encrypted`;

  if (!vault.items || vault.items.length === 0) {
    vaultList.innerHTML = `
      <div class="empty-state">
        <div class="empty-icon">&empty;</div>
        <p>No encrypted records registered yet.</p>
        <span>Click <strong>Seed Benchmark</strong> above or upload an image to populate the vault.</span>
      </div>
    `;
    return;
  }

  vaultList.innerHTML = vault.items.map(item => `
    <div class="vault-record">
      <div class="record-left">
        <div class="record-lock-tag">&#128274;</div>
        <div class="record-meta">
          <strong>${escapeHtml(item.display_name)}</strong>
          <span>ID: ${item.image_id} &bull; Tag: ${escapeHtml(item.category)} &bull; CKKS: ${formatBytes(item.enc_vector_bytes_len)}</span>
        </div>
      </div>
      <div class="record-actions">
        <button class="btn-inspect" onclick="inspectItem('${item.image_id}')">Inspect Cipher</button>
        <button class="btn-record-del" onclick="deleteItem('${item.image_id}')" title="Delete record">&times;</button>
      </div>
    </div>
  `).join("");
}

window.inspectItem = async function(id) {
  try {
    const info = await api(`/api/vault/${id}/inspect`);
    inspectorBody.innerHTML = `
      <div class="inspector-data">
        <div class="data-stats-row">
          <div class="telemetry-cell">
            <span class="t-label">IMAGE IDENTIFIER</span>
            <span class="t-val">${info.image_id}</span>
          </div>
          <div class="telemetry-cell">
            <span class="t-label">CKKS POLYNOMIAL BYTES</span>
            <span class="t-val">${formatBytes(info.enc_vector_bytes_len)}</span>
          </div>
          <div class="telemetry-cell">
            <span class="t-label">AES-256-GCM CIPHERTEXT</span>
            <span class="t-val">${formatBytes(info.enc_image_bytes_len)}</span>
          </div>
          <div class="telemetry-cell">
            <span class="t-label">SERVER SECRET KEY</span>
            <span class="t-val" style="color: var(--emerald);">ZERO (NONE)</span>
          </div>
        </div>

        <div>
          <span class="code-title">RING-LWE HOMOMORPHIC CIPHERTEXT (First 96 Hex Bytes):</span>
          <div class="code-view-box">${info.enc_vector_hex_preview}... [REST OF POLYNOMIAL ENCRYPTED ON UNTRUSTED SERVER]</div>
        </div>

        <div>
          <span class="code-title">AES-256-GCM AUTHENTICATED PAYLOAD (Nonce + Auth Tag + Ciphertext):</span>
          <div class="code-view-box">${info.enc_image_hex_preview}... [RAW IMAGE PIXELS FULLY OBFUSCATED]</div>
        </div>
      </div>
    `;
    document.getElementById("inspectorCard").scrollIntoView({ behavior: 'smooth' });
  } catch (err) {
    alert(err.message);
  }
};

window.deleteItem = async function(id) {
  try {
    await api(`/api/vault/${id}`, { method: "DELETE" });
    await refreshVaultAndStats();
  } catch (err) {
    alert(err.message);
  }
};

function renderResults(data) {
  const t = data.telemetry;
  const title = data.query_filename
    ? `Held-out Test Query: ${escapeHtml(data.query_filename)} (${escapeHtml(data.query_category)})`
    : `Custom Query Image (${t.weights_source})`;

  searchOutput.innerHTML = `
    <div class="query-card-header">
      <img src="${data.query_preview_url}" class="query-thumbnail" alt="Query" />
      <div class="query-titles">
        <strong>${title}</strong>
        <span>Evaluated homomorphically over ${t.candidates_evaluated} ciphertexts in cloud vault</span>
      </div>
    </div>

    <div class="telemetry-strip">
      <div class="telemetry-cell">
        <span class="t-label">CNN EMBEDDING</span>
        <span class="t-val">${t.cnn_extract_ms} ms</span>
      </div>
      <div class="telemetry-cell">
        <span class="t-label">CKKS ENCRYPT</span>
        <span class="t-val">${t.query_encrypt_ms} ms</span>
      </div>
      <div class="telemetry-cell">
        <span class="t-label">BLIND HE EVAL</span>
        <span class="t-val" style="color: var(--emerald);">${t.server_he_compute_ms} ms</span>
      </div>
      <div class="telemetry-cell">
        <span class="t-label">CLIENT DECRYPT</span>
        <span class="t-val">${t.client_decrypt_ms} ms</span>
      </div>
    </div>

    <div class="match-cards-deck">
      ${data.matches.map(m => `
        <div class="match-item-card">
          <div class="rank-tag-badge">#${m.rank}</div>
          <img src="${m.image_data_url}" alt="${escapeHtml(m.display_name)}" />
          <div class="match-card-info">
            <div class="m-name" title="${escapeHtml(m.display_name)}">${escapeHtml(m.display_name)}</div>
            <div class="m-score">Cos: ${m.similarity_score.toFixed(4)}</div>
          </div>
        </div>
      `).join("")}
    </div>
  `;
}

// Preset benchmark triggers
document.querySelectorAll(".demo-query-btn").forEach(btn => {
  btn.addEventListener("click", async () => {
    const category = btn.dataset.cat;
    searchOutput.innerHTML = `
      <div class="awaiting-query">
        <div class="radar-scan"><div class="radar-line"></div></div>
        <h4>Evaluating "${category}" in Cipher-Space...</h4>
        <p>Executing client embedding projection, Ring-LWE encryption, and server SIMD dot product.</p>
      </div>
    `;
    try {
      const data = await api("/api/search/demo-variant", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ category, top_k: selectedTopK })
      });
      renderResults(data);
    } catch (err) {
      searchOutput.innerHTML = `<div class="awaiting-query"><p style="color: var(--rose);">${escapeHtml(err.message)}</p></div>`;
    }
  });
});

// Seed Demo dataset
btnLoadDemo.addEventListener("click", async () => {
  btnLoadDemo.disabled = true;
  btnLoadDemo.querySelector("span").textContent = "Encrypting (12)...";
  try {
    await api("/api/demo/load", { method: "POST" });
    await refreshVaultAndStats();
  } catch (err) {
    alert(err.message);
  } finally {
    btnLoadDemo.disabled = false;
    btnLoadDemo.querySelector("span").textContent = "Seed Benchmark (12)";
  }
});

// Clear Vault
btnClearVault.addEventListener("click", async () => {
  if (confirm("Are you sure you want to purge all encrypted records from the vault?")) {
    await api("/api/vault/clear", { method: "POST" });
    await refreshVaultAndStats();
  }
});

// Form upload enroll
enrollForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!enrollFile.files.length) return;

  const fd = new FormData();
  fd.append("file", enrollFile.files[0]);
  fd.append("category", enrollCategory.value || "custom");

  try {
    await api("/api/enroll", { method: "POST", body: fd });
    enrollFile.value = "";
    dropzoneCard.querySelector(".drop-text strong").textContent = "Enroll Encrypted Image";
    dropzoneCard.querySelector(".drop-text span").textContent = "Drop image or click to browse";
    await refreshVaultAndStats();
  } catch (err) {
    alert(err.message);
  }
});

// Custom query form search
searchForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!searchFile.files.length) return;

  const fd = new FormData();
  fd.append("file", searchFile.files[0]);
  fd.append("top_k", selectedTopK);

  searchOutput.innerHTML = `
    <div class="awaiting-query">
      <div class="radar-scan"><div class="radar-line"></div></div>
      <h4>Homomorphic Search in Progress...</h4>
      <p>Performing privacy-preserving similarity search over indexed ciphertexts.</p>
    </div>
  `;

  try {
    const data = await api("/api/search", { method: "POST", body: fd });
    renderResults(data);
  } catch (err) {
    searchOutput.innerHTML = `<div class="awaiting-query"><p style="color: var(--rose);">${escapeHtml(err.message)}</p></div>`;
  }
});

function formatBytes(b) {
  if (!b) return "0 B";
  return `${(b / 1024).toFixed(1)} KB`;
}

function escapeHtml(t) {
  return String(t).replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
}

// Initial hydration
refreshVaultAndStats().catch(console.error);
