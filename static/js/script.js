const FD001_SAMPLE = {
  subset: "FD001",
  unit_number: 1,
  time_cycles: 31,
  op_setting_1: -0.0006,
  op_setting_2: 0.0004,
  op_setting_3: 100.0,
  sensor_1: 518.67, sensor_2: 642.58, sensor_3: 1581.22, sensor_4: 1398.91,
  sensor_5: 14.62, sensor_6: 21.61, sensor_7: 554.42, sensor_8: 2388.08,
  sensor_9: 9056.40, sensor_10: 1.30, sensor_11: 47.23, sensor_12: 521.79,
  sensor_13: 2388.06, sensor_14: 8130.11, sensor_15: 8.4024, sensor_16: 0.03,
  sensor_17: 393.0, sensor_18: 2388.0, sensor_19: 100.0, sensor_20: 38.81,
  sensor_21: 23.3552
};

const sensorGrid = document.getElementById("sensor-grid");
for (let i = 1; i <= 21; i++) {
  const label = document.createElement("label");
  label.innerHTML = `sensor_${i} <input type="number" step="any" name="sensor_${i}" required />`;
  sensorGrid.appendChild(label);
}

function populateSample() {
  const form = document.getElementById("predict-form");
  Object.entries(FD001_SAMPLE).forEach(([key, val]) => {
    const el = form.elements.namedItem(key);
    if (el) el.value = val;
  });
}

async function loadHistory() {
  const container = document.getElementById("history-container");
  try {
    const res = await fetch("/api/history?limit=10");
    const data = await res.json();
    if (!data.mongodb_configured) {
      container.innerHTML = `<div class="result-empty">MongoDB Atlas not configured in this environment.</div>`;
      return;
    }
    if (!data.history || data.history.length === 0) {
      container.innerHTML = `<div class="result-empty">No prediction history recorded yet.</div>`;
      return;
    }
    container.innerHTML = data.history
      .map(
        (item) => `
        <div class="history-item">
          <strong>${item.subset}</strong> | Unit #${item.unit_number} (Cycle ${item.last_cycle})
          → <strong>${item.predicted_rul} cycles</strong> (${item.model_name})
        </div>`
      )
      .join("");
  } catch (err) {
    container.innerHTML = `<div class="error-box">Unable to load history.</div>`;
  }
}

document.getElementById("load-sample-btn").addEventListener("click", populateSample);
document.getElementById("refresh-history-btn").addEventListener("click", loadHistory);

document.getElementById("predict-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const output = document.getElementById("prediction-output");
  const formData = new FormData(e.target);
  const payload = {};
  for (const [k, v] of formData.entries()) {
    payload[k] = k === "subset" ? v : Number(v);
  }

  output.textContent = "Computing prediction...";
  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) {
      output.innerHTML = `<div class="error-box">${data.detail || "Prediction failed."}</div>`;
      return;
    }
    output.innerHTML = `
      <div class="rul-value">${data.predicted_rul} cycles</div>
      <div>Subset: <strong>${data.subset}</strong> | Unit #${data.unit_number} | Model: <strong>${data.model_name}</strong></div>
    `;
    loadHistory();
  } catch (err) {
    output.innerHTML = `<div class="error-box">Network error contacting prediction API.</div>`;
  }
});

populateSample();
loadHistory();
