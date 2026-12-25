// Prediction page logic: load options, submit real prediction, load SQLite history
document.addEventListener("DOMContentLoaded", () => {
  const form = document.getElementById("predictionForm");
  if (!form) return;

  const locationSelect = document.getElementById("location");
  const areaTypeSelect = document.getElementById("area_type");
  const availabilitySelect = document.getElementById("availability_status");
  const predictBtn = document.getElementById("predictBtn");
  const resetBtn = document.getElementById("resetBtn");
  const errorAlert = document.getElementById("predictionError");
  const errorText = document.getElementById("predictionErrorText");
  const resultPlaceholder = document.getElementById("resultPlaceholder");
  const resultBox = document.getElementById("resultBox");
  const historyBody = document.getElementById("historyTableBody");

  // Populate dropdowns from /api/model/features
  fetch("/api/model/features")
    .then((res) => res.json())
    .then((data) => {
      if (!data.success) return;

      locationSelect.innerHTML = `<option value="">Select location...</option>`;
      (data.locations || []).forEach((loc) => {
        const opt = document.createElement("option");
        opt.value = loc;
        opt.textContent = loc;
        locationSelect.appendChild(opt);
      });

      areaTypeSelect.innerHTML = "";
      (data.area_types || []).forEach((area) => {
        const opt = document.createElement("option");
        opt.value = area;
        opt.textContent = area;
        areaTypeSelect.appendChild(opt);
      });

      availabilitySelect.innerHTML = "";
      (data.availability_options || ["Ready To Move", "Under Construction"]).forEach((av) => {
        const opt = document.createElement("option");
        opt.value = av;
        opt.textContent = av;
        availabilitySelect.appendChild(opt);
      });
    })
    .catch((err) => {
      console.error("Failed to load feature options:", err);
    });

  // Load recent predictions from SQLite
  function loadHistory() {
    if (!historyBody) return;
    fetch("/api/predictions/history?limit=15")
      .then((res) => res.json())
      .then((data) => {
        const rows = data.history || [];
        if (rows.length === 0) {
          historyBody.innerHTML = `
            <tr>
              <td colspan="7" class="text-center text-muted py-4">
                No predictions recorded yet. Run the notebooks and submit a property above!
              </td>
            </tr>`;
          return;
        }
        historyBody.innerHTML = rows
          .map(
            (r) => `
            <tr>
              <td>#${r.id}</td>
              <td class="fw-semibold">${escapeHtml(r.location)}</td>
              <td>${escapeHtml(r.area_type)}</td>
              <td>${Number(r.total_sqft).toLocaleString()} sq.ft.</td>
              <td>${r.bhk} BHK / ${r.bath} Bath / ${r.balcony} Balc.</td>
              <td class="fw-bold text-success">${escapeHtml(r.predicted_price_formatted)}</td>
              <td class="text-muted small">${escapeHtml(r.created_at)}</td>
            </tr>`
          )
          .join("");
      })
      .catch(() => {
        historyBody.innerHTML = `
          <tr>
            <td colspan="7" class="text-center text-muted py-3">Could not load history.</td>
          </tr>`;
      });
  }

  function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text == null ? "" : String(text);
    return div.innerHTML;
  }

  loadHistory();

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    errorAlert.classList.add("d-none");

    const payload = {
      location: locationSelect.value,
      area_type: areaTypeSelect.value,
      availability_status: availabilitySelect.value,
      total_sqft: parseFloat(document.getElementById("total_sqft").value),
      bhk: parseInt(document.getElementById("bhk").value, 10),
      bath: parseInt(document.getElementById("bath").value, 10),
      balcony: parseInt(document.getElementById("balcony").value, 10),
    };

    if (!payload.location) {
      showError("Please select a property location.");
      return;
    }
    if (Number.isNaN(payload.total_sqft) || payload.total_sqft < 100 || payload.total_sqft > 50000) {
      showError("Total square feet must be a number between 100 and 50,000.");
      return;
    }
    if (Number.isNaN(payload.bhk) || payload.bhk < 1 || payload.bhk > 20) {
      showError("Number of bedrooms (BHK) must be between 1 and 20.");
      return;
    }
    if (Number.isNaN(payload.bath) || payload.bath < 1 || payload.bath > 20) {
      showError("Number of bathrooms must be between 1 and 20.");
      return;
    }
    if (Number.isNaN(payload.balcony) || payload.balcony < 0 || payload.balcony > 10) {
      showError("Number of balconies must be between 0 and 10.");
      return;
    }

    predictBtn.disabled = true;
    const originalHtml = predictBtn.innerHTML;
    predictBtn.innerHTML = `<span class="spinner-border spinner-border-sm me-2"></span>Predicting...`;

    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await response.json();

      if (!response.ok || !data.success) {
        showError(data.error || "Prediction could not be generated.");
        return;
      }

      const p = data.prediction;
      resultPlaceholder.classList.add("d-none");
      resultBox.classList.remove("d-none");

      document.getElementById("resPriceFormatted").textContent = p.predicted_price_formatted;
      document.getElementById("resPriceLakhs").textContent = `(${p.predicted_price_lakhs.toFixed(2)} Lakhs)`;
      document.getElementById("resPriceSqft").textContent = `₹${Number(p.price_per_sqft).toLocaleString("en-IN")} / sq.ft.`;
      document.getElementById("resModel").textContent = `${p.model_name} (v${p.model_version})`;
      document.getElementById("resSummary").innerHTML = `
        <strong>${escapeHtml(p.inputs.bhk)} BHK</strong> •
        ${escapeHtml(p.inputs.bath)} Bath •
        ${escapeHtml(p.inputs.balcony)} Balcony •
        ${Number(p.inputs.total_sqft).toLocaleString()} sq.ft.<br>
        ${escapeHtml(p.inputs.location)} (${escapeHtml(p.inputs.area_type)}, ${escapeHtml(p.inputs.availability_status)})
      `;
      document.getElementById("resDisclaimer").textContent = p.disclaimer;

      loadHistory();
    } catch (err) {
      showError("Network error while contacting the prediction API.");
    } finally {
      predictBtn.disabled = false;
      predictBtn.innerHTML = originalHtml;
    }
  });

  resetBtn.addEventListener("click", () => {
    form.reset();
    errorAlert.classList.add("d-none");
    resultBox.classList.add("d-none");
    resultPlaceholder.classList.remove("d-none");
  });

  function showError(message) {
    if (errorText) {
      errorText.textContent = message;
    } else {
      errorAlert.textContent = message;
    }
    errorAlert.classList.remove("d-none");
    errorAlert.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
});
