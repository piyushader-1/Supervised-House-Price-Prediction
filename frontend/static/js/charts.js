// Analytics Dashboard charts using Chart.js (strictly real data from APIs)
document.addEventListener("DOMContentLoaded", () => {
  const priceCanvas = document.getElementById("priceDistChart");
  if (!priceCanvas) return;

  // 1. Load real dataset info from House_Data.csv
  fetch("/api/dataset/info")
    .then((res) => res.json())
    .then((resp) => {
      if (!resp.success) return;
      const d = resp.data;
      document.getElementById("kpiRecords").textContent = d.rows.toLocaleString();
      document.getElementById("kpiFeatures").textContent = `${d.columns} raw / 7 model`;

      // Price distribution bar chart
      new Chart(priceCanvas.getContext("2d"), {
        type: "bar",
        data: {
          labels: d.price_distribution.labels,
          datasets: [
            {
              label: "Number of Properties",
              data: d.price_distribution.counts,
              backgroundColor: "rgba(29, 78, 216, 0.82)",
              borderRadius: 6,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { display: false } },
          scales: {
            x: { title: { display: true, text: "Price Range (₹ Lakhs)" } },
            y: { title: { display: true, text: "Properties" }, beginAtZero: true },
          },
        },
      });
    })
    .catch((err) => console.error("Dataset info error:", err));

  // 2. Load real model metrics & comparison (if notebooks have been run)
  fetch("/api/model/metrics")
    .then((res) => res.json())
    .then((resp) => {
      const notice = document.getElementById("modelPendingNotice");
      if (!resp.success || !resp.model_ready) {
        if (notice) notice.classList.remove("d-none");
        return;
      }

      const meta = resp.metadata || {};
      const metrics = meta.metrics || {};
      const report = resp.evaluation_report || {};

      document.getElementById("kpiBestModel").textContent = meta.best_model_name || "Trained";
      document.getElementById("kpiR2").textContent =
        metrics.r2 != null ? metrics.r2.toFixed(4) : "—";
      document.getElementById("kpiMAE").textContent =
        metrics.mae != null ? `₹${metrics.mae.toFixed(2)} L` : "—";
      document.getElementById("kpiRMSE").textContent =
        metrics.rmse != null ? `₹${metrics.rmse.toFixed(2)} L` : "—";

      // Model comparison chart
      const compModels = report.all_models || [];
      if (compModels.length > 0) {
        document.getElementById("compEmpty")?.classList.add("d-none");
        new Chart(document.getElementById("modelCompChart").getContext("2d"), {
          type: "bar",
          data: {
            labels: compModels.map((m) => m.Model),
            datasets: [
              {
                label: "Test R² Score",
                data: compModels.map((m) => m.R2),
                backgroundColor: "rgba(5, 150, 105, 0.85)",
                borderRadius: 6,
              },
            ],
          },
          options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
              y: { beginAtZero: true, max: 1.0, title: { display: true, text: "R² Score" } },
            },
          },
        });
      }

      // Actual vs Predicted scatter chart
      const avp = report.actual_vs_predicted || [];
      if (avp.length > 0) {
        document.getElementById("avpEmpty")?.classList.add("d-none");
        new Chart(document.getElementById("avpChart").getContext("2d"), {
          type: "scatter",
          data: {
            datasets: [
              {
                label: "Actual vs Predicted (₹ Lakhs)",
                data: avp.map((pt) => ({ x: pt.actual, y: pt.predicted })),
                backgroundColor: "rgba(29, 78, 216, 0.65)",
                pointRadius: 5,
              },
            ],
          },
          options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
              x: { title: { display: true, text: "Actual Price (₹ Lakhs)" } },
              y: { title: { display: true, text: "Predicted Price (₹ Lakhs)" } },
            },
          },
        });
      }

      // Feature importance horizontal bar chart
      const fi = report.feature_importances || [];
      if (fi.length > 0) {
        document.getElementById("fiEmpty")?.classList.add("d-none");
        new Chart(document.getElementById("featureImpChart").getContext("2d"), {
          type: "bar",
          data: {
            labels: fi.map((item) => item.feature),
            datasets: [
              {
                label: "Importance",
                data: fi.map((item) => item.importance),
                backgroundColor: "rgba(15, 23, 42, 0.85)",
                borderRadius: 5,
              },
            ],
          },
          options: {
            indexAxis: "y",
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
          },
        });
      }
    })
    .catch((err) => console.error("Metrics error:", err));
});
