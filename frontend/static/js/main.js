// Shared helper utilities across pages
document.addEventListener("DOMContentLoaded", () => {
  // Subtle active health status refresh if badge exists
  const statusEl = document.getElementById("navModelStatus");
  if (!statusEl) return;

  fetch("/api/health")
    .then((res) => res.json())
    .then((data) => {
      if (data.model_ready) {
        statusEl.className = "status-pill status-pill-ready";
        statusEl.innerHTML = `<i class="fa-solid fa-circle-check"></i> Model Ready`;
      } else {
        statusEl.className = "status-pill status-pill-pending";
        statusEl.innerHTML = `<i class="fa-solid fa-clock"></i> Run Notebooks`;
      }
    })
    .catch(() => {
      // Leave server-rendered status badge intact
    });
});
