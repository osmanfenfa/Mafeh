// Renders a Fraud/Legitimate chart and a SHAP importance chart for each
// trained model, using data injected by dashboard.html (window.dashboardModels)
// and Chart.js loaded from CDN in the same template.
(function () {
  const models = window.dashboardModels || [];
  if (!window.Chart) return;

  models.forEach((model) => {
    const distributionEl = document.getElementById(model.fraudChartId);
    if (distributionEl) {
      new Chart(distributionEl, {
        type: "doughnut",
        data: {
          labels: ["Fraud", "Legitimate"],
          datasets: [
            {
              data: [model.fraudCount, model.legitimateCount],
              backgroundColor: ["#c0392b", "#1e8449"],
            },
          ],
        },
        options: {
          plugins: { legend: { position: "bottom" } },
        },
      });
    }

    const shapEl = document.getElementById(model.shapChartId);
    if (shapEl) {
      const features = model.shapFeatures || [];
      new Chart(shapEl, {
        type: "bar",
        data: {
          labels: features.map((f) => f.feature),
          datasets: [
            {
              label: "Mean |SHAP value|",
              data: features.map((f) => f.importance),
              backgroundColor: "#1f5f8b",
            },
          ],
        },
        options: {
          indexAxis: "y",
          plugins: { legend: { display: false } },
          scales: { x: { beginAtZero: true } },
        },
      });
    }
  });
})();
