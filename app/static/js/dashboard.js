(function () {
  const counts = window.dashboardPredictions;
  const el = document.getElementById("predictionChart");
  if (!window.Chart || !counts || !el) return;

  new Chart(el, {
    type: "doughnut",
    data: {
      labels: ["FRAUD", "LEGITIMATE"],
      datasets: [
        {
          data: [counts.fraud, counts.legitimate],
          backgroundColor: ["#c0392b", "#1e8449"],
        },
      ],
    },
    options: {
      plugins: { legend: { position: "bottom" } },
    },
  });
})();
