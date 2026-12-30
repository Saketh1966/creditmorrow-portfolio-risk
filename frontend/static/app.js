async function api(path, opts = {}) {
  const res = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
  if (!res.ok) throw new Error(`${res.status}: ${await res.text()}`);
  return res.json();
}

function renderBench(bench) {
  const tbody = document.getElementById("bench-body");
  if (!bench.available) {
    tbody.innerHTML = '<tr><td colspan="7">Run scripts/benchmark.py first.</td></tr>';
    return;
  }
  const order = ["constant_baseline", "logistic", "random_forest", "xgboost"];
  tbody.innerHTML = order.map((k) => {
    const m = bench.models[k];
    const t = m.test;
    const u = m.test_utility_at_frozen_threshold;
    return `
      <tr>
        <td><strong>${m.model_name}</strong></td>
        <td>${t.pr_auc.toFixed(4)} <span style="color:var(--muted);font-size:11px;">[${t.pr_auc_ci95[0].toFixed(3)},${t.pr_auc_ci95[1].toFixed(3)}]</span></td>
        <td>${t.roc_auc.toFixed(4)} <span style="color:var(--muted);font-size:11px;">[${t.roc_auc_ci95[0].toFixed(3)},${t.roc_auc_ci95[1].toFixed(3)}]</span></td>
        <td>${t.brier.toFixed(4)}</td>
        <td>${t.ece_10_bins.toFixed(4)}</td>
        <td>${m.frozen_threshold.toFixed(3)}</td>
        <td>${Math.round(u.net_utility_proxy_ntd).toLocaleString()} NT$</td>
      </tr>
    `;
  }).join("");

  const xgb = bench.models.xgboost;
  document.getElementById("kpi-auc").textContent = `${xgb.test.pr_auc.toFixed(3)} / ${xgb.test.roc_auc.toFixed(3)}`;
  document.getElementById("kpi-brier").textContent = `Brier=${xgb.test.brier.toFixed(4)} · ECE=${xgb.test.ece_10_bins.toFixed(4)}`;

  const baseStress = bench.test_stress_scenarios_xgboost[0];
  document.getElementById("kpi-el").textContent = `${Math.round(baseStress.simulated_expected_loss_ntd).toLocaleString()} NT$`;
  document.getElementById("kpi-el-rate").textContent = `${baseStress.el_rate_of_ead_pct.toFixed(2)}% of proxy EAD`;

  // Reliability Diagram
  const traces = [
    { x: [0, 1], y: [0, 1], mode: "lines", name: "Perfect Calibration", line: { dash: "dash", color: "#64748b" } },
  ];
  for (const [k, color] of [["logistic", "#38bdf8"], ["random_forest", "#fbbf24"], ["xgboost", "#34d399"]]) {
    const rc = bench.models[k].reliability_curve;
    traces.push({
      x: rc.map((r) => r.mean_pred_pd),
      y: rc.map((r) => r.observed_default_rate),
      mode: "lines+markers",
      name: k,
      line: { color },
    });
  }
  Plotly.newPlot("reliability-chart", traces, {
    margin: { t: 20, r: 16, b: 36, l: 48 },
    paper_bgcolor: "#141e30", plot_bgcolor: "#0c121e",
    font: { color: "#cbd5e1", size: 11 },
    xaxis: { title: "Mean Predicted PD", range: [0, 1], gridcolor: "#1e2d45" },
    yaxis: { title: "Observed Default Rate", range: [0, 1], gridcolor: "#1e2d45" },
    legend: { orientation: "h", y: 1.15 },
  }, { responsive: true });

  // Validation Tradeoff Curve (XGBoost)
  const vc = xgb.validation_tradeoff_curve || [];
  Plotly.newPlot("tradeoff-chart", [
    { x: vc.map((d) => d.threshold), y: vc.map((d) => d.approval_rate * 100), name: "Approval Rate (%)", type: "scatter", line: { color: "#38bdf8" } },
    { x: vc.map((d) => d.threshold), y: vc.map((d) => d.net_utility_proxy_ntd), name: "Sim Net Utility (NT$)", yaxis: "y2", type: "scatter", line: { color: "#34d399" } },
  ], {
    margin: { t: 20, r: 58, b: 36, l: 48 },
    paper_bgcolor: "#141e30", plot_bgcolor: "#0c121e",
    font: { color: "#cbd5e1", size: 11 },
    xaxis: { title: "PD Cutoff Threshold", gridcolor: "#1e2d45" },
    yaxis: { title: "Approval %", gridcolor: "#1e2d45" },
    yaxis2: { title: "Sim Net Utility (NT$)", overlaying: "y", side: "right" },
    legend: { orientation: "h", y: 1.15 },
  }, { responsive: true });

  renderStressBars(bench.test_stress_scenarios_xgboost);
}

function renderStressBars(scenarios) {
  Plotly.newPlot("stress-chart", [{
    x: scenarios.map((s) => s.scenario_id),
    y: scenarios.map((s) => s.simulated_expected_loss_ntd),
    type: "bar",
    marker: { color: ["#38bdf8", "#fbbf24", "#f87171", "#fb923c"] },
  }], {
    margin: { t: 16, r: 16, b: 36, l: 64 },
    paper_bgcolor: "#141e30", plot_bgcolor: "#0c121e",
    font: { color: "#cbd5e1", size: 11 },
    yaxis: { title: "Simulated EL (NT$)", gridcolor: "#1e2d45" },
  }, { responsive: true });
}

function renderQueue(qData) {
  const tbody = document.getElementById("queue-body");
  tbody.innerHTML = (qData.cases || []).slice(0, 15).map((c) => `
    <tr>
      <td><strong>#${c.borrower_id}</strong><div style="font-size:11px;color:var(--muted);">Limit ${Math.round(c.limit_bal_ntd).toLocaleString()} · Del=${c.max_delinquency_months}m</div></td>
      <td>${(c.calibrated_pd * 100).toFixed(1)}% · ${Math.round(c.expected_loss_proxy_ntd).toLocaleString()} NT$</td>
      <td><span class="badge b-${c.decision}">${c.decision}</span></td>
      <td>
        <button onclick="reviewCase(${c.borrower_id}, 'approved_sim')">Sim Approve</button>
        <button onclick="reviewCase(${c.borrower_id}, 'declined_sim')">Sim Decline</button>
      </td>
    </tr>
  `).join("");
}

window.reviewCase = async (borrowerId, decision) => {
  await api(`/api/queue/${borrowerId}/review`, {
    method: "POST",
    body: JSON.stringify({ decision, reviewer: "analyst-ui", note: `UI ${decision}` }),
  });
  await refreshAll();
};

document.getElementById("btn-run-stress").onclick = async () => {
  const res = await api("/api/stress", {
    method: "POST",
    body: JSON.stringify({
      pd_odds_multiplier: parseFloat(document.getElementById("st-pd").value),
      lgd: parseFloat(document.getElementById("st-lgd").value),
      ead_utilization_shock: parseFloat(document.getElementById("st-ead").value),
      model_name: "xgboost",
    }),
  });
  document.getElementById("stress-result").innerHTML =
    `Stressed EL: <strong>${Math.round(res.stressed.simulated_expected_loss_ntd).toLocaleString()} NT$</strong> ` +
    `(Delta +${Math.round(res.delta_el_ntd).toLocaleString()} NT$, avg PD ${(res.stressed.avg_stressed_pd * 100).toFixed(2)}%)`;
  renderStressBars([res.baseline, res.stressed]);
};

document.getElementById("btn-score").onclick = async () => {
  const limit = parseFloat(document.getElementById("sc-limit").value);
  const pay0 = parseInt(document.getElementById("sc-pay0").value, 10);
  const bill1 = parseFloat(document.getElementById("sc-bill1").value);
  const pamt1 = parseFloat(document.getElementById("sc-pamt1").value);
  const age = parseInt(document.getElementById("sc-age").value, 10);
  const res = await api("/api/score", {
    method: "POST",
    body: JSON.stringify({
      LIMIT_BAL: limit, SEX: 2, EDUCATION: 2, MARRIAGE: 1, AGE: age,
      PAY_0: pay0, PAY_2: 0, PAY_3: 0, PAY_4: 0, PAY_5: 0, PAY_6: 0,
      BILL_AMT1: bill1, BILL_AMT2: bill1 * 0.95, BILL_AMT3: bill1 * 0.9, BILL_AMT4: bill1 * 0.85, BILL_AMT5: bill1 * 0.8, BILL_AMT6: bill1 * 0.75,
      PAY_AMT1: pamt1, PAY_AMT2: pamt1, PAY_AMT3: pamt1, PAY_AMT4: pamt1, PAY_AMT5: pamt1, PAY_AMT6: pamt1,
      model_name: "xgboost",
    }),
  });
  document.getElementById("score-output").innerHTML =
    `<div>Calibrated PD: <strong>${(res.calibrated_pd * 100).toFixed(2)}%</strong> (cutoff ${(res.threshold * 100).toFixed(1)}%) &rarr; <span class="badge b-${res.simulated_decision}">${res.simulated_decision}</span></div>` +
    `<div style="margin-top:6px;">EAD Proxy: ${Math.round(res.ead_proxy_ntd).toLocaleString()} NT$ · Expected Loss Proxy: <strong>${Math.round(res.expected_loss_proxy_ntd).toLocaleString()} NT$</strong></div>` +
    `<div style="margin-top:4px;color:var(--muted);">Drivers: ${res.top_risk_factors.join("; ")}</div>`;
};

async function refreshAll() {
  const [health, ov, bench, queue] = await Promise.all([
    api("/api/health"), api("/api/overview"), api("/api/benchmark"), api("/api/queue"),
  ]);
  document.getElementById("status-pill").textContent = health.model_bundle_ready ? "Mart & Calibrated Bundle Ready" : "Training Required";
  if (ov.reconciliation && ov.reconciliation.raw_row_count) {
    document.getElementById("kpi-rows").textContent = `${ov.reconciliation.raw_row_count.toLocaleString()} borrowers`;
    document.getElementById("kpi-recon").textContent = `Limit diff=${ov.reconciliation.limit_reconciliation_diff} · Prevalence ${(ov.reconciliation.overall_default_prevalence * 100).toFixed(2)}%`;
  }
  document.getElementById("kpi-queue").textContent = `${ov.queue_counts.flagged} flagged / ${ov.queue_counts.total}`;
  renderBench(bench);
  renderQueue(queue);
}

refreshAll().catch((e) => { document.getElementById("status-pill").textContent = "Err: " + e.message; });
