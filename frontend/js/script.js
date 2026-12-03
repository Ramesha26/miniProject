"use strict";

const page = document.body.dataset.page;
const FEATURE_LABELS = {
  age: "Age",
  sex: "Sex code",
  cp: "Chest pain type",
  trestbps: "Resting blood pressure",
  chol: "Serum cholesterol",
  fbs: "Fasting blood sugar flag",
  restecg: "Resting ECG",
  thalach: "Maximum heart rate",
  exang: "Exercise-induced angina",
  oldpeak: "ST depression",
  slope: "ST slope",
  ca: "Major vessels",
  thal: "Thalassemia",
};

class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.status = status;
  }
}

async function csrfHeaders() {
  const response = await fetch("/api/csrf", { credentials: "same-origin" });
  if (!response.ok) throw new ApiError("Could not establish a secure request. Refresh and retry.", response.status);
  const data = await response.json();
  return { "X-CSRFToken": data.csrf_token };
}

async function api(path, options = {}) {
  const method = (options.method || "GET").toUpperCase();
  const headers = new Headers(options.headers || {});
  if (!["GET", "HEAD", "OPTIONS"].includes(method)) {
    Object.entries(await csrfHeaders()).forEach(([key, value]) => headers.set(key, value));
  }
  if (options.body && !(options.body instanceof FormData)) {
    headers.set("Content-Type", "application/json");
  }
  const response = await fetch(path, {
    ...options,
    method,
    headers,
    credentials: "same-origin",
  });
  let data;
  try {
    data = await response.json();
  } catch {
    data = {};
  }
  if (!response.ok) {
    if (response.status === 401 && page !== "login" && page !== "register") {
      window.location.assign("/login");
    }
    throw new ApiError(data.error || "The request could not be completed.", response.status);
  }
  return data;
}

function showMessage(form, message, isError = false) {
  const output = form.querySelector(".form-message");
  if (output) {
    output.textContent = message;
    output.classList.toggle("message-error", isError);
  }
}

function renderPredictionLink(prediction, compact = false) {
  const article = document.createElement("article");
  article.className = "prediction-row";
  const summary = document.createElement("div");
  const title = document.createElement("strong");
  title.textContent = prediction.result.label;
  const details = document.createElement("span");
  details.className = "muted small";
  const date = new Date(prediction.created_at);
  const probability = prediction.result.positive_probability;
  details.textContent = `${Number.isNaN(date.getTime()) ? prediction.created_at : date.toLocaleString()} · ${
    probability === null ? "Probability unavailable" : `${(probability * 100).toFixed(1)}% model score`
  }`;
  summary.append(title, details);
  const actions = document.createElement("div");
  actions.className = "prediction-row-actions";
  const open = document.createElement("a");
  open.className = "text-link";
  open.href = `/result?id=${encodeURIComponent(prediction.id)}`;
  open.textContent = "Open result";
  actions.append(open);
  if (!compact) {
    const explain = document.createElement("a");
    explain.className = "text-link";
    explain.href = `/explain?id=${encodeURIComponent(prediction.id)}`;
    explain.textContent = "Explain";
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "text-button";
    remove.dataset.deletePrediction = prediction.id;
    remove.textContent = "Delete";
    actions.append(explain, remove);
  }
  article.append(summary, actions);
  return article;
}

for (const form of document.querySelectorAll("#register-form, #login-form, #forgot-password-form, #reset-password-form")) {
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!form.reportValidity()) return;
    const button = form.querySelector('button[type="submit"]');
    button.disabled = true;
    showMessage(form, "Please wait…");
    const values = Object.fromEntries(new FormData(form).entries());
    try {
      let endpoint;
      let body;
      if (form.id === "register-form") {
        if (values.password !== values.confirm_password) {
          throw new ApiError("The passwords do not match.", 400);
        }
        endpoint = "/api/register";
        body = { full_name: values.full_name, email: values.email, password: values.password };
      } else if (form.id === "login-form") {
        endpoint = "/api/login";
        body = { email: values.email, password: values.password };
      } else if (form.id === "forgot-password-form") {
        endpoint = "/api/forgot-password";
        body = { email: values.email };
      } else {
        if (values.password !== values.confirm_password) {
          throw new ApiError("The passwords do not match.", 400);
        }
        endpoint = "/api/reset-password";
        body = { token: new URLSearchParams(window.location.search).get("token"), password: values.password };
      }
      const data = await api(endpoint, { method: "POST", body: JSON.stringify(body) });
      if (form.id === "register-form" || form.id === "login-form") {
        window.location.assign("/dashboard");
      } else if (form.id === "reset-password-form") {
        showMessage(form, data.message);
        window.setTimeout(() => window.location.assign("/login"), 1200);
      } else {
        showMessage(form, data.message);
      }
    } catch (error) {
      showMessage(form, error instanceof Error ? error.message : "The request could not be completed.", true);
    } finally {
      button.disabled = false;
    }
  });
}

for (const toggle of document.querySelectorAll("[data-toggle-password]")) {
  toggle.addEventListener("click", () => {
    const input = document.getElementById(toggle.dataset.togglePassword);
    const reveal = input.type === "password";
    input.type = reveal ? "text" : "password";
    toggle.textContent = reveal ? "Hide" : "Show";
    toggle.setAttribute("aria-label", `${reveal ? "Hide" : "Show"} password`);
  });
}

for (const button of document.querySelectorAll("[data-logout]")) {
  button.addEventListener("click", async () => {
    button.disabled = true;
    try {
      await api("/api/logout", { method: "POST", body: "{}" });
      window.location.assign("/");
    } catch (error) {
      button.disabled = false;
      window.alert(error instanceof Error ? error.message : "Could not sign out.");
    }
  });
}

const dashboardHeading = document.querySelector("#welcome-heading");
if (dashboardHeading) {
  api("/api/dashboard")
    .then((data) => {
      dashboardHeading.textContent = `Welcome, ${data.user.full_name}`;
      document.querySelector("#prediction-count").textContent = String(data.total_predictions);
      document.querySelector("#model-status").textContent = data.model_available ? "Ready" : "Needs training";
      const recent = document.querySelector("#recent-predictions");
      recent.replaceChildren();
      if (data.recent_predictions.length) {
        data.recent_predictions.forEach((prediction) => recent.append(renderPredictionLink(prediction, true)));
      } else {
        const empty = document.createElement("p");
        empty.className = "muted";
        empty.textContent = "No predictions saved yet. Start a new prediction to see it here.";
        recent.append(empty);
      }
    })
    .catch((error) => {
      dashboardHeading.textContent = error.message;
    });
}

const predictionForm = document.querySelector("#prediction-form");
if (predictionForm) {
  predictionForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const status = document.querySelector("#prediction-status");
    if (!predictionForm.reportValidity()) {
      showMessage(predictionForm, "Complete all fields using the listed dataset encodings.", true);
      return;
    }
    const submit = predictionForm.querySelector('button[type="submit"]');
    const loading = document.querySelector("#prediction-loading");
    submit.disabled = true;
    loading.hidden = false;
    showMessage(predictionForm, "");
    const values = Object.fromEntries(
      Array.from(new FormData(predictionForm).entries(), ([key, value]) => [key, Number(value)]),
    );
    try {
      const data = await api("/api/predict", { method: "POST", body: JSON.stringify(values) });
      window.location.assign(`/result?id=${encodeURIComponent(data.prediction_id)}`);
    } catch (error) {
      status.textContent = error instanceof Error ? error.message : "Prediction request failed.";
      status.classList.add("message-error");
    } finally {
      submit.disabled = false;
      loading.hidden = true;
    }
  });
}

const resultContent = document.querySelector("#result-content");
if (resultContent) {
  const predictionId = new URLSearchParams(window.location.search).get("id");
  const status = document.querySelector("#result-status");
  if (!predictionId || !/^\d+$/.test(predictionId)) {
    status.textContent = "A valid saved prediction ID is required.";
    status.classList.add("message-error");
  } else {
    api(`/api/history/${encodeURIComponent(predictionId)}`)
      .then((record) => {
        const result = record.result;
        document.querySelector("#result-model").textContent = result.model_name;
        document.querySelector("#result-label").textContent = result.label;
        const score = result.positive_probability;
        document.querySelector("#result-probability").textContent =
          score === null ? "The selected model does not provide a probability score." :
            `Positive-class model score: ${(score * 100).toFixed(1)}% (not clinically calibrated).`;
        document.querySelector("#result-date").textContent = new Date(record.created_at).toLocaleString();
        document.querySelector("#result-date").dateTime = record.created_at;
        const featureList = document.querySelector("#result-features");
        featureList.replaceChildren();
        for (const [feature, value] of Object.entries(record.features)) {
          const term = document.createElement("dt");
          term.textContent = FEATURE_LABELS[feature] || feature;
          const description = document.createElement("dd");
          description.textContent = String(value);
          featureList.append(term, description);
        }
        document.querySelector("#open-explanation").href = `/explain?id=${encodeURIComponent(record.id)}`;
        document.querySelector("#download-report").dataset.predictionId = record.id;
        resultContent.hidden = false;
        status.textContent = "";
      })
      .catch((error) => {
        status.textContent = error.message;
        status.classList.add("message-error");
      });
  }
}

const reportButton = document.querySelector("#download-report");
if (reportButton) {
  reportButton.addEventListener("click", async () => {
    reportButton.disabled = true;
    const status = document.querySelector("#report-status");
    status.textContent = "Preparing your PDF report…";
    try {
      const headers = await csrfHeaders();
      const response = await fetch("/api/report", {
        method: "POST",
        headers: { ...headers, "Content-Type": "application/json" },
        credentials: "same-origin",
        body: JSON.stringify({ prediction_id: Number(reportButton.dataset.predictionId) }),
      });
      if (!response.ok) {
        const data = await response.json();
        throw new ApiError(data.error || "Could not create the PDF report.", response.status);
      }
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = `heartwise-prediction-${reportButton.dataset.predictionId}.pdf`;
      anchor.click();
      URL.revokeObjectURL(url);
      status.textContent = "PDF report downloaded.";
    } catch (error) {
      status.textContent = error instanceof Error ? error.message : "Could not create the PDF report.";
      status.classList.add("message-error");
    } finally {
      reportButton.disabled = false;
    }
  });
}

const historyList = document.querySelector("#history-list");
if (historyList) {
  const status = document.querySelector("#history-status");
  const loadHistory = async () => {
    const data = await api("/api/history");
    historyList.replaceChildren();
    if (data.predictions.length === 0) {
      const empty = document.createElement("p");
      empty.className = "muted";
      empty.textContent = "You do not have saved predictions yet.";
      historyList.append(empty);
      return;
    }
    data.predictions.forEach((prediction) => historyList.append(renderPredictionLink(prediction)));
  };
  historyList.addEventListener("click", async (event) => {
    const button = event.target.closest("[data-delete-prediction]");
    if (!button) return;
    if (!window.confirm("Delete this saved prediction and its explanation?")) return;
    button.disabled = true;
    try {
      await api(`/api/history/${encodeURIComponent(button.dataset.deletePrediction)}`, { method: "DELETE" });
      status.textContent = "Prediction deleted.";
      await loadHistory();
    } catch (error) {
      status.textContent = error instanceof Error ? error.message : "Could not delete prediction.";
      status.classList.add("message-error");
      button.disabled = false;
    }
  });
  loadHistory().catch((error) => {
    status.textContent = error.message;
    status.classList.add("message-error");
  });
}

const explanationContent = document.querySelector("#explanation-content");
if (explanationContent) {
  const predictionId = new URLSearchParams(window.location.search).get("id");
  const status = document.querySelector("#explanation-status");
  if (!predictionId || !/^\d+$/.test(predictionId)) {
    status.textContent = "A valid saved prediction ID is required.";
    status.classList.add("message-error");
  } else {
    api("/api/explain", {
      method: "POST",
      body: JSON.stringify({ prediction_id: Number(predictionId) }),
    })
      .then((data) => {
        const explanation = data.explanation;
        document.querySelector("#explanation-id").textContent = String(data.prediction_id);
        document.querySelector("#explanation-result").textContent = data.result.label;
        document.querySelector("#explanation-base").textContent =
          `Expected value: ${Number(explanation.base_value).toFixed(5)} · explanation in ${explanation.output}.`;
        document.querySelector("#explanation-output").textContent =
          `Contributions are shown in ${explanation.output}. Feature importance is the absolute contribution magnitude for this one prediction.`;
        const top = explanation.contributions.slice(0, 5);
        const list = document.querySelector("#top-features");
        list.replaceChildren();
        top.forEach((item) => {
          const row = document.createElement("li");
          const direction = item.contribution >= 0 ? "toward" : "away from";
          row.textContent = `${FEATURE_LABELS[item.feature] || item.feature} (input ${item.value}) contributed ${item.contribution.toFixed(5)} ${direction} the positive model class.`;
          list.append(row);
        });
        if (typeof Chart === "undefined") {
          throw new Error("Chart.js did not load. Check network access and refresh this page.");
        }
        const display = (feature) => FEATURE_LABELS[feature] || feature;
        new Chart(document.querySelector("#importance-chart"), {
          type: "bar",
          data: {
            labels: explanation.feature_importance.map((item) => display(item.feature)),
            datasets: [{ label: "Absolute SHAP value", data: explanation.feature_importance.map((item) => item.importance), backgroundColor: "#3979a8" }],
          },
          options: { indexAxis: "y", responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } },
        });
        new Chart(document.querySelector("#contribution-chart"), {
          type: "bar",
          data: {
            labels: explanation.contributions.map((item) => display(item.feature)),
            datasets: [{ label: "Signed contribution", data: explanation.contributions.map((item) => item.contribution), backgroundColor: explanation.contributions.map((item) => item.contribution >= 0 ? "#c44f5a" : "#3979a8" ) }],
          },
          options: { indexAxis: "y", responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } },
        });
        explanationContent.hidden = false;
        status.textContent = "";
      })
      .catch((error) => {
        status.textContent = error.message;
        status.classList.add("message-error");
      });
  }
}
