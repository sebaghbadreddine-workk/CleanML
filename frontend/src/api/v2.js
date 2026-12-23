/**
 * v2.js - Focused API client for CleanML V2 endpoints.
 * Extracts structured backend error messages ({ error: { code, message, details } }).
 */

async function requestJson(url, options = {}) {
  const res = await fetch(url, {
    headers: {
      'Content-Type': 'application/json',
      ...(options.headers || {}),
    },
    ...options,
  });

  let data = null;
  try {
    data = await res.json();
  } catch {
    data = null;
  }

  if (!res.ok) {
    const errPayload = data?.error;
    const message =
      errPayload?.message ||
      data?.detail ||
      `Request failed with status ${res.status}`;
    const err = new Error(message);
    err.code = errPayload?.code || `HTTP_${res.status}`;
    err.details = errPayload?.details || {};
    err.status = res.status;
    throw err;
  }

  return data;
}

export function getProject(projectId) {
  return requestJson(`/api/v2/projects/${encodeURIComponent(projectId)}`);
}

export function getAlgorithms(problemType) {
  const qs = problemType ? `?problem_type=${encodeURIComponent(problemType)}` : '';
  return requestJson(`/api/v2/algorithms${qs}`);
}

export function getGuidedPlan(projectId) {
  return requestJson(`/api/v2/projects/${encodeURIComponent(projectId)}/guided-plan`);
}

export function startGuidedTrain(projectId) {
  return requestJson(`/api/v2/projects/${encodeURIComponent(projectId)}/guided-train`, {
    method: 'POST',
    body: JSON.stringify({ async_job: true }),
  });
}

export function previewFeatureEngineering(projectId, spec) {
  return requestJson(`/api/v2/projects/${encodeURIComponent(projectId)}/feature-engineering/preview`, {
    method: 'POST',
    body: JSON.stringify({
      name: spec.name,
      operation: spec.operation,
      source_columns: spec.source_columns,
      params: spec.params || {},
    }),
  });
}

export function startExperiment(projectId, payload) {
  return requestJson(`/api/v2/projects/${encodeURIComponent(projectId)}/experiments`, {
    method: 'POST',
    body: JSON.stringify({ ...payload, async_job: true }),
  });
}

export function getJobStatus(jobId) {
  return requestJson(`/api/v2/jobs/${encodeURIComponent(jobId)}`);
}

export function listExperiments(projectId) {
  return requestJson(`/api/v2/projects/${encodeURIComponent(projectId)}/experiments`);
}

export function duplicateExperimentConfig(projectId, experimentId) {
  return requestJson(
    `/api/v2/projects/${encodeURIComponent(projectId)}/experiments/${encodeURIComponent(experimentId)}/duplicate-config`,
    { method: 'POST' }
  );
}
