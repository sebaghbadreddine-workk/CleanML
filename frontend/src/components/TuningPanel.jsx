import React from 'react';

export default function TuningPanel({
  tuning,
  onChangeTuning,
  primaryMetric,
  supportedMetrics,
  onChangeMetric,
}) {
  const update = (patch) => onChangeTuning({ ...tuning, ...patch });

  return (
    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
      <div>
        <label htmlFor="tune-method" className="block text-[11px] font-semibold text-slate-600 dark:text-slate-400 mb-1">
          Hyperparameter Search
        </label>
        <select
          id="tune-method"
          value={tuning.method}
          onChange={(e) => update({ method: e.target.value })}
          className="w-full px-2.5 py-2 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 focus:outline-none focus:ring-2 focus:ring-indigo-500"
        >
          <option value="none">No tuning (use manual params)</option>
          <option value="grid">Grid Search (small explicit space)</option>
          <option value="random">Randomized Search (bounded budget)</option>
        </select>
      </div>

      <div>
        <label htmlFor="tune-iter" className="block text-[11px] font-semibold text-slate-600 dark:text-slate-400 mb-1">
          Max Search Candidates (1–50)
        </label>
        <input
          id="tune-iter"
          type="number"
          min={1}
          max={50}
          disabled={tuning.method !== 'random'}
          value={tuning.n_iter}
          onChange={(e) => update({ n_iter: e.target.value === '' ? '' : Number(e.target.value) })}
          className="w-full px-2.5 py-2 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 disabled:opacity-50 focus:outline-none focus:ring-2 focus:ring-indigo-500"
        />
      </div>

      <div>
        <label htmlFor="tune-cv" className="block text-[11px] font-semibold text-slate-600 dark:text-slate-400 mb-1">
          Cross-Validation Folds (2–10)
        </label>
        <input
          id="tune-cv"
          type="number"
          min={2}
          max={10}
          value={tuning.cv_folds}
          onChange={(e) => update({ cv_folds: e.target.value === '' ? '' : Number(e.target.value) })}
          className="w-full px-2.5 py-2 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 focus:outline-none focus:ring-2 focus:ring-indigo-500"
        />
      </div>

      <div>
        <label htmlFor="eval-metric" className="block text-[11px] font-semibold text-slate-600 dark:text-slate-400 mb-1">
          Primary Metric (CV Ranking)
        </label>
        <select
          id="eval-metric"
          value={primaryMetric}
          onChange={(e) => onChangeMetric(e.target.value)}
          className="w-full px-2.5 py-2 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 focus:outline-none focus:ring-2 focus:ring-indigo-500"
        >
          {(supportedMetrics || []).map((m) => (
            <option key={m.id} value={m.id}>
              {m.label} {m.higher_is_better ? '↑' : '↓'}
            </option>
          ))}
        </select>
      </div>
    </div>
  );
}
