import React from 'react';

const MODES = [
  { id: 'keep_all', label: 'Keep all prepared features', help: 'Passes all active original and engineered features to the model.' },
  { id: 'manual', label: 'Manual selection only', help: 'Uses only the features checked in the Features section.' },
  { id: 'variance_threshold', label: 'Variance threshold', help: 'Removes near-constant features fitted on Train.' },
  { id: 'correlation_filter', label: 'Correlation filter', help: 'Drops one column from highly correlated numeric pairs fitted on Train.' },
  { id: 'univariate', label: 'Univariate (SelectKBest)', help: 'Ranks features by Mutual Information or F-test inside each CV fold.' },
  { id: 'model_based', label: 'Model-based selection', help: 'Selects top features using a Random Forest fitted inside each CV fold.' },
];

export default function FeatureSelectionPanel({ config, onChange }) {
  const mode = config.mode || 'keep_all';
  const activeMeta = MODES.find((m) => m.id === mode) || MODES[0];

  const update = (patch) => onChange({ ...config, ...patch });

  return (
    <div className="space-y-3 text-xs">
      <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
        <div>
          <label htmlFor="fs-mode" className="block text-[11px] font-semibold text-slate-600 dark:text-slate-400 mb-1">
            Selection Method
          </label>
          <select
            id="fs-mode"
            value={mode}
            onChange={(e) => update({ mode: e.target.value })}
            className="w-full px-3 py-2 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-indigo-500"
          >
            {MODES.map((m) => (
              <option key={m.id} value={m.id}>
                {m.label}
              </option>
            ))}
          </select>
          <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-1">{activeMeta.help}</p>
        </div>

        {mode === 'variance_threshold' && (
          <div>
            <label htmlFor="fs-var" className="block text-[11px] font-semibold text-slate-600 dark:text-slate-400 mb-1">
              Variance Threshold (0.0 – 10.0)
            </label>
            <input
              id="fs-var"
              type="number"
              step="0.01"
              min="0"
              max="10"
              value={config.variance_threshold ?? 0.01}
              onChange={(e) => update({ variance_threshold: e.target.value === '' ? 0 : Number(e.target.value) })}
              className="w-full px-3 py-2 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 focus:outline-none focus:ring-2 focus:ring-indigo-500"
            />
          </div>
        )}

        {mode === 'correlation_filter' && (
          <div>
            <label htmlFor="fs-corr" className="block text-[11px] font-semibold text-slate-600 dark:text-slate-400 mb-1">
              Correlation Threshold (0.50 – 0.999)
            </label>
            <input
              id="fs-corr"
              type="number"
              step="0.01"
              min="0.5"
              max="0.999"
              value={config.correlation_threshold ?? 0.9}
              onChange={(e) => update({ correlation_threshold: e.target.value === '' ? 0.9 : Number(e.target.value) })}
              className="w-full px-3 py-2 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 focus:outline-none focus:ring-2 focus:ring-indigo-500"
            />
          </div>
        )}

        {mode === 'univariate' && (
          <>
            <div>
              <label htmlFor="fs-score" className="block text-[11px] font-semibold text-slate-600 dark:text-slate-400 mb-1">
                Scoring Function
              </label>
              <select
                id="fs-score"
                value={config.univariate_score_func || 'mutual_info'}
                onChange={(e) => update({ univariate_score_func: e.target.value })}
                className="w-full px-3 py-2 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 focus:outline-none focus:ring-2 focus:ring-indigo-500"
              >
                <option value="mutual_info">Mutual Information</option>
                <option value="f_test">ANOVA F-test / F-regression</option>
              </select>
            </div>
            <div>
              <label htmlFor="fs-k" className="block text-[11px] font-semibold text-slate-600 dark:text-slate-400 mb-1">
                Top k Features (optional)
              </label>
              <input
                id="fs-k"
                type="number"
                min="1"
                placeholder="Auto (up to 10)"
                value={config.k ?? ''}
                onChange={(e) => update({ k: e.target.value === '' ? null : Number(e.target.value) })}
                className="w-full px-3 py-2 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 focus:outline-none focus:ring-2 focus:ring-indigo-500"
              />
            </div>
          </>
        )}

        {mode === 'model_based' && (
          <>
            <div>
              <label htmlFor="fs-model-thresh" className="block text-[11px] font-semibold text-slate-600 dark:text-slate-400 mb-1">
                Importance Threshold
              </label>
              <select
                id="fs-model-thresh"
                value={config.model_threshold || 'median'}
                onChange={(e) => update({ model_threshold: e.target.value })}
                className="w-full px-3 py-2 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 focus:outline-none focus:ring-2 focus:ring-indigo-500"
              >
                <option value="median">Median importance</option>
                <option value="mean">Mean importance</option>
                <option value="0.5*mean">0.5 × Mean importance</option>
              </select>
            </div>
            <div>
              <label htmlFor="fs-model-k" className="block text-[11px] font-semibold text-slate-600 dark:text-slate-400 mb-1">
                Max Features k (optional)
              </label>
              <input
                id="fs-model-k"
                type="number"
                min="1"
                placeholder="No cap"
                value={config.k ?? ''}
                onChange={(e) => update({ k: e.target.value === '' ? null : Number(e.target.value) })}
                className="w-full px-3 py-2 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 focus:outline-none focus:ring-2 focus:ring-indigo-500"
              />
            </div>
          </>
        )}
      </div>
    </div>
  );
}
