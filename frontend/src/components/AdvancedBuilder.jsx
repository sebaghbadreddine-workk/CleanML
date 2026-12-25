import React, { useMemo } from 'react';
import {
  Play,
  AlertTriangle,
  Copy,
  CheckSquare,
  SlidersHorizontal,
  Layers,
  Filter,
  Cpu,
  Gauge,
} from 'lucide-react';
import FeatureEngineeringBuilder from './FeatureEngineeringBuilder';
import FeatureSelectionPanel from './FeatureSelectionPanel';
import AlgorithmPanel from './AlgorithmPanel';
import TuningPanel from './TuningPanel';

export default function AdvancedBuilder({
  projectId,
  projectDetail,
  columnTypes,
  algorithms,
  experiments,
  draft,
  onChangeDraft,
  isJobActive,
  isStale,
  onLoadExperimentConfig,
  onSubmit,
}) {
  const problemInfo = projectDetail?.problem_info || {};
  const targetCol = projectDetail?.target_col || null;
  const allInputCols = useMemo(
    () => (projectDetail?.columns || []).filter((c) => c !== targetCol),
    [projectDetail, targetCol]
  );

  const selectedAlg = algorithms.find((a) => a.id === draft.algorithm_id) || null;
  const supportedMetrics = problemInfo.supported_metrics || [];

  const updateDraft = (patch) => onChangeDraft({ ...draft, ...patch });

  const handleSelectAlgorithm = (algId) => {
    const nextAlg = algorithms.find((a) => a.id === algId);
    updateDraft({
      algorithm_id: algId,
      hyperparameters: nextAlg ? { ...(nextAlg.default_params || {}) } : {},
    });
  };

  const handleChangeHyperparam = (paramName, value) => {
    updateDraft({
      hyperparameters: {
        ...(draft.hyperparameters || {}),
        [paramName]: value,
      },
    });
  };

  const toggleIncludeFeature = (col) => {
    const cur = draft.included_features ?? allInputCols;
    const next = cur.includes(col) ? cur.filter((c) => c !== col) : [...cur, col];
    updateDraft({ included_features: next });
  };

  const includedSet = useMemo(
    () => new Set(draft.included_features ?? allInputCols),
    [draft.included_features, allInputCols]
  );

  const leakageMap = useMemo(() => {
    const map = {};
    for (const w of projectDetail?.leakage_warnings || []) {
      if (w.feature && (w.code === 'id_feature_included' || w.code === 'suspected_target_leakage')) {
        map[w.feature] = w.message;
      }
    }
    return map;
  }, [projectDetail]);

  const optedInLeakageCols = useMemo(
    () => allInputCols.filter((c) => includedSet.has(c) && Boolean(leakageMap[c])),
    [allInputCols, includedSet, leakageMap]
  );

  const resetToRecommendedFeatures = () => {
    const prepCfg = projectDetail?.user_configs || {};
    const recommended = allInputCols.filter((col) => {
      if (leakageMap[col]) return false;
      const cfg = prepCfg[col] || {};
      const isDropped = cfg.drop === true || cfg.imputation === 'drop_column' || cfg.action_type === 'drop';
      if (isDropped) return cfg.type === 'datetime';
      return true;
    });
    updateDraft({ included_features: recommended.length > 0 ? recommended : allInputCols });
  };

  // Client-side validation before submission
  const validationErrors = useMemo(() => {
    const errs = [];
    if (!problemInfo.is_valid_for_training) {
      errs.push(problemInfo.reason || 'Select a valid target variable before training.');
    }
    if (!selectedAlg) {
      errs.push('Select an algorithm compatible with this problem type.');
    }
    if (includedSet.size === 0) {
      errs.push('Include at least 1 input feature before training.');
    }
    const cv = draft.tuning?.cv_folds;
    if (cv === '' || Number.isNaN(Number(cv)) || Number(cv) < 2 || Number(cv) > 10) {
      errs.push('Cross-validation folds must be an integer between 2 and 10.');
    }
    if (draft.tuning?.method === 'random') {
      const ni = draft.tuning?.n_iter;
      if (ni === '' || Number.isNaN(Number(ni)) || Number(ni) < 1 || Number(ni) > 50) {
        errs.push('Max search candidates must be between 1 and 50.');
      }
    }
    if (draft.smote_enabled) {
      if (problemInfo.problem_type !== 'classification') {
        errs.push('SMOTE is only supported for classification problems.');
      }
      const pct = Math.round(Number(draft.smote_ratio ?? 0.3) * 100);
      if (Number.isNaN(pct) || pct < 1 || pct > 100) {
        errs.push('SMOTE ratio must be between 1% and 100%.');
      }
    }
    if (draft.feature_selection?.mode === 'variance_threshold') {
      const vt = draft.feature_selection.variance_threshold;
      if (Number.isNaN(Number(vt)) || vt < 0 || vt > 10) {
        errs.push('Variance threshold must be between 0 and 10.');
      }
    }
    if (draft.feature_selection?.mode === 'correlation_filter') {
      const ct = draft.feature_selection.correlation_threshold;
      if (Number.isNaN(Number(ct)) || ct < 0.5 || ct > 0.999) {
        errs.push('Correlation threshold must be between 0.5 and 0.999.');
      }
    }
    if (['univariate', 'model_based'].includes(draft.feature_selection?.mode)) {
      const k = draft.feature_selection.k;
      if (k !== null && k !== undefined && k !== '' && (Number.isNaN(Number(k)) || Number(k) < 1)) {
        errs.push('Feature selection k must be at least 1 (or leave blank).');
      }
    }
    if (selectedAlg && draft.tuning?.method === 'none') {
      for (const p of selectedAlg.param_schema || []) {
        const val = draft.hyperparameters?.[p.name];
        if (val === undefined || val === null) continue;
        if (p.type === 'int' || p.type === 'float' || p.type === 'int_or_none') {
          if (val === '' || Number.isNaN(Number(val))) {
            if (p.type !== 'int_or_none') {
              errs.push(`Hyperparameter '${p.label}' requires a valid number.`);
            }
          } else {
            const num = Number(val);
            if (p.min !== undefined && num < p.min) errs.push(`'${p.label}' must be >= ${p.min}.`);
            if (p.max !== undefined && num > p.max) errs.push(`'${p.label}' must be <= ${p.max}.`);
          }
        }
      }
    }
    return errs;
  }, [problemInfo, selectedAlg, includedSet, draft]);

  const handleTrainClick = () => {
    if (validationErrors.length > 0 || isJobActive) return;

    const engEnabled = (draft.engineered_features || []).filter((f) => f.enabled !== false);
    const allExcluded = (draft.included_features ?? allInputCols).length !== allInputCols.length;
    let fsPayload = { ...(draft.feature_selection || { mode: 'keep_all' }) };

    // Keep engineered features included when user manually filtered original features
    if (allExcluded || fsPayload.mode === 'manual') {
      const engOutNames = engEnabled.flatMap((f) =>
        ['date_cyclical_month', 'date_cyclical_dayofweek', 'date_cyclical_hour'].includes(f.operation)
          ? [`${f.name}_sin`, `${f.name}_cos`]
          : [f.name]
      );
      fsPayload.included_features = [...Array.from(includedSet), ...engOutNames];
    } else {
      fsPayload.included_features = null;
    }

    // Build effective preprocessing_config respecting user opt-in / exclusions
    const basePrep = projectDetail?.user_configs || {};
    const effectivePrep = {};
    for (const [col, cfg] of Object.entries(basePrep)) {
      if (col === targetCol) {
        effectivePrep[col] = { ...cfg };
      } else if (includedSet.has(col)) {
        effectivePrep[col] = cfg.type === 'datetime' ? { ...cfg } : { ...cfg, drop: false, action_type: undefined };
      } else {
        effectivePrep[col] = { ...cfg, drop: true };
      }
    }

    onSubmit({
      name: draft.name?.trim() || undefined,
      mode: 'advanced',
      preprocessing_config: effectivePrep,
      engineered_features: engEnabled,
      feature_selection: fsPayload,
      algorithm_id: draft.algorithm_id,
      hyperparameters: draft.hyperparameters || {},
      tuning: {
        method: draft.tuning?.method || 'none',
        n_iter: Number(draft.tuning?.n_iter || 15),
        cv_folds: Number(draft.tuning?.cv_folds || 5),
        random_state: 42,
      },
      primary_metric: draft.primary_metric || problemInfo.recommended_primary_metric,
      include_baseline: Boolean(draft.include_baseline),
      smote_enabled: problemInfo.problem_type === 'classification' ? Boolean(draft.smote_enabled) : false,
      smote_ratio: Number(draft.smote_ratio ?? 0.3),
    });
  };

  return (
    <div className="space-y-4">
      {isStale && (
        <div className="p-3 rounded-2xl bg-amber-50 dark:bg-amber-950/30 border border-amber-300 dark:border-amber-800 text-xs text-amber-900 dark:text-amber-200 flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 shrink-0 text-amber-600" />
          <span>
            Upstream preprocessing was updated. New experiments will use your latest Prepare settings; previous experiments remain immutable snapshots.
          </span>
        </div>
      )}

      {/* Section 1: Experiment Info & Clone */}
      <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-5 shadow-sm space-y-3">
        <div className="flex items-center justify-between gap-2">
          <h3 className="text-sm font-bold text-slate-900 dark:text-white flex items-center gap-2">
            <SlidersHorizontal className="w-4 h-4 text-indigo-500" />
            1. Experiment Setup
          </h3>
          {experiments.length > 0 && (
            <div className="flex items-center gap-2 text-xs">
              <Copy className="w-3.5 h-3.5 text-slate-400" />
              <label htmlFor="clone-exp" className="sr-only">Load previous experiment config</label>
              <select
                id="clone-exp"
                defaultValue=""
                onChange={(e) => {
                  if (e.target.value) {
                    onLoadExperimentConfig(e.target.value);
                    e.target.value = '';
                  }
                }}
                className="px-2.5 py-1.5 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-700 dark:text-slate-200 focus:outline-none focus:ring-2 focus:ring-indigo-500 max-w-[240px]"
              >
                <option value="">Load config from experiment...</option>
                {experiments.map((e) => (
                  <option key={e.experiment_id} value={e.experiment_id}>
                    {e.name}
                  </option>
                ))}
              </select>
            </div>
          )}
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs items-end">
          <div>
            <label htmlFor="exp-name" className="block text-[11px] font-semibold text-slate-600 dark:text-slate-400 mb-1">
              Experiment Name (optional)
            </label>
            <input
              id="exp-name"
              type="text"
              value={draft.name || ''}
              onChange={(e) => updateDraft({ name: e.target.value })}
              placeholder="Auto-named if left blank"
              className="w-full px-3 py-2 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-indigo-500"
            />
          </div>

          <label className="inline-flex items-center gap-2 pb-2 cursor-pointer text-slate-700 dark:text-slate-300">
            <input
              type="checkbox"
              checked={Boolean(draft.include_baseline)}
              onChange={(e) => updateDraft({ include_baseline: e.target.checked })}
              className="rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
            />
            <span>Also run minimal-preprocessing baseline for fair comparison</span>
          </label>
        </div>
      </section>

      {/* Section 2: Features */}
      <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-5 shadow-sm space-y-3">
        <div className="flex items-center justify-between gap-2">
          <h3 className="text-sm font-bold text-slate-900 dark:text-white flex items-center gap-2">
            <CheckSquare className="w-4 h-4 text-indigo-500" />
            2. Input Features ({includedSet.size}/{allInputCols.length} included)
          </h3>
          <div className="flex flex-wrap items-center gap-2 text-[11px]">
            <button
              type="button"
              onClick={resetToRecommendedFeatures}
              className="text-emerald-600 dark:text-emerald-400 hover:underline font-semibold"
            >
              Reset to recommended
            </button>
            <span className="text-slate-300 dark:text-slate-700">|</span>
            <button
              type="button"
              onClick={() => updateDraft({ included_features: [...allInputCols] })}
              className="text-indigo-600 dark:text-indigo-400 hover:underline font-semibold"
            >
              Select all
            </button>
            <span className="text-slate-300 dark:text-slate-700">|</span>
            <span className="text-slate-500 dark:text-slate-400 font-mono">
              Target locked out: {targetCol || 'none'}
            </span>
          </div>
        </div>

        <div className="flex flex-wrap gap-2">
          {allInputCols.map((col) => {
            const active = includedSet.has(col);
            const hasLeakRisk = Boolean(leakageMap[col]);
            return (
              <button
                key={col}
                type="button"
                onClick={() => toggleIncludeFeature(col)}
                title={hasLeakRisk ? leakageMap[col] : undefined}
                className={`px-2.5 py-1 rounded-lg text-[11px] font-mono border transition-colors focus:outline-none focus:ring-2 focus:ring-indigo-500 inline-flex items-center gap-1 ${
                  active && hasLeakRisk
                    ? 'bg-amber-50 dark:bg-amber-950/50 border-amber-400 dark:border-amber-700 text-amber-800 dark:text-amber-200 font-semibold'
                    : active
                    ? 'bg-indigo-50 dark:bg-indigo-950/50 border-indigo-400 dark:border-indigo-700 text-indigo-800 dark:text-indigo-200 font-semibold'
                    : 'bg-slate-100 dark:bg-slate-800/50 border-slate-200 dark:border-slate-700 text-slate-400 line-through'
                }`}
              >
                {hasLeakRisk && <AlertTriangle className="w-3 h-3 text-amber-500 shrink-0" />}
                {col}
              </button>
            );
          })}
        </div>
        {optedInLeakageCols.length > 0 && (
          <div className="p-2.5 rounded-xl bg-amber-50 dark:bg-amber-950/30 border border-amber-300 dark:border-amber-800 text-[11px] text-amber-900 dark:text-amber-200 flex items-start gap-2">
            <AlertTriangle className="w-3.5 h-3.5 text-amber-600 shrink-0 mt-0.5" />
            <span>
              Leakage / ID risk opted back in: <strong className="font-mono">{optedInLeakageCols.join(', ')}</strong>. These columns are excluded by default because they can cause memorization or target leakage.
            </span>
          </div>
        )}
      </section>

      {/* Section 3: Feature Engineering */}
      <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-5 shadow-sm space-y-3">
        <h3 className="text-sm font-bold text-slate-900 dark:text-white flex items-center gap-2">
          <Layers className="w-4 h-4 text-indigo-500" />
          3. Feature Engineering (Structured & Safe)
        </h3>
        <FeatureEngineeringBuilder
          projectId={projectId}
          availableColumns={allInputCols}
          columnTypes={columnTypes}
          targetCol={targetCol}
          features={draft.engineered_features || []}
          onChange={(nextFe) => updateDraft({ engineered_features: nextFe })}
        />
      </section>

      {/* Section 4: Feature Selection */}
      <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-5 shadow-sm space-y-3">
        <h3 className="text-sm font-bold text-slate-900 dark:text-white flex items-center gap-2">
          <Filter className="w-4 h-4 text-indigo-500" />
          4. Feature Selection (Fitted Inside CV Folds)
        </h3>
        <FeatureSelectionPanel
          config={draft.feature_selection || { mode: 'keep_all' }}
          onChange={(nextFs) => updateDraft({ feature_selection: nextFs })}
        />
      </section>

      {/* Section 5: Algorithm & Hyperparameters */}
      <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-5 shadow-sm space-y-3">
        <h3 className="text-sm font-bold text-slate-900 dark:text-white flex items-center gap-2">
          <Cpu className="w-4 h-4 text-indigo-500" />
          5. Algorithm & Hyperparameters
        </h3>
        <AlgorithmPanel
          algorithms={algorithms}
          selectedAlgorithmId={draft.algorithm_id}
          hyperparameters={draft.hyperparameters || {}}
          onSelectAlgorithm={handleSelectAlgorithm}
          onChangeHyperparam={handleChangeHyperparam}
          tuningMethod={draft.tuning?.method || 'none'}
        />
      </section>

      {/* Section 6: Tuning & Evaluation */}
      <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-5 shadow-sm space-y-3">
        <h3 className="text-sm font-bold text-slate-900 dark:text-white flex items-center gap-2">
          <Gauge className="w-4 h-4 text-indigo-500" />
          6. Tuning & Evaluation
        </h3>
        <TuningPanel
          tuning={draft.tuning || { method: 'none', n_iter: 15, cv_folds: 5 }}
          onChangeTuning={(nextTune) => updateDraft({ tuning: nextTune })}
          primaryMetric={draft.primary_metric || problemInfo.recommended_primary_metric || ''}
          supportedMetrics={supportedMetrics}
          onChangeMetric={(m) => updateDraft({ primary_metric: m })}
        />

        {problemInfo.problem_type === 'classification' && (
          <div className="pt-3 border-t border-slate-200 dark:border-slate-800 space-y-2 text-xs">
            <div className="flex flex-wrap items-center gap-4">
              <label className="inline-flex items-center gap-2 cursor-pointer font-semibold text-slate-800 dark:text-slate-200">
                <input
                  id="smote-toggle"
                  type="checkbox"
                  checked={Boolean(draft.smote_enabled)}
                  onChange={(e) => updateDraft({ smote_enabled: e.target.checked })}
                  className="rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
                />
                <span>SMOTE (imbalanced classification)</span>
              </label>

              {draft.smote_enabled && (
                <div className="inline-flex items-center gap-2">
                  <label htmlFor="smote-pct" className="text-[11px] font-semibold text-slate-600 dark:text-slate-400">
                    Minority ratio (%)
                  </label>
                  <input
                    id="smote-pct"
                    type="number"
                    min={1}
                    max={100}
                    step={1}
                    value={Math.round(Number(draft.smote_ratio ?? 0.3) * 100)}
                    onChange={(e) => {
                      const raw = e.target.value;
                      updateDraft({ smote_ratio: raw === '' ? 0 : Number(raw) / 100 });
                    }}
                    className="w-20 px-2.5 py-1 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 focus:outline-none focus:ring-2 focus:ring-indigo-500"
                  />
                </div>
              )}
            </div>
            <p className="text-[11px] text-slate-500 dark:text-slate-400">
              Creates synthetic minority examples in training folds only. 30% = minority becomes 30% of majority.
            </p>
          </div>
        )}
      </section>

      {/* Validation Errors & Submit Bar */}
      {validationErrors.length > 0 && (
        <div className="p-4 rounded-2xl bg-rose-50 dark:bg-rose-950/30 border border-rose-200 dark:border-rose-800 text-xs text-rose-800 dark:text-rose-200 space-y-1">
          <div className="font-bold flex items-center gap-1.5">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            Fix these issues before training:
          </div>
          <ul className="list-disc list-inside space-y-0.5 pl-1">
            {validationErrors.map((err, i) => (
              <li key={i}>{err}</li>
            ))}
          </ul>
        </div>
      )}

      <div className="flex items-center justify-end gap-3 pt-1">
        <button
          type="button"
          onClick={handleTrainClick}
          disabled={validationErrors.length > 0 || isJobActive}
          className="px-6 py-3 rounded-2xl bg-indigo-600 hover:bg-indigo-700 active:scale-95 text-white text-xs font-bold shadow-lg shadow-indigo-600/20 flex items-center gap-2 transition-all disabled:opacity-50 disabled:cursor-not-allowed focus:outline-none focus:ring-2 focus:ring-indigo-500"
        >
          <Play className="w-4 h-4 fill-white" />
          {isJobActive ? 'Training in Progress...' : 'Train Experiment'}
        </button>
      </div>
    </div>
  );
}
