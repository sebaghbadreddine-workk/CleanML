import React from 'react';
import {
  Sparkles,
  Play,
  RefreshCw,
  CheckCircle2,
  AlertTriangle,
  Clock,
  Cpu,
  Layers,
  Filter,
  Target,
  ShieldCheck,
} from 'lucide-react';

export default function GuidedPlanCard({
  plan,
  isLoading,
  error,
  isJobActive,
  isStale,
  onRefresh,
  onTrain,
}) {
  if (isLoading) {
    return (
      <div className="bg-white dark:bg-slate-900 border border-indigo-200 dark:border-indigo-900/50 rounded-2xl p-8 flex items-center justify-center gap-3 text-sm text-slate-500 dark:text-slate-400">
        <RefreshCw className="w-4 h-4 animate-spin text-indigo-500" />
        Loading recommended training plan...
      </div>
    );
  }

  if (error) {
    return (
      <div className="bg-rose-50 dark:bg-rose-950/30 border border-rose-200 dark:border-rose-800 rounded-2xl p-5 space-y-3">
        <div className="flex items-start gap-2.5 text-rose-800 dark:text-rose-200 text-xs">
          <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
          <div>
            <p className="font-bold">Could not load Guided plan</p>
            <p className="mt-0.5">{error}</p>
          </div>
        </div>
        <button
          type="button"
          onClick={onRefresh}
          className="px-3.5 py-1.5 rounded-xl bg-rose-600 hover:bg-rose-700 text-white text-xs font-semibold focus:outline-none focus:ring-2 focus:ring-rose-500"
        >
          Retry
        </button>
      </div>
    );
  }

  if (!plan) {
    return (
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-8 text-center text-xs text-slate-500 dark:text-slate-400">
        Upload or select a dataset to generate a Guided training plan.
      </div>
    );
  }

  if (!plan.can_train) {
    return (
      <div className="bg-amber-50 dark:bg-amber-950/30 border border-amber-300 dark:border-amber-800 rounded-2xl p-5 flex items-start gap-3 text-amber-900 dark:text-amber-200 text-xs">
        <AlertTriangle className="w-5 h-5 shrink-0 mt-0.5 text-amber-600 dark:text-amber-400" />
        <div>
          <p className="font-bold text-sm">Supervised training is disabled</p>
          <p className="mt-1">{plan.reason || 'Select a valid target variable before training models.'}</p>
        </div>
      </div>
    );
  }

  const pInfo = plan.problem_info || {};
  const feRecs = plan.recommended_feature_engineering || [];
  const candidates = plan.candidates || [];

  return (
    <div className="space-y-4">
      {isStale && (
        <div className="p-3.5 rounded-2xl bg-amber-50 dark:bg-amber-950/30 border border-amber-300 dark:border-amber-800 text-xs text-amber-900 dark:text-amber-200 flex items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 shrink-0 text-amber-600" />
            <span>
              Upstream preprocessing changed. Refresh the plan to reflect your latest Prepare settings.
            </span>
          </div>
          <button
            type="button"
            onClick={onRefresh}
            className="px-3 py-1 rounded-lg bg-amber-600 hover:bg-amber-700 text-white font-semibold shrink-0 focus:outline-none focus:ring-2 focus:ring-amber-500"
          >
            Refresh plan
          </button>
        </div>
      )}

      <div className="bg-white dark:bg-slate-900 border border-indigo-200 dark:border-indigo-900/60 rounded-2xl p-5 shadow-sm space-y-5">
        <div className="flex flex-col md:flex-row md:items-start justify-between gap-4">
          <div className="space-y-1.5">
            <div className="flex items-center gap-2">
              <span className="p-2 rounded-xl bg-indigo-100 dark:bg-indigo-950/70 text-indigo-600 dark:text-indigo-400">
                <Sparkles className="w-4 h-4" />
              </span>
              <h3 className="text-base font-bold text-slate-900 dark:text-white">
                Recommended Training Plan
              </h3>
              <span className="text-[11px] font-mono px-2 py-0.5 rounded-full bg-indigo-50 dark:bg-indigo-950/60 text-indigo-700 dark:text-indigo-300 border border-indigo-200 dark:border-indigo-800 capitalize">
                {pInfo.problem_type}
              </span>
            </div>
            <p className="text-xs text-slate-600 dark:text-slate-400 leading-relaxed max-w-2xl">
              {plan.plain_language_summary}
            </p>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={onRefresh}
              disabled={isJobActive}
              className="px-3 py-2.5 rounded-xl border border-slate-300 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800 text-xs font-semibold text-slate-700 dark:text-slate-300 flex items-center gap-1.5 disabled:opacity-50 focus:outline-none focus:ring-2 focus:ring-indigo-500"
              aria-label="Refresh guided plan"
            >
              <RefreshCw className="w-3.5 h-3.5" />
              Refresh
            </button>
            <button
              type="button"
              onClick={onTrain}
              disabled={isJobActive}
              className="px-5 py-2.5 rounded-xl bg-indigo-600 hover:bg-indigo-700 active:scale-95 text-white text-xs font-bold shadow-md shadow-indigo-600/20 flex items-center gap-2 transition-all disabled:opacity-50 disabled:cursor-not-allowed focus:outline-none focus:ring-2 focus:ring-indigo-500"
            >
              <Play className="w-4 h-4 fill-white" />
              {isJobActive ? 'Training in Progress...' : 'Train & Compare Candidates'}
            </button>
          </div>
        </div>

        {/* Key Plan Summary Cards */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
          <div className="p-3 rounded-xl bg-slate-50 dark:bg-slate-800/50 border border-slate-200 dark:border-slate-800 space-y-1">
            <div className="text-[10px] font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400 flex items-center gap-1">
              <Target className="w-3.5 h-3.5 text-indigo-500" />
              Primary Metric
            </div>
            <div className="font-mono font-bold text-slate-900 dark:text-white uppercase">
              {plan.primary_metric}
            </div>
            <p className="text-[11px] text-slate-500 dark:text-slate-400 leading-snug">
              {plan.primary_metric_reason}
            </p>
          </div>

          <div className="p-3 rounded-xl bg-slate-50 dark:bg-slate-800/50 border border-slate-200 dark:border-slate-800 space-y-1">
            <div className="text-[10px] font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400 flex items-center gap-1">
              <Filter className="w-3.5 h-3.5 text-indigo-500" />
              Feature Selection
            </div>
            <div className="font-mono font-bold text-slate-900 dark:text-white">
              {plan.recommended_feature_selection?.mode || 'keep_all'}
            </div>
            <p className="text-[11px] text-slate-500 dark:text-slate-400 leading-snug">
              {plan.feature_selection_reason}
            </p>
          </div>

          <div className="p-3 rounded-xl bg-slate-50 dark:bg-slate-800/50 border border-slate-200 dark:border-slate-800 space-y-1">
            <div className="text-[10px] font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400 flex items-center gap-1">
              <Clock className="w-3.5 h-3.5 text-indigo-500" />
              Expected Effort
            </div>
            <div className="font-bold text-slate-900 dark:text-white">
              {plan.expected_effort}
            </div>
            <p className="text-[11px] text-slate-500 dark:text-slate-400 leading-snug">
              {plan.tuning_level}
            </p>
          </div>

          <div className="p-3 rounded-xl bg-slate-50 dark:bg-slate-800/50 border border-slate-200 dark:border-slate-800 space-y-1">
            <div className="text-[10px] font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400 flex items-center gap-1">
              <ShieldCheck className="w-3.5 h-3.5 text-emerald-500" />
              Validation Policy
            </div>
            <div className="font-bold text-slate-900 dark:text-white">
              Train-only CV
            </div>
            <p className="text-[11px] text-slate-500 dark:text-slate-400 leading-snug">
              {plan.includes_raw_baseline
                ? 'Includes minimal-preprocessing baseline for fair comparison.'
                : 'Uses 80% Train partition only.'}
            </p>
          </div>
        </div>

        {/* Candidate Algorithms */}
        <div className="space-y-2">
          <h4 className="text-xs font-bold text-slate-800 dark:text-slate-200 flex items-center gap-1.5">
            <Cpu className="w-3.5 h-3.5 text-indigo-500" />
            Candidate Algorithms ({candidates.length}{plan.includes_raw_baseline ? ' + 1 baseline' : ''})
          </h4>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-2.5">
            {candidates.map((c) => (
              <div
                key={c.algorithm_id}
                className="p-3 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/70 space-y-1"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-bold text-slate-900 dark:text-white">
                    {c.display_name}
                  </span>
                  <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-400">
                    {c.tuning?.method || 'none'}
                  </span>
                </div>
                <p className="text-[11px] text-slate-500 dark:text-slate-400 leading-snug">{c.why}</p>
              </div>
            ))}
          </div>
        </div>

        {/* Recommended Feature Engineering */}
        <div className="space-y-2">
          <h4 className="text-xs font-bold text-slate-800 dark:text-slate-200 flex items-center gap-1.5">
            <Layers className="w-3.5 h-3.5 text-indigo-500" />
            Recommended Feature Engineering ({feRecs.length})
          </h4>
          {feRecs.length === 0 ? (
            <p className="text-[11px] text-slate-500 dark:text-slate-400 flex items-center gap-1.5">
              <CheckCircle2 className="w-3.5 h-3.5 text-emerald-500" />
              No extra engineered features needed automatically for this dataset.
            </p>
          ) : (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
              {feRecs.map((fe) => (
                <div
                  key={fe.name}
                  className="p-2.5 rounded-xl bg-indigo-50/40 dark:bg-indigo-950/20 border border-indigo-100 dark:border-indigo-900/40 text-[11px] flex items-start justify-between gap-2"
                >
                  <div>
                    <span className="font-mono font-bold text-indigo-800 dark:text-indigo-300">
                      {fe.name}
                    </span>{' '}
                    <span className="text-slate-500 dark:text-slate-400">
                      ({fe.operation} on {fe.source_columns.join(', ')})
                    </span>
                    {fe.reason && (
                      <p className="text-slate-600 dark:text-slate-400 mt-0.5">{fe.reason}</p>
                    )}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
