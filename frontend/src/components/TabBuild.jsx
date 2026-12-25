import React, { useState, useEffect, useRef, useCallback } from 'react';
import {
  Hammer,
  Sparkles,
  SlidersHorizontal,
  AlertTriangle,
  CheckCircle2,
  Loader2,
  Clock,
  FlaskConical,
  Copy,
} from 'lucide-react';
import { toast } from 'sonner';
import {
  getProject,
  getAlgorithms,
  getGuidedPlan,
  startGuidedTrain,
  startExperiment,
  getJobStatus,
  listExperiments,
  duplicateExperimentConfig,
} from '../api/v2';
import GuidedPlanCard from './GuidedPlanCard';
import AdvancedBuilder from './AdvancedBuilder';

const TERMINAL_STATUSES = new Set(['completed', 'failed', 'cancelled']);

function getLeakageFlaggedFeatures(projectDetail) {
  const flagged = new Set();
  for (const w of projectDetail?.leakage_warnings || []) {
    if (w.feature && (w.code === 'id_feature_included' || w.code === 'suspected_target_leakage')) {
      flagged.add(w.feature);
    }
  }
  return flagged;
}

function getRecommendedIncludedColumns(projectDetail, prepOverride = null) {
  const targetCol = projectDetail?.target_col;
  const allCols = (projectDetail?.columns || []).filter((c) => c !== targetCol);
  const prepCfg = prepOverride || projectDetail?.user_configs || {};
  const flagged = getLeakageFlaggedFeatures(projectDetail);

  const recommended = allCols.filter((col) => {
    if (flagged.has(col)) return false;
    const cfg = prepCfg[col] || {};
    const isDropped = cfg.drop === true || cfg.imputation === 'drop_column' || cfg.action_type === 'drop';
    if (isDropped) {
      // Keep raw datetime columns visible so date/time FE specs stay selectable;
      // raw unparsed datetime strings are still excluded automatically from estimator inputs.
      return cfg.type === 'datetime';
    }
    return true;
  });

  return recommended.length > 0 ? recommended : allCols;
}

function makeDefaultDraft(projectDetail, algorithms) {
  const pInfo = projectDetail?.problem_info || {};
  const includedCols = getRecommendedIncludedColumns(projectDetail);
  const firstAlg = algorithms[0] || null;
  return {
    name: '',
    include_baseline: false,
    included_features: includedCols,
    engineered_features: [],
    feature_selection: {
      mode: 'keep_all',
      variance_threshold: 0.01,
      correlation_threshold: 0.9,
      univariate_score_func: 'mutual_info',
      k: null,
      model_threshold: 'median',
    },
    algorithm_id: firstAlg?.id || '',
    hyperparameters: firstAlg ? { ...(firstAlg.default_params || {}) } : {},
    tuning: {
      method: 'none',
      n_iter: 15,
      cv_folds: 5,
    },
    primary_metric: pInfo.recommended_primary_metric || '',
    smote_enabled: false,
    smote_ratio: 0.3,
  };
}

export default function TabBuild({
  sessionData,
  prepVersion = 0,
  buildMode,
  onChangeBuildMode,
  advancedDraft,
  onChangeAdvancedDraft,
}) {
  const projectId = sessionData?.project_id || sessionData?.session_id || null;

  const [projectDetail, setProjectDetail] = useState(null);
  const [columnTypes, setColumnTypes] = useState({});
  const [algorithms, setAlgorithms] = useState([]);
  const [guidedPlan, setGuidedPlan] = useState(null);
  const [experiments, setExperiments] = useState([]);
  const [isLoadingMeta, setIsLoadingMeta] = useState(false);
  const [metaError, setMetaError] = useState('');
  const [planLoading, setPlanLoading] = useState(false);
  const [planError, setPlanError] = useState('');
  const [syncedPrepVersion, setSyncedPrepVersion] = useState(prepVersion);

  const [activeJob, setActiveJob] = useState(null);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const pollTimerRef = useRef(null);
  const isMountedRef = useRef(true);

  const stopPolling = useCallback(() => {
    if (pollTimerRef.current) {
      clearTimeout(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  }, []);

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
      stopPolling();
    };
  }, [stopPolling]);

  const refreshExperiments = useCallback(async (pid) => {
    if (!pid) return;
    try {
      const res = await listExperiments(pid);
      if (isMountedRef.current) setExperiments(res.experiments || []);
    } catch {
      // Non-blocking refresh
    }
  }, []);

  const fetchGuidedPlan = useCallback(async (pid) => {
    if (!pid) return;
    setPlanLoading(true);
    setPlanError('');
    try {
      const plan = await getGuidedPlan(pid);
      if (isMountedRef.current) {
        setGuidedPlan(plan);
        setSyncedPrepVersion(prepVersion);
      }
    } catch (err) {
      if (isMountedRef.current) setPlanError(err.message);
    } finally {
      if (isMountedRef.current) setPlanLoading(false);
    }
  }, [prepVersion]);

  // Load project detail, compatible algorithms, guided plan, and existing experiments
  useEffect(() => {
    if (!projectId) {
      setProjectDetail(null);
      setGuidedPlan(null);
      setAlgorithms([]);
      setExperiments([]);
      return;
    }

    let cancelled = false;
    const loadAll = async () => {
      setIsLoadingMeta(true);
      setMetaError('');
      try {
        const [proj, edaRes, expRes] = await Promise.all([
          getProject(projectId),
          fetch(`/api/session/${encodeURIComponent(projectId)}/eda`).then((r) => (r.ok ? r.json() : null)),
          listExperiments(projectId).catch(() => ({ experiments: [] })),
        ]);
        if (cancelled) return;

        setProjectDetail(proj);
        setColumnTypes(edaRes?.column_types || {});
        setExperiments(expRes.experiments || []);

        const pType = proj?.problem_info?.problem_type;
        let algList = [];
        if (pType === 'classification' || pType === 'regression') {
          const algRes = await getAlgorithms(pType);
          algList = algRes.algorithms || [];
        }
        if (cancelled) return;
        setAlgorithms(algList);

        // Initialize draft only if empty or belongs to a different project
        if (!advancedDraft || advancedDraft._projectId !== projectId) {
          onChangeAdvancedDraft({ ...makeDefaultDraft(proj, algList), _projectId: projectId });
        }

        const plan = await getGuidedPlan(projectId);
        if (!cancelled) {
          setGuidedPlan(plan);
          setSyncedPrepVersion(prepVersion);
        }
      } catch (err) {
        if (!cancelled) setMetaError(err.message);
      } finally {
        if (!cancelled) setIsLoadingMeta(false);
      }
    };

    loadAll();
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [projectId]);

  const pollJob = useCallback(
    async (jobId) => {
      if (!isMountedRef.current) return;
      try {
        const data = await getJobStatus(jobId);
        const job = data.job;
        if (!isMountedRef.current) return;
        setActiveJob(job);

        if (TERMINAL_STATUSES.has(job.status)) {
          stopPolling();
          if (job.status === 'completed') {
            toast.success(
              `Training completed (${job.experiment_ids?.length || 0} experiment${(job.experiment_ids?.length || 0) === 1 ? '' : 's'} created).`
            );
            await refreshExperiments(projectId);
          } else if (job.status === 'failed') {
            toast.error(job.error || 'Training job failed.');
          } else {
            toast.info(`Training job ended with status: ${job.status}.`);
          }
          return;
        }

        pollTimerRef.current = setTimeout(() => pollJob(jobId), 800);
      } catch (err) {
        if (!isMountedRef.current) return;
        stopPolling();
        setActiveJob((prev) => (prev ? { ...prev, status: 'failed', error: err.message } : null));
        toast.error(`Failed polling job status: ${err.message}`);
      }
    },
    [projectId, refreshExperiments, stopPolling]
  );

  const isJobActive =
    isSubmitting || (activeJob !== null && !TERMINAL_STATUSES.has(activeJob.status));
  const isStale = prepVersion > syncedPrepVersion;

  const handleGuidedTrain = async () => {
    if (!projectId || isJobActive) return;
    setIsSubmitting(true);
    stopPolling();
    try {
      const res = await startGuidedTrain(projectId);
      setActiveJob(res.job);
      toast.info('Guided training started...');
      pollJob(res.job.job_id);
    } catch (err) {
      toast.error(err.message);
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleAdvancedTrain = async (payload) => {
    if (!projectId || isJobActive) return;
    setIsSubmitting(true);
    stopPolling();
    try {
      const res = await startExperiment(projectId, payload);
      setActiveJob(res.job);
      toast.info('Experiment training started...');
      pollJob(res.job.job_id);
    } catch (err) {
      toast.error(err.message);
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleLoadExperimentConfig = async (experimentId) => {
    if (!projectId || !experimentId) return;
    try {
      const res = await duplicateExperimentConfig(projectId, experimentId);
      const cfg = res.config;
      const targetCol = projectDetail?.target_col;
      const allCols = (projectDetail?.columns || []).filter((c) => c !== targetCol);
      const incFromFs = cfg.feature_selection?.included_features;
      const prepCfg = cfg.preprocessing_config || projectDetail?.user_configs || {};

      let nextIncluded;
      if (Array.isArray(incFromFs) && incFromFs.length > 0) {
        // Respect the exact source experiment's explicit included_features list
        nextIncluded = allCols.filter((c) => incFromFs.includes(c));
      } else {
        // Preserve drops from the source experiment's preprocessing snapshot & leakage exclusions
        nextIncluded = allCols.filter((c) => {
          const cCfg = prepCfg[c] || {};
          if (cCfg.type === 'id_column') return false;
          const isDropped = cCfg.drop === true || cCfg.imputation === 'drop_column' || cCfg.action_type === 'drop';
          if (isDropped) return cCfg.type === 'datetime';
          return true;
        });
      }

      onChangeAdvancedDraft({
        _projectId: projectId,
        name: cfg.name || '',
        include_baseline: false,
        included_features: nextIncluded.length > 0 ? nextIncluded : getRecommendedIncludedColumns(projectDetail, prepCfg),
        engineered_features: cfg.engineered_features || [],
        feature_selection: {
          mode: cfg.feature_selection?.mode || 'keep_all',
          variance_threshold: cfg.feature_selection?.variance_threshold ?? 0.01,
          correlation_threshold: cfg.feature_selection?.correlation_threshold ?? 0.9,
          univariate_score_func: cfg.feature_selection?.univariate_score_func || 'mutual_info',
          k: cfg.feature_selection?.k ?? null,
          model_threshold: cfg.feature_selection?.model_threshold || 'median',
        },
        algorithm_id: cfg.algorithm_id,
        hyperparameters: cfg.hyperparameters || {},
        tuning: {
          method: cfg.tuning?.method || 'none',
          n_iter: cfg.tuning?.n_iter ?? 15,
          cv_folds: cfg.tuning?.cv_folds ?? 5,
        },
        primary_metric: cfg.primary_metric || projectDetail?.problem_info?.recommended_primary_metric || '',
        smote_enabled: Boolean(cfg.smote_enabled),
        smote_ratio: cfg.smote_ratio ?? 0.3,
      });
      onChangeBuildMode('advanced');
      toast.success('Loaded experiment configuration into Advanced Mode.');
    } catch (err) {
      toast.error(err.message);
    }
  };

  if (!projectId) {
    return (
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-12 text-center text-sm text-slate-500 dark:text-slate-400">
        Upload or select a dataset first to open the Build workspace.
      </div>
    );
  }

  if (isLoadingMeta && !projectDetail) {
    return (
      <div className="flex items-center justify-center p-12 text-sm text-slate-500 dark:text-slate-400 gap-3">
        <Loader2 className="w-5 h-5 animate-spin text-indigo-500" />
        Loading Build workspace...
      </div>
    );
  }

  if (metaError && !projectDetail) {
    return (
      <div className="p-5 rounded-2xl bg-rose-50 dark:bg-rose-950/30 border border-rose-200 dark:border-rose-800 text-xs text-rose-800 dark:text-rose-200 flex items-center gap-2.5">
        <AlertTriangle className="w-4 h-4 shrink-0" />
        <span>Failed to load project metadata: {metaError}</span>
      </div>
    );
  }

  const leakageWarnings = projectDetail?.leakage_warnings || [];

  return (
    <div className="space-y-5 animate-in fade-in duration-300">
      {/* Header & Mode Switch */}
      <div className="bg-white dark:bg-slate-900 border border-indigo-200 dark:border-indigo-900/60 rounded-2xl p-5 shadow-sm flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <h2 className="text-lg font-bold text-slate-900 dark:text-white flex items-center gap-2">
            <span className="p-2 rounded-xl bg-indigo-50 dark:bg-indigo-950/60 text-indigo-600 dark:text-indigo-400">
              <Hammer className="w-5 h-5" />
            </span>
            Build Models
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
            Train leakage-safe ML experiments using cross-validation strictly on the 80% Train partition.
          </p>
        </div>

        <div
          className="inline-flex bg-slate-100 dark:bg-slate-800 p-1 rounded-xl text-xs font-semibold shrink-0"
          role="tablist"
          aria-label="Build Mode"
        >
          <button
            type="button"
            role="tab"
            aria-selected={buildMode === 'guided'}
            onClick={() => onChangeBuildMode('guided')}
            className={`px-4 py-2 rounded-lg transition-all flex items-center gap-1.5 focus:outline-none focus:ring-2 focus:ring-indigo-500 ${
              buildMode === 'guided'
                ? 'bg-indigo-600 text-white shadow-sm'
                : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
            }`}
          >
            <Sparkles className="w-3.5 h-3.5" />
            Guided Mode
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={buildMode === 'advanced'}
            onClick={() => onChangeBuildMode('advanced')}
            className={`px-4 py-2 rounded-lg transition-all flex items-center gap-1.5 focus:outline-none focus:ring-2 focus:ring-indigo-500 ${
              buildMode === 'advanced'
                ? 'bg-indigo-600 text-white shadow-sm'
                : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
            }`}
          >
            <SlidersHorizontal className="w-3.5 h-3.5" />
            Advanced Mode
          </button>
        </div>
      </div>

      {/* Live Job Status Banner */}
      {activeJob && (
        <div
          role="status"
          aria-live="polite"
          className={`p-4 rounded-2xl border text-xs flex flex-col sm:flex-row sm:items-center justify-between gap-2 ${
            activeJob.status === 'completed'
              ? 'bg-emerald-50 dark:bg-emerald-950/30 border-emerald-200 dark:border-emerald-800 text-emerald-900 dark:text-emerald-200'
              : activeJob.status === 'failed'
              ? 'bg-rose-50 dark:bg-rose-950/30 border-rose-200 dark:border-rose-800 text-rose-900 dark:text-rose-200'
              : 'bg-indigo-50 dark:bg-indigo-950/30 border-indigo-200 dark:border-indigo-800 text-indigo-900 dark:text-indigo-200'
          }`}
        >
          <div className="flex items-start gap-2.5">
            {activeJob.status === 'completed' ? (
              <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5 text-emerald-600 dark:text-emerald-400" />
            ) : activeJob.status === 'failed' ? (
              <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-rose-600 dark:text-rose-400" />
            ) : (
              <Loader2 className="w-4 h-4 shrink-0 mt-0.5 animate-spin text-indigo-600 dark:text-indigo-400" />
            )}
            <div>
              <div className="font-bold capitalize">
                Job {activeJob.job_id} — {activeJob.status}
              </div>
              {activeJob.status === 'failed' && activeJob.error && (
                <p className="mt-0.5">{activeJob.error}</p>
              )}
              {activeJob.status === 'completed' && (
                <p className="mt-0.5">
                  Created {activeJob.experiment_ids?.length || 0} immutable experiment record(s)
                  {activeJob.recommended_experiment_id ? ` • Recommended: ${activeJob.recommended_experiment_id}` : ''}.
                </p>
              )}
              {!TERMINAL_STATUSES.has(activeJob.status) && (
                <p className="mt-0.5 text-[11px] opacity-80">
                  Duplicate submissions are disabled while training runs. Mid-job cancellation is not supported for in-flight scikit-learn CV.
                </p>
              )}
            </div>
          </div>
          <div className="font-mono text-[11px] flex items-center gap-1 shrink-0">
            <Clock className="w-3.5 h-3.5" />
            {Number(activeJob.elapsed_seconds || 0).toFixed(1)}s
          </div>
        </div>
      )}

      {/* Leakage & Data Warnings */}
      {leakageWarnings.length > 0 && (
        <div className="p-3.5 rounded-2xl bg-amber-50/70 dark:bg-amber-950/20 border border-amber-200 dark:border-amber-900/50 text-xs text-amber-900 dark:text-amber-200 space-y-1">
          <div className="font-semibold flex items-center gap-1.5">
            <AlertTriangle className="w-3.5 h-3.5 text-amber-600" />
            Data & Leakage Warnings ({leakageWarnings.length})
          </div>
          <ul className="list-disc list-inside text-[11px] space-y-0.5 pl-1">
            {leakageWarnings.slice(0, 5).map((w, idx) => (
              <li key={idx}>{w.message}</li>
            ))}
          </ul>
        </div>
      )}

      {/* Active Mode Workspace */}
      {buildMode === 'guided' ? (
        <GuidedPlanCard
          plan={guidedPlan}
          isLoading={planLoading}
          error={planError}
          isJobActive={isJobActive}
          isStale={isStale}
          onRefresh={() => fetchGuidedPlan(projectId)}
          onTrain={handleGuidedTrain}
        />
      ) : (
        advancedDraft && (
          <AdvancedBuilder
            projectId={projectId}
            projectDetail={projectDetail}
            columnTypes={columnTypes}
            algorithms={algorithms}
            experiments={experiments}
            draft={advancedDraft}
            onChangeDraft={onChangeAdvancedDraft}
            isJobActive={isJobActive}
            isStale={isStale}
            onLoadExperimentConfig={handleLoadExperimentConfig}
            onSubmit={handleAdvancedTrain}
          />
        )
      )}

      {/* Recent Recorded Experiments Strip */}
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-4 shadow-sm space-y-2.5">
        <div className="flex items-center justify-between text-xs">
          <span className="font-bold text-slate-800 dark:text-slate-200 flex items-center gap-1.5">
            <FlaskConical className="w-4 h-4 text-indigo-500" />
            Recorded Experiments ({experiments.length})
          </span>
          <span className="text-[11px] text-slate-400">
            Load any recorded experiment configuration into Advanced Mode to iterate.
          </span>
        </div>

        {experiments.length === 0 ? (
          <p className="text-xs text-slate-500 dark:text-slate-400">
            No experiments trained for this project yet. Run Guided or Advanced training above.
          </p>
        ) : (
          <div className="space-y-1.5 max-h-56 overflow-y-auto pr-1">
            {experiments.slice(0, 8).map((exp) => {
              const metricScore = exp.cv_metrics?.[exp.primary_metric]?.mean;
              return (
                <div
                  key={exp.experiment_id}
                  className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 p-2.5 rounded-xl bg-slate-50 dark:bg-slate-800/40 border border-slate-100 dark:border-slate-800 text-xs"
                >
                  <div className="flex flex-wrap items-center gap-2 min-w-0">
                    <span className="font-semibold text-slate-800 dark:text-slate-200 truncate">
                      {exp.name}
                    </span>
                    <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-slate-200 dark:bg-slate-700 text-slate-600 dark:text-slate-300 uppercase">
                      {exp.mode}
                    </span>
                    {exp.smote_enabled && (
                      <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-indigo-100 dark:bg-indigo-950/70 text-indigo-700 dark:text-indigo-300">
                        SMOTE {Math.round((exp.smote_ratio ?? 0.3) * 100)}%
                      </span>
                    )}
                    {exp.is_champion && (
                      <span className="text-[10px] font-bold px-1.5 py-0.5 rounded bg-emerald-100 dark:bg-emerald-950/70 text-emerald-700 dark:text-emerald-300">
                        Recommended
                      </span>
                    )}
                    {metricScore !== undefined && (
                      <span className="text-[11px] font-mono text-indigo-600 dark:text-indigo-400">
                        CV {exp.primary_metric}: {metricScore}
                      </span>
                    )}
                  </div>
                  <button
                    type="button"
                    onClick={() => handleLoadExperimentConfig(exp.experiment_id)}
                    className="text-[11px] font-semibold text-indigo-600 dark:text-indigo-400 hover:underline flex items-center gap-1 shrink-0 focus:outline-none"
                  >
                    <Copy className="w-3 h-3" />
                    Duplicate to Advanced
                  </button>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
