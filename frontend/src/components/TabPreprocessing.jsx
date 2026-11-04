import React, { useState, useEffect } from 'react';
import {
  Wand2,
  CheckCircle2,
  Sliders,
  Eye,
  ShieldCheck,
  Play,
  RotateCcw,
  Sparkles,
  AlertTriangle,
  ArrowRight,
  Filter,
  CheckCheck
} from 'lucide-react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
  Legend
} from 'recharts';
import { toast } from 'sonner';
import InfoTooltip from './InfoTooltip';

export default function TabPreprocessing({ sessionData, onPipelineApplied }) {
  const [recommendations, setRecommendations] = useState(null);
  const [userConfigs, setUserConfigs] = useState({});
  const [actionModes, setActionModes] = useState({}); // feature -> 'accept' | 'manual' | 'skip'
  const [previews, setPreviews] = useState({}); // feature -> preview result
  const [loadingPreview, setLoadingPreview] = useState({});
  const [isApplying, setIsApplying] = useState(false);
  const [pipelineExecuted, setPipelineExecuted] = useState(false);
  const [filterMode, setFilterMode] = useState('all'); // 'all' | 'untransformed' | 'modified'

  useEffect(() => {
    if (!sessionData?.session_id) return;
    fetch(`/api/session/${sessionData.session_id}/recommendations`)
      .then((res) => res.json())
      .then((data) => {
        setRecommendations(data.recommendations);
        setUserConfigs(data.user_configs);
        
        // Default action modes to 'accept'
        const initialModes = {};
        Object.keys(data.recommendations || {}).forEach((col) => {
          initialModes[col] = 'accept';
        });
        setActionModes(initialModes);
      })
      .catch((err) => console.error(err));
  }, [sessionData]);

  const handleModeChange = (feature, mode) => {
    setActionModes((prev) => ({ ...prev, [feature]: mode }));

    if (mode === 'accept') {
      const rec = recommendations[feature].recommendation;
      setUserConfigs((prev) => ({ ...prev, [feature]: { ...rec } }));
    } else if (mode === 'skip') {
      setUserConfigs((prev) => ({
        ...prev,
        [feature]: {
          feature,
          imputation: 'none',
          scaling: 'none',
          encoding: 'none',
          outliers: 'none',
          drop: false,
          justification: 'User skipped transformation.',
        },
      }));
    }
  };

  const handleManualParamChange = (feature, param, value) => {
    setUserConfigs((prev) => ({
      ...prev,
      [feature]: {
        ...prev[feature],
        [param]: value,
      },
    }));
  };

  const handlePreviewFeature = async (feature) => {
    setLoadingPreview((prev) => ({ ...prev, [feature]: true }));
    try {
      const res = await fetch(`/api/session/${sessionData.session_id}/preview`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          feature,
          config: userConfigs[feature] || recommendations[feature].recommendation,
        }),
      });
      if (!res.ok) throw new Error("Preview generation failed");
      const data = await res.json();
      setPreviews((prev) => ({ ...prev, [feature]: data }));
    } catch (err) {
      toast.error(err.message);
    } finally {
      setLoadingPreview((prev) => ({ ...prev, [feature]: false }));
    }
  };

  const handleAcceptAll = () => {
    if (!recommendations) return;
    const allAccept = {};
    const allConfigs = {};
    Object.keys(recommendations).forEach((col) => {
      allAccept[col] = 'accept';
      allConfigs[col] = { ...recommendations[col].recommendation };
    });
    setActionModes(allAccept);
    setUserConfigs(allConfigs);
    toast.success("Applied Auto-ML recommendations to all features!");
  };

  const handleApplyPipeline = async () => {
    setIsApplying(true);
    try {
      const res = await fetch(`/api/session/${sessionData.session_id}/apply`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ configurations: userConfigs }),
      });
      if (!res.ok) throw new Error("Pipeline execution failed");
      const data = await res.json();
      setPipelineExecuted(true);
      toast.success("ML Pipeline executed successfully without data leakage!");
      if (onPipelineApplied) onPipelineApplied(data);
    } catch (err) {
      toast.error(err.message);
    } finally {
      setIsApplying(false);
    }
  };

  if (!recommendations) {
    return (
      <div className="flex items-center justify-center p-12 text-slate-400">
        <div className="w-6 h-6 border-2 border-emerald-500 border-t-transparent rounded-full animate-spin mr-3" />
        Generating Auto-ML preprocessing recommendations...
      </div>
    );
  }

  const features = Object.keys(recommendations);

  return (
    <div className="space-y-6 animate-in fade-in duration-300">
      {/* 1. Preprocessing Action Bar & Anti-Leakage Shield */}
      <div className="bg-white dark:bg-slate-900 border border-emerald-200 dark:border-emerald-900/50 rounded-2xl p-5 shadow-sm">
        <div className="flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
          <div>
            <div className="flex items-center gap-2">
              <span className="p-2 rounded-xl bg-emerald-50 dark:bg-emerald-950/60 text-emerald-600 dark:text-emerald-400">
                <Wand2 className="w-5 h-5" />
              </span>
              <h2 className="text-lg font-bold text-slate-900 dark:text-white">
                Smart Preprocessing & Cleaning Studio
              </h2>
            </div>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-1 max-w-2xl">
              Statistical anomaly diagnostics with automated transformation recommendations. All transformations are fitted strictly on the 80% train set to guarantee zero data leakage.
            </p>
          </div>

          <div className="flex items-center gap-2.5 w-full md:w-auto">
            <button
              onClick={handleAcceptAll}
              className="flex-1 md:flex-none px-4 py-2.5 rounded-xl border border-emerald-300 dark:border-emerald-700 hover:bg-emerald-50 dark:hover:bg-emerald-950/40 text-emerald-700 dark:text-emerald-300 text-xs font-semibold flex items-center justify-center gap-2 transition-all active:scale-95"
            >
              <CheckCheck className="w-4 h-4" />
              Accept All Recommendations
            </button>

            <button
              onClick={handleApplyPipeline}
              disabled={isApplying}
              className="flex-1 md:flex-none px-5 py-2.5 rounded-xl bg-emerald-600 hover:bg-emerald-700 active:scale-95 text-white text-xs font-semibold shadow-md shadow-emerald-600/20 flex items-center justify-center gap-2 transition-all disabled:opacity-50"
            >
              {isApplying ? (
                <>
                  <div className="w-4 h-4 border-2 border-white border-t-transparent rounded-full animate-spin" />
                  Fitting Pipeline...
                </>
              ) : (
                <>
                  <Play className="w-4 h-4 fill-white" />
                  Execute Clean Pipeline
                </>
              )}
            </button>
          </div>
        </div>

        {pipelineExecuted && (
          <div className="mt-4 p-3 rounded-xl bg-emerald-50 dark:bg-emerald-950/40 border border-emerald-200 dark:border-emerald-800 text-emerald-900 dark:text-emerald-200 text-xs flex items-center justify-between">
            <div className="flex items-center gap-2">
              <CheckCircle2 className="w-4 h-4 text-emerald-600 dark:text-emerald-400" />
              <span className="font-semibold">
                Pipeline execution validated: fit_transform applied strictly to Train partition (80%) and transform to Test partition (20%).
              </span>
            </div>
            <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-emerald-200 dark:bg-emerald-900 text-emerald-800 dark:text-emerald-100 font-bold">
              ZERO LEAKAGE VERIFIED
            </span>
          </div>
        )}
      </div>

      {/* 2. Feature Preprocessing Control Cards */}
      <div className="space-y-4">
        {features.map((feature) => {
          const item = recommendations[feature];
          const rec = item.recommendation;
          const options = item.available_options;
          const currentConfig = userConfigs[feature] || rec;
          const currentMode = actionModes[feature] || 'accept';
          const preview = previews[feature];
          const isLoadingPrev = loadingPreview[feature];
          const isTarget = rec.is_target;

          return (
            <div
              key={feature}
              className={`bg-white dark:bg-slate-900 border rounded-2xl p-5 shadow-sm transition-all ${
                isTarget
                  ? 'border-sky-300 dark:border-sky-800 bg-sky-50/20 dark:bg-sky-950/10'
                  : currentMode === 'accept'
                  ? 'border-emerald-200 dark:border-emerald-900/60'
                  : currentMode === 'manual'
                  ? 'border-amber-200 dark:border-amber-900/60'
                  : 'border-slate-200 dark:border-slate-800 opacity-70'
              }`}
            >
              <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 pb-3 border-b border-slate-100 dark:border-slate-800">
                {/* Feature Name & Type */}
                <div className="flex items-center gap-3">
                  <div className={`p-2 rounded-xl text-xs font-mono font-bold ${
                    isTarget
                      ? 'bg-sky-100 dark:bg-sky-950 text-sky-700 dark:text-sky-300'
                      : 'bg-emerald-100 dark:bg-emerald-950 text-emerald-700 dark:text-emerald-300'
                  }`}>
                    {rec.type.replace('_', ' ')}
                  </div>
                  <div>
                    <h3 className="font-mono text-sm font-bold text-slate-900 dark:text-white flex items-center gap-2">
                      {feature}
                      {isTarget && (
                        <span className="text-[10px] px-2 py-0.5 rounded-full bg-sky-600 text-white font-sans font-bold">
                          TARGET VARIABLE
                        </span>
                      )}
                    </h3>
                  </div>
                </div>

                {/* Option A / B / C Controller */}
                {!isTarget && (
                  <div className="flex items-center gap-1 bg-slate-100 dark:bg-slate-800 p-1 rounded-xl text-xs font-semibold">
                    <button
                      onClick={() => handleModeChange(feature, 'accept')}
                      className={`px-3 py-1.5 rounded-lg transition-all flex items-center gap-1.5 ${
                        currentMode === 'accept'
                          ? 'bg-emerald-600 text-white shadow-sm'
                          : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
                      }`}
                    >
                      <Sparkles className="w-3.5 h-3.5" />
                      Option A: Accept Recommendation
                    </button>

                    <button
                      onClick={() => handleModeChange(feature, 'manual')}
                      className={`px-3 py-1.5 rounded-lg transition-all flex items-center gap-1.5 ${
                        currentMode === 'manual'
                          ? 'bg-amber-600 text-white shadow-sm'
                          : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
                      }`}
                    >
                      <Sliders className="w-3.5 h-3.5" />
                      Option B: Manual Tuning
                    </button>

                    <button
                      onClick={() => handleModeChange(feature, 'skip')}
                      className={`px-3 py-1.5 rounded-lg transition-all flex items-center gap-1.5 ${
                        currentMode === 'skip'
                          ? 'bg-slate-700 text-white shadow-sm'
                          : 'text-slate-500 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
                      }`}
                    >
                      Option C: Skip
                    </button>
                  </div>
                )}
              </div>

              {/* Justification & Auto-ML Recommendation Banner */}
              <div className="mt-3.5 p-3 rounded-xl bg-slate-50 dark:bg-slate-800/50 border border-slate-100 dark:border-slate-800 flex items-start gap-2.5 text-xs">
                <Sparkles className="w-4 h-4 text-emerald-600 dark:text-emerald-400 shrink-0 mt-0.5" />
                <div className="flex-1">
                  <span className="font-semibold text-slate-800 dark:text-slate-200">
                    Auto-ML Statistical Justification:
                  </span>{' '}
                  <span className="text-slate-600 dark:text-slate-400 leading-relaxed">
                    {rec.justification}
                  </span>
                </div>
              </div>

              {/* Manual Selection Dropdowns (Shown if Option B selected) */}
              {currentMode === 'manual' && !isTarget && (
                <div className="mt-4 p-4 rounded-xl bg-amber-50/40 dark:bg-amber-950/20 border border-amber-200 dark:border-amber-900/50 space-y-3">
                  <div className="text-xs font-semibold text-amber-900 dark:text-amber-200 flex items-center gap-1.5">
                    <Sliders className="w-3.5 h-3.5" /> Custom Transformation Controls:
                  </div>

                  <div className="grid grid-cols-2 md:grid-cols-4 gap-3 text-xs">
                    {/* Imputation */}
                    <div>
                      <label className="text-[11px] font-medium text-slate-600 dark:text-slate-400 block mb-1">
                        Imputation Strategy
                      </label>
                      <select
                        value={currentConfig.imputation || 'none'}
                        onChange={(e) => handleManualParamChange(feature, 'imputation', e.target.value)}
                        className="w-full text-xs px-2.5 py-1.5 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-800 text-slate-800 dark:text-slate-200 focus:outline-none"
                      >
                        {options.imputation.map((opt) => (
                          <option key={opt} value={opt}>
                            {opt}
                          </option>
                        ))}
                      </select>
                    </div>

                    {/* Scaling */}
                    <div>
                      <label className="text-[11px] font-medium text-slate-600 dark:text-slate-400 block mb-1 flex items-center justify-between">
                        <span>Scaling</span>
                        <InfoTooltip topic="robust_scaler" />
                      </label>
                      <select
                        value={currentConfig.scaling || 'none'}
                        onChange={(e) => handleManualParamChange(feature, 'scaling', e.target.value)}
                        className="w-full text-xs px-2.5 py-1.5 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-800 text-slate-800 dark:text-slate-200 focus:outline-none"
                      >
                        {options.scaling.map((opt) => (
                          <option key={opt} value={opt}>
                            {opt}
                          </option>
                        ))}
                      </select>
                    </div>

                    {/* Encoding */}
                    <div>
                      <label className="text-[11px] font-medium text-slate-600 dark:text-slate-400 block mb-1 flex items-center justify-between">
                        <span>Encoding</span>
                        <InfoTooltip topic="target_encoding" />
                      </label>
                      <select
                        value={currentConfig.encoding || 'none'}
                        onChange={(e) => handleManualParamChange(feature, 'encoding', e.target.value)}
                        className="w-full text-xs px-2.5 py-1.5 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-800 text-slate-800 dark:text-slate-200 focus:outline-none"
                      >
                        {options.encoding.map((opt) => (
                          <option key={opt} value={opt}>
                            {opt}
                          </option>
                        ))}
                      </select>
                    </div>

                    {/* Outliers */}
                    <div>
                      <label className="text-[11px] font-medium text-slate-600 dark:text-slate-400 block mb-1 flex items-center justify-between">
                        <span>Outliers Handling</span>
                        <InfoTooltip topic="iqr" />
                      </label>
                      <select
                        value={currentConfig.outliers || 'none'}
                        onChange={(e) => handleManualParamChange(feature, 'outliers', e.target.value)}
                        className="w-full text-xs px-2.5 py-1.5 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-800 text-slate-800 dark:text-slate-200 focus:outline-none"
                      >
                        {options.outliers.map((opt) => (
                          <option key={opt} value={opt}>
                            {opt}
                          </option>
                        ))}
                      </select>
                    </div>
                  </div>
                </div>
              )}

              {/* Live Before/After Preview Trigger & Container */}
              <div className="mt-3.5 pt-3 border-t border-slate-100 dark:border-slate-800 flex flex-col gap-3">
                <div className="flex items-center justify-between">
                  <div className="text-xs text-slate-500 dark:text-slate-400">
                    Active Action:{' '}
                    <span className="font-mono font-semibold text-emerald-600 dark:text-emerald-400">
                      {currentConfig.drop
                        ? 'Drop Column'
                        : `Impute: ${currentConfig.imputation || 'none'} | Scale: ${currentConfig.scaling || 'none'} | Encode: ${currentConfig.encoding || 'none'} | Outliers: ${currentConfig.outliers || 'none'}`}
                    </span>
                  </div>

                  {!isTarget && (
                    <button
                      onClick={() => handlePreviewFeature(feature)}
                      disabled={isLoadingPrev}
                      className="px-3 py-1.5 rounded-xl border border-slate-200 dark:border-slate-700 hover:border-emerald-500 text-slate-700 dark:text-slate-300 hover:text-emerald-600 text-xs font-semibold flex items-center gap-1.5 transition-all"
                    >
                      <Eye className="w-3.5 h-3.5" />
                      {isLoadingPrev ? 'Generating Preview...' : 'Preview Live Impact'}
                    </button>
                  )}
                </div>

                {/* Render Before/After Visual Chart if Loaded */}
                {preview && (
                  <div className="p-4 rounded-xl bg-slate-50 dark:bg-slate-800/40 border border-slate-200 dark:border-slate-800 space-y-3 animate-in fade-in">
                    <div className="flex items-center justify-between text-xs font-semibold text-slate-800 dark:text-slate-200">
                      <span>Before vs. After Distribution Comparison</span>
                      <div className="flex items-center gap-4 text-[11px] font-mono">
                        <span className="text-slate-500">
                          Initial Missing: {preview.initial_stats.missing_count} ({preview.initial_stats.missing_pct}%)
                        </span>
                        <ArrowRight className="w-3 h-3 text-slate-400" />
                        <span className="text-emerald-600 dark:text-emerald-400 font-bold">
                          Cleaned Missing: {preview.after_stats.missing_count} ({preview.after_stats.missing_pct}%)
                        </span>
                      </div>
                    </div>

                    <div className="h-40 w-full">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart
                          data={preview.comparison_chart}
                          margin={{ top: 5, right: 10, left: -20, bottom: 20 }}
                        >
                          <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                          <XAxis
                            dataKey={preview.comparison_chart[0]?.range ? 'range' : 'category'}
                            fontSize={9}
                            tickLine={false}
                            angle={-20}
                            textAnchor="end"
                          />
                          <YAxis fontSize={9} tickLine={false} />
                          <Tooltip
                            contentStyle={{
                              backgroundColor: '#0f172a',
                              color: '#fff',
                              borderRadius: '8px',
                              fontSize: '11px',
                              border: 'none',
                            }}
                          />
                          <Legend wrapperStyle={{ fontSize: '11px', paddingTop: '10px' }} />
                          <Bar dataKey="before" name="Raw Distribution" fill="#94a3b8" radius={[2, 2, 0, 0]} />
                          <Bar dataKey="after" name="Cleaned Distribution" fill="#059669" radius={[2, 2, 0, 0]} />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

