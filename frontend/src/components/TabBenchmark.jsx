import React, { useState } from 'react';
import {
  Trophy,
  TrendingUp,
  Award,
  Zap,
  Target,
  BarChart2,
  CheckCircle2,
  ArrowUpRight,
  ArrowDownRight,
  ShieldAlert,
  Flame,
  Layers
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

export default function TabBenchmark({ sessionData, benchmarkData, onBenchmarkRun }) {
  const [isRunning, setIsRunning] = useState(false);

  const handleRunBenchmark = async () => {
    setIsRunning(true);
    try {
      const res = await fetch(`/api/session/${sessionData.session_id}/benchmark`, {
        method: 'POST',
      });
      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || "Failed to execute benchmark");
      }
      const data = await res.json();
      toast.success("Benchmark completed! Lift quantified.");
      if (onBenchmarkRun) onBenchmarkRun(data);
    } catch (err) {
      toast.error(err.message);
    } finally {
      setIsRunning(false);
    }
  };

  const metrics = benchmarkData?.metrics || {};
  const metricKeys = Object.keys(metrics);

  const chartComparisonData = metricKeys.map((k) => {
    const isRocAuc = k.toLowerCase().includes('roc');
    const rawVal = isRocAuc ? Number((metrics[k].raw * 100).toFixed(2)) : metrics[k].raw;
    const cleanVal = isRocAuc ? Number((metrics[k].cleaned * 100).toFixed(2)) : metrics[k].cleaned;
    return {
      metric: isRocAuc ? `${k} (%)*` : k,
      Raw: rawVal,
      Cleaned: cleanVal,
      originalRaw: metrics[k].raw,
      originalCleaned: metrics[k].cleaned,
      unit: isRocAuc ? '%' : metrics[k].unit,
      isRocAuc,
    };
  });

  return (
    <div className="space-y-6 animate-in fade-in duration-300">
      {/* 1. Benchmark Hero Action Bar (Amber / Orange) */}
      <div className="bg-gradient-to-br from-amber-500/10 via-amber-500/5 to-transparent border border-amber-300 dark:border-amber-900/60 rounded-3xl p-6 shadow-sm">
        <div className="flex flex-col md:flex-row items-start md:items-center justify-between gap-5">
          <div className="space-y-1.5">
            <div className="flex items-center gap-2">
              <span className="p-2.5 rounded-2xl bg-amber-500 text-white shadow-md shadow-amber-500/20">
                <Trophy className="w-5 h-5" />
              </span>
              <h2 className="text-xl font-extrabold text-slate-900 dark:text-white">
                Killer Feature: Live Model Performance Benchmark
              </h2>
            </div>
            <p className="text-xs text-slate-600 dark:text-slate-400 max-w-2xl leading-relaxed">
              Empirically proves the business and technical lift of your data cleaning pipeline by training identical baseline models on raw pre-cleaned data vs. transformed clean data.
            </p>
          </div>

          <button
            onClick={handleRunBenchmark}
            disabled={isRunning}
            className="w-full md:w-auto px-6 py-3 rounded-2xl bg-amber-500 hover:bg-amber-600 active:scale-95 text-white font-bold text-xs shadow-lg shadow-amber-500/25 flex items-center justify-center gap-2 transition-all disabled:opacity-50"
          >
            {isRunning ? (
              <>
                <div className="w-4 h-4 border-2 border-white border-t-transparent rounded-full animate-spin" />
                Training & Benchmarking Models...
              </>
            ) : (
              <>
                <Zap className="w-4 h-4 fill-white" />
                {benchmarkData ? 'Re-run Benchmark' : 'Test Pipeline Impact'}
              </>
            )}
          </button>
        </div>

        {/* Headline Improvement Banner */}
        {benchmarkData?.headline_improvement && (
          <div className="mt-5 p-4 rounded-2xl bg-white dark:bg-slate-900 border border-amber-300 dark:border-amber-800/80 shadow-md flex items-center justify-between gap-4">
            <div className="flex items-center gap-3">
              <div className="p-2 rounded-xl bg-amber-100 dark:bg-amber-950/60 text-amber-600">
                <Award className="w-6 h-6" />
              </div>
              <div>
                <div className="text-[11px] font-bold uppercase tracking-wider text-amber-600 dark:text-amber-400">
                  Quantified Pipeline Impact
                </div>
                <div className="text-base font-extrabold text-slate-900 dark:text-white">
                  {benchmarkData.headline_improvement}
                </div>
              </div>
            </div>

            <div className="hidden sm:flex items-center gap-2 text-xs font-mono text-slate-500 dark:text-slate-400">
              <span>Train: {benchmarkData.train_samples} samples</span>
              <span>•</span>
              <span>Test: {benchmarkData.test_samples} samples</span>
            </div>
          </div>
        )}
      </div>

      {/* 2. Before vs After Metric Cards Grid */}
      {metricKeys.length > 0 ? (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
          {metricKeys.map((key) => {
            const m = metrics[key];
            const isPositive = m.higher_is_better ? m.delta >= 0 : m.delta <= 0;

            return (
              <div
                key={key}
                className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-5 shadow-sm space-y-3"
              >
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold text-slate-600 dark:text-slate-400 uppercase tracking-wide">
                    {key}
                  </span>
                  <span
                    className={`text-xs font-bold px-2.5 py-1 rounded-xl flex items-center gap-1 ${
                      isPositive
                        ? 'bg-emerald-100 dark:bg-emerald-950/60 text-emerald-700 dark:text-emerald-300'
                        : 'bg-rose-100 dark:bg-rose-950/60 text-rose-700 dark:text-rose-300'
                    }`}
                  >
                    {isPositive ? <ArrowUpRight className="w-3.5 h-3.5" /> : <ArrowDownRight className="w-3.5 h-3.5" />}
                    {m.lift_pct > 0 ? `+${m.lift_pct}%` : `${m.lift_pct}%`}
                  </span>
                </div>

                <div className="flex items-baseline justify-between pt-1">
                  <div>
                    <div className="text-[10px] text-slate-400">Raw Baseline</div>
                    <div className="font-mono text-lg font-bold text-slate-400 line-through">
                      {m.raw}
                      <span className="text-xs font-normal ml-0.5">{m.unit}</span>
                    </div>
                  </div>

                  <div className="text-right">
                    <div className="text-[10px] text-amber-600 dark:text-amber-400 font-semibold">
                      Cleaned Pipeline
                    </div>
                    <div className="font-mono text-2xl font-black text-slate-900 dark:text-white">
                      {m.cleaned}
                      <span className="text-xs font-normal ml-0.5 text-amber-500">{m.unit}</span>
                    </div>
                  </div>
                </div>

                <div className="pt-2 border-t border-slate-100 dark:border-slate-800 text-[11px] text-slate-500 dark:text-slate-400 flex items-center justify-between">
                  <span>Delta Gain:</span>
                  <span className="font-mono font-bold text-slate-800 dark:text-slate-200">
                    {m.delta > 0 ? `+${m.delta}` : m.delta} {m.unit}
                  </span>
                </div>
              </div>
            );
          })}
        </div>
      ) : (
        <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-12 text-center text-slate-400 space-y-3">
          <Zap className="w-10 h-10 mx-auto text-amber-400 opacity-60" />
          <p className="text-sm font-medium text-slate-600 dark:text-slate-300">
            Click "Test Pipeline Impact" above to run the live model performance benchmark.
          </p>
          <p className="text-xs text-slate-400 max-w-md mx-auto">
            The benchmark trains on the raw baseline (with simple imputer fallback) vs. your custom cleaned dataset and reports side-by-side metric lifts.
          </p>
        </div>
      )}

      {/* 3. Recharts Visual Metric Comparison & Feature Importances */}
      {metricKeys.length > 0 && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          {/* Side-by-Side Metric Comparison Bar Chart */}
          <div className="lg:col-span-7 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-5 shadow-sm space-y-3">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-1">
              <h3 className="text-xs font-bold text-slate-800 dark:text-slate-200 flex items-center gap-2">
                <BarChart2 className="w-4 h-4 text-amber-500" />
                Raw vs. Cleaned Metric Benchmark
              </h3>
              <span className="text-[10px] text-slate-400 font-mono">
                Higher = Better • *ROC-AUC scaled to % for visual comparison
              </span>
            </div>

            <div className="h-60 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartComparisonData} margin={{ top: 10, right: 10, left: -10, bottom: 10 }}>
                  <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                  <XAxis dataKey="metric" fontSize={11} tickLine={false} />
                  <YAxis fontSize={10} tickLine={false} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0f172a',
                      color: '#fff',
                      borderRadius: '8px',
                      fontSize: '11px',
                      border: 'none',
                    }}
                    formatter={(value, name, item) => {
                      if (item?.payload?.isRocAuc) {
                        const orig = name === 'Raw Baseline Model' ? item.payload.originalRaw : item.payload.originalCleaned;
                        return [`${value}% (Score: ${orig})`, name];
                      }
                      return [`${value}${item?.payload?.unit === '%' ? '%' : ''}`, name];
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: '11px' }} />
                  <Bar dataKey="Raw" name="Raw Baseline Model" fill="#94a3b8" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="Cleaned" name="Cleaned Pipeline Model" fill="#f59e0b" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
            {chartComparisonData.some((c) => c.isRocAuc) && (
              <p className="text-[10px] text-slate-400 italic">
                * Note: ROC-AUC is scaled from (0–1) to (0–100%) in this chart so its bar height matches the scale of Accuracy and F1-Score. The KPI card above reflects the exact decimal score.
              </p>
            )}
          </div>

          {/* Top Feature Importances */}
          <div className="lg:col-span-5 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-5 shadow-sm space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="text-xs font-bold text-slate-800 dark:text-slate-200 flex items-center gap-2">
                <Flame className="w-4 h-4 text-amber-500" />
                Top Predictive Features (Random Forest)
              </h3>
              <span className="text-[10px] text-slate-400 font-mono">Gini Importance</span>
            </div>

            <div className="space-y-2 max-h-60 overflow-y-auto pr-1">
              {benchmarkData?.feature_importances?.map((f, i) => (
                <div key={i} className="space-y-1">
                  <div className="flex items-center justify-between text-[11px] font-mono">
                    <span className="text-slate-700 dark:text-slate-300 truncate max-w-[200px]">
                      {f.feature}
                    </span>
                    <span className="text-amber-600 dark:text-amber-400 font-bold">
                      {(f.importance * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="w-full bg-slate-100 dark:bg-slate-800 h-1.5 rounded-full overflow-hidden">
                    <div
                      className="bg-amber-500 h-full rounded-full transition-all duration-500"
                      style={{ width: `${Math.min(100, f.importance * 200)}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

