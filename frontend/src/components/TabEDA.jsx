import React, { useState, useEffect } from 'react';
import {
  BarChart2,
  AlertTriangle,
  Layers,
  Database,
  Hash,
  Activity,
  Maximize2,
  TrendingUp,
  Percent,
  Search,
  CheckCircle2,
  Flame
} from 'lucide-react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
  Cell
} from 'recharts';
import InfoTooltip from './InfoTooltip';

export default function TabEDA({ sessionData }) {
  const [eda, setEda] = useState(null);
  const [selectedColumn, setSelectedColumn] = useState(null);
  const [chartData, setChartData] = useState(null);
  const [filterType, setFilterType] = useState('all');
  const [searchQuery, setSearchQuery] = useState('');
  const [isLoadingChart, setIsLoadingChart] = useState(false);

  useEffect(() => {
    if (!sessionData?.session_id) return;
    fetch(`/api/session/${sessionData.session_id}/eda`)
      .then((res) => res.json())
      .then((data) => {
        setEda(data);
        const cols = Object.keys(data.column_stats || {});
        if (cols.length > 0) {
          setSelectedColumn(cols[0]);
        }
      })
      .catch((err) => console.error(err));
  }, [sessionData]);

  useEffect(() => {
    if (!sessionData?.session_id || !selectedColumn) return;
    setIsLoadingChart(true);
    fetch(`/api/session/${sessionData.session_id}/chart/${selectedColumn}`)
      .then((res) => res.json())
      .then((data) => {
        setChartData(data);
      })
      .finally(() => setIsLoadingChart(false));
  }, [sessionData, selectedColumn]);

  if (!eda) {
    return (
      <div className="flex items-center justify-center p-12 text-slate-400">
        <div className="w-6 h-6 border-2 border-sky-500 border-t-transparent rounded-full animate-spin mr-3" />
        Running exploratory diagnostics on Training partition...
      </div>
    );
  }

  const { radar, column_stats, anomalies, correlations } = eda;
  const colKeys = Object.keys(column_stats || {});

  const filteredCols = colKeys.filter((col) => {
    const stat = column_stats[col];
    const matchesSearch = col.toLowerCase().includes(searchQuery.toLowerCase());
    if (!matchesSearch) return false;
    if (filterType === 'all') return true;
    if (filterType === 'anomalies') return (anomalies[col] || []).length > 0;
    if (filterType === 'numeric') return stat.type.includes('numeric');
    if (filterType === 'categorical') return stat.type.includes('categorical');
    return true;
  });

  const selectedStat = selectedColumn ? column_stats[selectedColumn] : null;
  const selectedAnomalies = selectedColumn ? anomalies[selectedColumn] || [] : [];

  return (
    <div className="space-y-6 animate-in fade-in duration-300">
      {/* 1. Header Banner & Diagnostics Radar (Ocean Blue) */}
      <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-6 gap-3.5">
        <div className="bg-white dark:bg-slate-900 border border-sky-200 dark:border-sky-900/40 rounded-2xl p-4 shadow-sm flex items-center gap-3">
          <div className="p-2.5 rounded-xl bg-sky-50 dark:bg-sky-950/60 text-sky-600 dark:text-sky-400">
            <Database className="w-5 h-5" />
          </div>
          <div>
            <div className="text-[11px] font-medium text-slate-500 dark:text-slate-400">Training Samples</div>
            <div className="text-lg font-bold text-slate-800 dark:text-slate-100">
              {radar.total_rows.toLocaleString()}
            </div>
            <div className="text-[10px] text-sky-600 dark:text-sky-400">80% Clean Partition</div>
          </div>
        </div>

        <div className="bg-white dark:bg-slate-900 border border-sky-200 dark:border-sky-900/40 rounded-2xl p-4 shadow-sm flex items-center gap-3">
          <div className="p-2.5 rounded-xl bg-sky-50 dark:bg-sky-950/60 text-sky-600 dark:text-sky-400">
            <Layers className="w-5 h-5" />
          </div>
          <div>
            <div className="text-[11px] font-medium text-slate-500 dark:text-slate-400">Total Features</div>
            <div className="text-lg font-bold text-slate-800 dark:text-slate-100">
              {radar.total_columns}
            </div>
            <div className="text-[10px] text-slate-400">{radar.memory_usage_mb} MB RAM</div>
          </div>
        </div>

        <div className="bg-white dark:bg-slate-900 border border-amber-200 dark:border-amber-900/40 rounded-2xl p-4 shadow-sm flex items-center gap-3">
          <div className="p-2.5 rounded-xl bg-amber-50 dark:bg-amber-950/60 text-amber-600 dark:text-amber-400">
            <Percent className="w-5 h-5" />
          </div>
          <div>
            <div className="text-[11px] font-medium text-slate-500 dark:text-slate-400 flex items-center gap-1">
              Missing Features
            </div>
            <div className="text-lg font-bold text-amber-600 dark:text-amber-400">
              {radar.features_with_missing}
            </div>
            <div className="text-[10px] text-slate-400">Columns with NaNs</div>
          </div>
        </div>

        <div className="bg-white dark:bg-slate-900 border border-rose-200 dark:border-rose-900/40 rounded-2xl p-4 shadow-sm flex items-center gap-3">
          <div className="p-2.5 rounded-xl bg-rose-50 dark:bg-rose-950/60 text-rose-600 dark:text-rose-400">
            <Flame className="w-5 h-5" />
          </div>
          <div>
            <div className="text-[11px] font-medium text-slate-500 dark:text-slate-400 flex items-center gap-1">
              Outlier Features
              <InfoTooltip topic="iqr" />
            </div>
            <div className="text-lg font-bold text-rose-600 dark:text-rose-400">
              {radar.features_with_outliers}
            </div>
            <div className="text-[10px] text-slate-400">IQR / Z-Score Fences</div>
          </div>
        </div>

        <div className="bg-white dark:bg-slate-900 border border-purple-200 dark:border-purple-900/40 rounded-2xl p-4 shadow-sm flex items-center gap-3">
          <div className="p-2.5 rounded-xl bg-purple-50 dark:bg-purple-950/60 text-purple-600 dark:text-purple-400">
            <Activity className="w-5 h-5" />
          </div>
          <div>
            <div className="text-[11px] font-medium text-slate-500 dark:text-slate-400 flex items-center gap-1">
              Skewed Features
              <InfoTooltip topic="skewness" />
            </div>
            <div className="text-lg font-bold text-purple-600 dark:text-purple-400">
              {radar.features_with_skew}
            </div>
            <div className="text-[10px] text-slate-400">|Skew| &gt; 1.0</div>
          </div>
        </div>

        <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-4 shadow-sm flex items-center gap-3">
          <div className="p-2.5 rounded-xl bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-400">
            <Hash className="w-5 h-5" />
          </div>
          <div>
            <div className="text-[11px] font-medium text-slate-500 dark:text-slate-400">Duplicate Rows</div>
            <div className="text-lg font-bold text-slate-800 dark:text-slate-100">
              {radar.duplicate_rows}
            </div>
            <div className="text-[10px] text-emerald-600 dark:text-emerald-400">
              {radar.duplicate_rows === 0 ? "Clean (0 dupes)" : "Duplicates flag"}
            </div>
          </div>
        </div>
      </div>

      {/* 2. Interactive Column Explorer & Distribution Chart View */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left Column: Feature Selection List */}
        <div className="lg:col-span-5 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-4 shadow-sm flex flex-col h-[600px]">
          <div className="flex items-center justify-between gap-2 mb-3">
            <div className="relative flex-1">
              <Search className="w-4 h-4 absolute left-3 top-2.5 text-slate-400" />
              <input
                type="text"
                placeholder="Search features..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                className="w-full pl-9 pr-3 py-1.5 text-xs rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-800 focus:outline-none focus:ring-1 focus:ring-sky-500"
              />
            </div>
            <select
              value={filterType}
              onChange={(e) => setFilterType(e.target.value)}
              className="text-xs px-2.5 py-1.5 rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-800 text-slate-700 dark:text-slate-300 focus:outline-none"
            >
              <option value="all">All Features</option>
              <option value="anomalies">Anomalies Only</option>
              <option value="numeric">Numerical</option>
              <option value="categorical">Categorical</option>
            </select>
          </div>

          <div className="flex-1 overflow-y-auto space-y-1.5 pr-1">
            {filteredCols.map((col) => {
              const stat = column_stats[col];
              const anomList = anomalies[col] || [];
              const isSelected = selectedColumn === col;

              return (
                <div
                  key={col}
                  onClick={() => setSelectedColumn(col)}
                  className={`p-3 rounded-xl border cursor-pointer transition-all ${
                    isSelected
                      ? 'border-sky-500 bg-sky-50/70 dark:bg-sky-950/40 text-sky-950 dark:text-sky-100 shadow-sm'
                      : 'border-slate-100 dark:border-slate-800/60 hover:border-slate-300 dark:hover:border-slate-700 bg-white dark:bg-slate-900/60'
                  }`}
                >
                  <div className="flex items-center justify-between mb-1">
                    <span className="font-semibold text-xs flex items-center gap-1.5 truncate">
                      {col}
                      {col === eda.target_col && (
                        <span className="px-1.5 py-0.5 rounded text-[10px] bg-sky-600 text-white font-bold">
                          TARGET
                        </span>
                      )}
                    </span>
                    <span className="text-[10px] px-2 py-0.5 rounded-full font-mono bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-400">
                      {stat.type.replace('_', ' ')}
                    </span>
                  </div>

                  <div className="flex items-center justify-between text-[11px] text-slate-500 dark:text-slate-400">
                    <span>
                      Missing: {stat.missing_pct}% ({stat.missing_count})
                    </span>
                    <span>Unique: {stat.unique_count}</span>
                  </div>

                  {anomList.length > 0 && (
                    <div className="flex flex-wrap gap-1 mt-1.5">
                      {anomList.map((a, i) => (
                        <span
                          key={i}
                          className={`text-[9px] font-semibold px-1.5 py-0.5 rounded ${
                            a.severity === 'critical'
                              ? 'bg-rose-100 dark:bg-rose-950/80 text-rose-700 dark:text-rose-300'
                              : a.severity === 'high'
                              ? 'bg-amber-100 dark:bg-amber-950/80 text-amber-700 dark:text-amber-300'
                              : 'bg-blue-100 dark:bg-blue-950/80 text-blue-700 dark:text-blue-300'
                          }`}
                        >
                          {a.type.replace('_', ' ')}
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>

        {/* Right Column: Active Feature In-Depth Statistical Diagnostic & Recharts */}
        <div className="lg:col-span-7 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-5 shadow-sm flex flex-col h-[600px] overflow-y-auto">
          {selectedStat ? (
            <div className="space-y-5">
              {/* Feature Header */}
              <div className="flex items-center justify-between pb-3 border-b border-slate-100 dark:border-slate-800">
                <div>
                  <h3 className="text-base font-bold text-slate-900 dark:text-white flex items-center gap-2">
                    <BarChart2 className="w-5 h-5 text-sky-600" />
                    Feature: <span className="text-sky-600 dark:text-sky-400 font-mono">{selectedColumn}</span>
                  </h3>
                  <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
                    Inferred Type: <span className="font-semibold">{selectedStat.type}</span> | Native Dtype: {selectedStat.dtype}
                  </p>
                </div>
                {selectedAnomalies.length === 0 ? (
                  <span className="flex items-center gap-1 text-xs font-semibold text-emerald-600 dark:text-emerald-400 bg-emerald-50 dark:bg-emerald-950/50 px-2.5 py-1 rounded-xl">
                    <CheckCircle2 className="w-3.5 h-3.5" /> Normal / Clean
                  </span>
                ) : (
                  <span className="flex items-center gap-1 text-xs font-semibold text-amber-600 dark:text-amber-400 bg-amber-50 dark:bg-amber-950/50 px-2.5 py-1 rounded-xl">
                    <AlertTriangle className="w-3.5 h-3.5" /> {selectedAnomalies.length} Anomaly Flag(s)
                  </span>
                )}
              </div>

              {/* Statistical Metrics Badges */}
              {selectedStat.type.includes('numeric') ? (
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
                  <div className="bg-slate-50 dark:bg-slate-800/60 p-2.5 rounded-xl border border-slate-100 dark:border-slate-800">
                    <div className="text-[10px] text-slate-500 dark:text-slate-400">Mean / Std</div>
                    <div className="font-mono text-xs font-bold text-slate-800 dark:text-slate-200">
                      {selectedStat.mean} / {selectedStat.std}
                    </div>
                  </div>

                  <div className="bg-slate-50 dark:bg-slate-800/60 p-2.5 rounded-xl border border-slate-100 dark:border-slate-800">
                    <div className="text-[10px] text-slate-500 dark:text-slate-400">Min / Max</div>
                    <div className="font-mono text-xs font-bold text-slate-800 dark:text-slate-200">
                      [{selectedStat.min}, {selectedStat.max}]
                    </div>
                  </div>

                  <div className="bg-slate-50 dark:bg-slate-800/60 p-2.5 rounded-xl border border-slate-100 dark:border-slate-800">
                    <div className="text-[10px] text-slate-500 dark:text-slate-400 flex items-center justify-between">
                      <span>Quartiles (Q1/Med/Q3)</span>
                      <InfoTooltip topic="iqr" />
                    </div>
                    <div className="font-mono text-xs font-bold text-slate-800 dark:text-slate-200">
                      {selectedStat.q1} | {selectedStat.median} | {selectedStat.q3}
                    </div>
                  </div>

                  <div className="bg-slate-50 dark:bg-slate-800/60 p-2.5 rounded-xl border border-slate-100 dark:border-slate-800">
                    <div className="text-[10px] text-slate-500 dark:text-slate-400 flex items-center justify-between">
                      <span>Skew / Kurtosis</span>
                      <InfoTooltip topic="skewness" />
                    </div>
                    <div className={`font-mono text-xs font-bold ${
                      Math.abs(selectedStat.skewness) > 1.0 ? 'text-amber-600 dark:text-amber-400' : 'text-slate-800 dark:text-slate-200'
                    }`}>
                      {selectedStat.skewness} / {selectedStat.kurtosis}
                    </div>
                  </div>
                </div>
              ) : (
                <div className="grid grid-cols-3 gap-2.5">
                  <div className="bg-slate-50 dark:bg-slate-800/60 p-2.5 rounded-xl border border-slate-100 dark:border-slate-800">
                    <div className="text-[10px] text-slate-500">Cardinality</div>
                    <div className="font-mono text-xs font-bold">{selectedStat.unique_count} distinct</div>
                  </div>
                  <div className="bg-slate-50 dark:bg-slate-800/60 p-2.5 rounded-xl border border-slate-100 dark:border-slate-800">
                    <div className="text-[10px] text-slate-500">Top Frequent Category</div>
                    <div className="font-mono text-xs font-bold truncate">{selectedStat.top}</div>
                  </div>
                  <div className="bg-slate-50 dark:bg-slate-800/60 p-2.5 rounded-xl border border-slate-100 dark:border-slate-800">
                    <div className="text-[10px] text-slate-500">Top Frequency</div>
                    <div className="font-mono text-xs font-bold">{selectedStat.frequency_pct}% ({selectedStat.frequency})</div>
                  </div>
                </div>
              )}

              {/* Anomaly Explanations */}
              {selectedAnomalies.length > 0 && (
                <div className="space-y-1.5">
                  <div className="text-xs font-semibold text-slate-700 dark:text-slate-300">
                    Detected Statistical Anomalies:
                  </div>
                  {selectedAnomalies.map((anom, i) => (
                    <div
                      key={i}
                      className="p-2.5 rounded-xl bg-amber-50/60 dark:bg-amber-950/30 border border-amber-200/70 dark:border-amber-900/40 text-xs text-amber-900 dark:text-amber-200 flex items-start gap-2"
                    >
                      <AlertTriangle className="w-4 h-4 text-amber-600 dark:text-amber-400 shrink-0 mt-0.5" />
                      <div>
                        <span className="font-semibold">{anom.metric}</span> — {anom.explanation}
                      </div>
                    </div>
                  ))}
                </div>
              )}

              {/* Interactive Chart Container */}
              <div className="border border-slate-100 dark:border-slate-800 rounded-xl p-3 bg-slate-50/50 dark:bg-slate-800/30">
                <div className="text-xs font-semibold text-slate-700 dark:text-slate-300 mb-2 flex items-center justify-between">
                  <span>Interactive Distribution Histogram</span>
                  <span className="text-[10px] text-slate-400 font-normal">Recharts Interactive Density</span>
                </div>

                {isLoadingChart ? (
                  <div className="h-44 flex items-center justify-center text-xs text-slate-400">
                    Loading chart bins...
                  </div>
                ) : chartData && chartData.type === 'numeric' && chartData.histogram ? (
                  <div className="h-44 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={chartData.histogram} margin={{ top: 5, right: 10, left: -20, bottom: 20 }}>
                        <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                        <XAxis
                          dataKey="bin"
                          fontSize={9}
                          tickLine={false}
                          interval={1}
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
                        <Bar dataKey="frequency" fill="#0284C7" radius={[4, 4, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                ) : chartData && chartData.type === 'categorical' && chartData.bar ? (
                  <div className="h-44 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={chartData.bar} margin={{ top: 5, right: 10, left: -20, bottom: 20 }}>
                        <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                        <XAxis
                          dataKey="category"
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
                        <Bar dataKey="count" fill="#0284C7" radius={[4, 4, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                ) : (
                  <div className="h-44 flex items-center justify-center text-xs text-slate-400">
                    No distribution data available
                  </div>
                )}
              </div>

              {/* Boxplot five-number summary if numeric */}
              {chartData?.boxplot && (
                <div className="p-3 bg-sky-50/50 dark:bg-sky-950/20 border border-sky-100 dark:border-sky-900/40 rounded-xl text-xs space-y-1.5">
                  <div className="font-semibold text-sky-900 dark:text-sky-300 flex items-center justify-between">
                    <span>Tukey Outlier Boxplot Summary</span>
                    <span className="font-mono text-[11px] text-rose-600 dark:text-rose-400">
                      {chartData.boxplot.outlier_count} Outliers Flagged
                    </span>
                  </div>
                  <div className="grid grid-cols-5 text-[11px] text-slate-600 dark:text-slate-300 font-mono">
                    <div>Min: {chartData.boxplot.min.toFixed(1)}</div>
                    <div>Q1: {chartData.boxplot.q1.toFixed(1)}</div>
                    <div>Median: {chartData.boxplot.median.toFixed(1)}</div>
                    <div>Q3: {chartData.boxplot.q3.toFixed(1)}</div>
                    <div>Max: {chartData.boxplot.max.toFixed(1)}</div>
                  </div>
                </div>
              )}
            </div>
          ) : (
            <div className="flex items-center justify-center h-full text-slate-400 text-xs">
              Select a feature on the left to inspect its statistical diagnostic.
            </div>
          )}
        </div>
      </div>

      {/* 3. Correlation Heatmap & Target Ranking */}
      {correlations?.target_correlations && correlations.target_correlations.length > 0 && (
        <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-5 shadow-sm space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-bold text-slate-800 dark:text-slate-200 flex items-center gap-2">
              <TrendingUp className="w-4 h-4 text-sky-600" />
              Correlation with Target Variable ({eda.target_col})
            </h3>
            <span className="text-xs text-slate-400">Pearson (Linear) & Spearman (Monotonic)</span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-2.5">
            {correlations.target_correlations.slice(0, 8).map((t, idx) => (
              <div
                key={idx}
                className="p-3 rounded-xl border border-slate-100 dark:border-slate-800 bg-slate-50/60 dark:bg-slate-800/40"
              >
                <div className="font-semibold text-xs text-slate-800 dark:text-slate-200 truncate">
                  {t.feature}
                </div>
                <div className="flex items-center justify-between text-[11px] font-mono mt-1 text-slate-500 dark:text-slate-400">
                  <span>Pearson: <strong className={Math.abs(t.pearson) > 0.3 ? 'text-sky-600 font-bold' : ''}>{t.pearson}</strong></span>
                  <span>Spearman: {t.spearman}</span>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

