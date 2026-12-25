import React from 'react';
import { Cpu } from 'lucide-react';

export default function AlgorithmPanel({
  algorithms,
  selectedAlgorithmId,
  hyperparameters,
  onSelectAlgorithm,
  onChangeHyperparam,
  tuningMethod,
}) {
  const activeAlg = algorithms.find((a) => a.id === selectedAlgorithmId) || null;

  return (
    <div className="space-y-4 text-xs">
      {/* Algorithm Cards */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-2.5">
        {algorithms.map((alg) => {
          const isSelected = alg.id === selectedAlgorithmId;
          return (
            <button
              key={alg.id}
              type="button"
              onClick={() => onSelectAlgorithm(alg.id)}
              className={`text-left p-3.5 rounded-xl border transition-all focus:outline-none focus:ring-2 focus:ring-indigo-500 ${
                isSelected
                  ? 'border-indigo-500 bg-indigo-50/60 dark:bg-indigo-950/40 shadow-sm'
                  : 'border-slate-200 dark:border-slate-800 hover:border-slate-300 dark:hover:border-slate-700 bg-white dark:bg-slate-900'
              }`}
            >
              <div className="flex items-center justify-between gap-2 mb-1">
                <span className="font-bold text-slate-900 dark:text-white flex items-center gap-1.5">
                  <Cpu className="w-3.5 h-3.5 text-indigo-500" />
                  {alg.display_name}
                </span>
              </div>
              <p className="text-[11px] text-slate-500 dark:text-slate-400 leading-snug">
                {alg.description}
              </p>
              {alg.requires_scaling && (
                <span className="inline-block mt-2 text-[10px] font-mono px-1.5 py-0.5 rounded bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-400">
                  Auto-scaled in pipeline
                </span>
              )}
            </button>
          );
        })}
      </div>

      {/* Selected Algorithm Details & Hyperparameters */}
      {activeAlg && (
        <div className="p-4 rounded-xl bg-slate-50 dark:bg-slate-800/40 border border-slate-200 dark:border-slate-800 space-y-3">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-2 text-[11px]">
            <div>
              <span className="font-semibold text-emerald-700 dark:text-emerald-400">Strengths: </span>
              <span className="text-slate-600 dark:text-slate-300">{(activeAlg.strengths || []).join(' • ')}</span>
            </div>
            <div>
              <span className="font-semibold text-amber-700 dark:text-amber-400">Limitations: </span>
              <span className="text-slate-600 dark:text-slate-300">{(activeAlg.limitations || []).join(' • ')}</span>
            </div>
          </div>

          <div className="pt-2 border-t border-slate-200 dark:border-slate-700">
            <div className="flex items-center justify-between mb-2">
              <span className="font-bold text-slate-800 dark:text-slate-200">Hyperparameters</span>
              {tuningMethod !== 'none' && (
                <span className="text-[11px] text-indigo-600 dark:text-indigo-400">
                  Overridden during {tuningMethod} search over the algorithm's bounded space.
                </span>
              )}
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
              {(activeAlg.param_schema || []).map((p) => {
                const value = hyperparameters[p.name] ?? p.default;
                const inputId = `hp-${p.name}`;

                return (
                  <div key={p.name} className="space-y-1">
                    <label htmlFor={inputId} className="block text-[11px] font-semibold text-slate-700 dark:text-slate-300">
                      {p.label}
                      {(p.min !== undefined && p.max !== undefined) && (
                        <span className="font-normal text-slate-400 ml-1">({p.min}–{p.max})</span>
                      )}
                    </label>

                    {p.type === 'select' && (
                      <select
                        id={inputId}
                        value={value === null ? 'none' : String(value)}
                        onChange={(e) => onChangeHyperparam(p.name, e.target.value)}
                        className="w-full px-2.5 py-1.5 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 focus:outline-none focus:ring-2 focus:ring-indigo-500"
                      >
                        {(p.options || []).map((opt) => (
                          <option key={opt} value={opt}>
                            {opt}
                          </option>
                        ))}
                      </select>
                    )}

                    {p.type === 'bool' && (
                      <label className="inline-flex items-center gap-2 pt-1 cursor-pointer">
                        <input
                          id={inputId}
                          type="checkbox"
                          checked={Boolean(value)}
                          onChange={(e) => onChangeHyperparam(p.name, e.target.checked)}
                          className="rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
                        />
                        <span className="text-slate-600 dark:text-slate-300">{Boolean(value) ? 'Enabled' : 'Disabled'}</span>
                      </label>
                    )}

                    {(p.type === 'int' || p.type === 'float') && (
                      <input
                        id={inputId}
                        type="number"
                        min={p.min}
                        max={p.max}
                        step={p.step || 1}
                        value={value ?? ''}
                        onChange={(e) =>
                          onChangeHyperparam(p.name, e.target.value === '' ? '' : Number(e.target.value))
                        }
                        className="w-full px-2.5 py-1.5 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 focus:outline-none focus:ring-2 focus:ring-indigo-500"
                      />
                    )}

                    {p.type === 'int_or_none' && (
                      <div className="space-y-1.5">
                        <label className="inline-flex items-center gap-2 cursor-pointer text-[11px] text-slate-600 dark:text-slate-300">
                          <input
                            type="checkbox"
                            checked={value === null}
                            onChange={(e) =>
                              onChangeHyperparam(p.name, e.target.checked ? null : p.default)
                            }
                            className="rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
                          />
                          <span>No limit (unlimited)</span>
                        </label>
                        <input
                          id={inputId}
                          type="number"
                          min={p.min}
                          max={p.max}
                          step={p.step || 1}
                          disabled={value === null}
                          placeholder="No limit"
                          value={value === null || value === undefined ? '' : value}
                          onChange={(e) =>
                            onChangeHyperparam(p.name, e.target.value === '' ? null : Number(e.target.value))
                          }
                          className="w-full px-2.5 py-1.5 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 disabled:opacity-50 focus:outline-none focus:ring-2 focus:ring-indigo-500"
                        />
                      </div>
                    )}

                    <p className="text-[10px] text-slate-500 dark:text-slate-400 leading-tight">{p.help}</p>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
