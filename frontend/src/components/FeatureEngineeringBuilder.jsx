import React, { useState } from 'react';
import { Plus, Trash2, Eye, AlertTriangle, Layers } from 'lucide-react';
import { previewFeatureEngineering } from '../api/v2';

const OPERATIONS = [
  { id: 'ratio', label: 'Ratio (A / B)', arity: 2, kind: 'numeric' },
  { id: 'difference', label: 'Difference (A - B)', arity: 2, kind: 'numeric' },
  { id: 'product', label: 'Product (A * B)', arity: 2, kind: 'numeric' },
  { id: 'sum', label: 'Sum (multiple)', arity: 'multi', kind: 'numeric' },
  { id: 'square', label: 'Square (A²)', arity: 1, kind: 'numeric' },
  { id: 'sqrt', label: 'Square Root (√A)', arity: 1, kind: 'numeric' },
  { id: 'log1p', label: 'log1p(A)', arity: 1, kind: 'numeric' },
  { id: 'binning', label: 'Quantile / Uniform Binning', arity: 1, kind: 'numeric' },
  { id: 'missing_indicator', label: 'Missing Indicator (0/1)', arity: 1, kind: 'any' },
  { id: 'date_year', label: 'Date: Year', arity: 1, kind: 'any' },
  { id: 'date_month', label: 'Date: Month', arity: 1, kind: 'any' },
  { id: 'date_day', label: 'Date: Day', arity: 1, kind: 'any' },
  { id: 'date_dayofweek', label: 'Date: Day of Week', arity: 1, kind: 'any' },
  { id: 'date_is_weekend', label: 'Date: Is Weekend', arity: 1, kind: 'any' },
  { id: 'date_hour', label: 'Time: Hour (0–23)', arity: 1, kind: 'any' },
  { id: 'date_cyclical_hour', label: 'Time: Cyclical Hour (sin/cos)', arity: 1, kind: 'any' },
  { id: 'date_cyclical_month', label: 'Date: Cyclical Month (sin/cos)', arity: 1, kind: 'any' },
  { id: 'date_cyclical_dayofweek', label: 'Date: Cyclical Day (sin/cos)', arity: 1, kind: 'any' },
  { id: 'rare_grouping', label: 'Categorical: Rare Grouping', arity: 1, kind: 'any' },
  { id: 'frequency_encoding', label: 'Categorical: Frequency Encoding', arity: 1, kind: 'any' },
  { id: 'text_length', label: 'Text: Length', arity: 1, kind: 'any' },
  { id: 'word_count', label: 'Text: Word Count', arity: 1, kind: 'any' },
  { id: 'contains_digit', label: 'Text: Contains Digit', arity: 1, kind: 'any' },
  { id: 'contains_symbol', label: 'Text: Contains Symbol', arity: 1, kind: 'any' },
];

const VALID_NAME_RE = /^[A-Za-z_][A-Za-z0-9_]*$/;

export default function FeatureEngineeringBuilder({
  projectId,
  availableColumns,
  columnTypes,
  targetCol,
  features,
  onChange,
}) {
  const [name, setName] = useState('');
  const [operation, setOperation] = useState('log1p');
  const [src1, setSrc1] = useState(availableColumns[0] || '');
  const [src2, setSrc2] = useState(availableColumns[1] || availableColumns[0] || '');
  const [multiCols, setMultiCols] = useState([]);
  const [nBins, setNBins] = useState(5);
  const [binStrategy, setBinStrategy] = useState('quantile');
  const [minFreq, setMinFreq] = useState(0.02);
  const [localError, setLocalError] = useState('');
  const [preview, setPreview] = useState(null);
  const [isPreviewing, setIsPreviewing] = useState(false);

  const opMeta = OPERATIONS.find((o) => o.id === operation) || OPERATIONS[0];

  const getFilteredCols = () => {
    if (opMeta.kind !== 'numeric' || !columnTypes) return availableColumns;
    const nums = availableColumns.filter((c) => (columnTypes[c] || '').startsWith('numeric'));
    return nums.length > 0 ? nums : availableColumns;
  };

  const selectableCols = getFilteredCols();

  const buildDraftSpec = () => {
    let sourceColumns = [];
    if (opMeta.arity === 1) {
      sourceColumns = src1 ? [src1] : [];
    } else if (opMeta.arity === 2) {
      sourceColumns = [src1, src2].filter(Boolean);
    } else {
      sourceColumns = multiCols;
    }

    const params = {};
    if (operation === 'binning') {
      params.n_bins = Number(nBins) || 5;
      params.strategy = binStrategy;
    } else if (operation === 'rare_grouping') {
      params.min_freq = Number(minFreq) || 0.02;
    }

    return {
      name: name.trim(),
      operation,
      source_columns: sourceColumns,
      params,
      enabled: true,
    };
  };

  const validateDraft = (spec) => {
    if (!spec.name) return 'Feature name is required.';
    if (!VALID_NAME_RE.test(spec.name)) {
      return 'Name must start with a letter/underscore and contain only letters, digits, or underscores.';
    }
    if (spec.name === targetCol) return 'Feature name cannot match the target column.';
    if (availableColumns.includes(spec.name) || features.some((f) => f.name === spec.name)) {
      return `Feature name '${spec.name}' already exists.`;
    }
    if (opMeta.arity === 1 && spec.source_columns.length !== 1) return 'Select 1 source column.';
    if (opMeta.arity === 2 && spec.source_columns.length !== 2) return 'Select 2 source columns.';
    if (opMeta.arity === 'multi' && spec.source_columns.length < 2) return 'Select at least 2 source columns for sum.';
    if (operation === 'binning' && (spec.params.n_bins < 2 || spec.params.n_bins > 20)) {
      return 'Number of bins must be between 2 and 20.';
    }
    if (operation === 'rare_grouping' && (spec.params.min_freq <= 0 || spec.params.min_freq >= 0.5)) {
      return 'Minimum frequency must be between 0 and 0.5.';
    }
    return '';
  };

  const handleAdd = () => {
    const spec = buildDraftSpec();
    const err = validateDraft(spec);
    if (err) {
      setLocalError(err);
      return;
    }
    setLocalError('');
    onChange([...features, spec]);
    setName('');
    setPreview(null);
  };

  const handlePreview = async () => {
    const spec = buildDraftSpec();
    const err = validateDraft(spec);
    if (err) {
      setLocalError(err);
      return;
    }
    setLocalError('');
    setIsPreviewing(true);
    try {
      const res = await previewFeatureEngineering(projectId, spec);
      setPreview(res);
    } catch (e) {
      setLocalError(e.message);
      setPreview(null);
    } finally {
      setIsPreviewing(false);
    }
  };

  const toggleMultiCol = (col) => {
    setMultiCols((prev) => (prev.includes(col) ? prev.filter((c) => c !== col) : [...prev, col]));
  };

  return (
    <div className="space-y-4">
      <div className="p-4 rounded-xl bg-slate-50 dark:bg-slate-800/40 border border-slate-200 dark:border-slate-800 space-y-3">
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3 text-xs">
          <div>
            <label htmlFor="fe-name" className="block text-[11px] font-semibold text-slate-600 dark:text-slate-400 mb-1">
              New Feature Name
            </label>
            <input
              id="fe-name"
              type="text"
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="e.g. amount_log1p"
              className="w-full px-3 py-1.5 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-indigo-500"
            />
          </div>

          <div>
            <label htmlFor="fe-op" className="block text-[11px] font-semibold text-slate-600 dark:text-slate-400 mb-1">
              Operation
            </label>
            <select
              id="fe-op"
              value={operation}
              onChange={(e) => {
                setOperation(e.target.value);
                setPreview(null);
                setLocalError('');
              }}
              className="w-full px-2.5 py-1.5 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-indigo-500"
            >
              {OPERATIONS.map((op) => (
                <option key={op.id} value={op.id}>
                  {op.label}
                </option>
              ))}
            </select>
          </div>

          {opMeta.arity !== 'multi' && (
            <div>
              <label htmlFor="fe-src1" className="block text-[11px] font-semibold text-slate-600 dark:text-slate-400 mb-1">
                {opMeta.arity === 2 ? 'Source Column A' : 'Source Column'}
              </label>
              <select
                id="fe-src1"
                value={src1}
                onChange={(e) => setSrc1(e.target.value)}
                className="w-full px-2.5 py-1.5 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-indigo-500"
              >
                {selectableCols.map((c) => (
                  <option key={c} value={c}>
                    {c}
                  </option>
                ))}
              </select>
            </div>
          )}

          {opMeta.arity === 2 && (
            <div>
              <label htmlFor="fe-src2" className="block text-[11px] font-semibold text-slate-600 dark:text-slate-400 mb-1">
                Source Column B
              </label>
              <select
                id="fe-src2"
                value={src2}
                onChange={(e) => setSrc2(e.target.value)}
                className="w-full px-2.5 py-1.5 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-indigo-500"
              >
                {selectableCols.map((c) => (
                  <option key={c} value={c}>
                    {c}
                  </option>
                ))}
              </select>
            </div>
          )}

          {operation === 'binning' && (
            <>
              <div>
                <label htmlFor="fe-bins" className="block text-[11px] font-semibold text-slate-600 dark:text-slate-400 mb-1">
                  Number of Bins (2–20)
                </label>
                <input
                  id="fe-bins"
                  type="number"
                  min={2}
                  max={20}
                  value={nBins}
                  onChange={(e) => setNBins(e.target.value)}
                  className="w-full px-3 py-1.5 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 focus:outline-none focus:ring-2 focus:ring-indigo-500"
                />
              </div>
              <div>
                <label htmlFor="fe-bin-strategy" className="block text-[11px] font-semibold text-slate-600 dark:text-slate-400 mb-1">
                  Bin Strategy
                </label>
                <select
                  id="fe-bin-strategy"
                  value={binStrategy}
                  onChange={(e) => setBinStrategy(e.target.value)}
                  className="w-full px-2.5 py-1.5 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 focus:outline-none focus:ring-2 focus:ring-indigo-500"
                >
                  <option value="quantile">Quantile (Train only)</option>
                  <option value="uniform">Uniform (Train only)</option>
                </select>
              </div>
            </>
          )}

          {operation === 'rare_grouping' && (
            <div>
              <label htmlFor="fe-min-freq" className="block text-[11px] font-semibold text-slate-600 dark:text-slate-400 mb-1">
                Min Train Frequency (0.01–0.49)
              </label>
              <input
                id="fe-min-freq"
                type="number"
                step="0.01"
                min="0.01"
                max="0.49"
                value={minFreq}
                onChange={(e) => setMinFreq(e.target.value)}
                className="w-full px-3 py-1.5 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 focus:outline-none focus:ring-2 focus:ring-indigo-500"
              />
            </div>
          )}
        </div>

        {opMeta.arity === 'multi' && (
          <div className="space-y-1">
            <span className="text-[11px] font-semibold text-slate-600 dark:text-slate-400">
              Select 2+ Numeric Columns to Sum
            </span>
            <div className="flex flex-wrap gap-1.5">
              {selectableCols.map((c) => {
                const active = multiCols.includes(c);
                return (
                  <button
                    key={c}
                    type="button"
                    onClick={() => toggleMultiCol(c)}
                    className={`px-2.5 py-1 rounded-lg text-[11px] font-mono border transition-colors ${
                      active
                        ? 'bg-indigo-600 text-white border-indigo-600'
                        : 'bg-white dark:bg-slate-900 text-slate-700 dark:text-slate-300 border-slate-300 dark:border-slate-700'
                    }`}
                  >
                    {c}
                  </button>
                );
              })}
            </div>
          </div>
        )}

        {localError && (
          <div className="text-xs text-rose-700 dark:text-rose-300 flex items-center gap-1.5">
            <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
            {localError}
          </div>
        )}

        <div className="flex flex-wrap items-center gap-2 pt-1">
          <button
            type="button"
            onClick={handlePreview}
            disabled={isPreviewing || !projectId}
            className="px-3 py-1.5 rounded-lg border border-slate-300 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800 text-xs font-semibold text-slate-700 dark:text-slate-200 flex items-center gap-1.5 disabled:opacity-50 focus:outline-none focus:ring-2 focus:ring-indigo-500"
          >
            <Eye className="w-3.5 h-3.5" />
            {isPreviewing ? 'Previewing...' : 'Preview on Train'}
          </button>
          <button
            type="button"
            onClick={handleAdd}
            className="px-3.5 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-700 text-white text-xs font-semibold flex items-center gap-1.5 focus:outline-none focus:ring-2 focus:ring-indigo-500"
          >
            <Plus className="w-3.5 h-3.5" />
            Add Feature
          </button>
        </div>

        {preview && (
          <div className="p-3 rounded-xl bg-white dark:bg-slate-900 border border-indigo-200 dark:border-indigo-900/50 text-[11px] space-y-1.5">
            <div className="font-semibold text-slate-800 dark:text-slate-200">
              Train-only Preview: <span className="font-mono text-indigo-600 dark:text-indigo-400">{preview.generated_columns?.join(', ')}</span>
            </div>
            {preview.warnings?.length > 0 && (
              <div className="text-amber-700 dark:text-amber-300">
                {preview.warnings.join(' ')}
              </div>
            )}
            <div className="overflow-x-auto">
              <table className="w-full text-left font-mono text-[10px]">
                <thead>
                  <tr className="border-b border-slate-200 dark:border-slate-800">
                    {(preview.generated_columns || []).map((col) => (
                      <th key={col} className="py-1 pr-3 text-slate-500">{col}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {(preview.sample_rows || []).slice(0, 5).map((row, idx) => (
                    <tr key={idx} className="border-b border-slate-100 dark:border-slate-800/50">
                      {(preview.generated_columns || []).map((col) => (
                        <td key={col} className="py-1 pr-3 text-slate-700 dark:text-slate-300">
                          {row[col] === null || row[col] === undefined ? 'NaN' : String(row[col])}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>

      {/* Added Engineered Features List */}
      {features.length === 0 ? (
        <p className="text-xs text-slate-500 dark:text-slate-400 flex items-center gap-1.5">
          <Layers className="w-3.5 h-3.5" />
          No custom engineered features added yet.
        </p>
      ) : (
        <div className="space-y-1.5">
          {features.map((f, idx) => (
            <div
              key={f.name}
              className="flex items-center justify-between gap-3 p-2.5 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 text-xs"
            >
              <div className="flex items-center gap-2 min-w-0">
                <input
                  type="checkbox"
                  checked={f.enabled !== false}
                  onChange={(e) => {
                    const next = [...features];
                    next[idx] = { ...next[idx], enabled: e.target.checked };
                    onChange(next);
                  }}
                  aria-label={`Enable ${f.name}`}
                  className="rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
                />
                <span className="font-mono font-bold text-slate-900 dark:text-white truncate">{f.name}</span>
                <span className="text-[11px] text-slate-500 dark:text-slate-400 truncate">
                  {f.operation} ({(f.source_columns || []).join(', ')})
                </span>
              </div>
              <button
                type="button"
                onClick={() => onChange(features.filter((_, i) => i !== idx))}
                className="p-1 text-slate-400 hover:text-rose-600 rounded focus:outline-none focus:ring-2 focus:ring-rose-500"
                aria-label={`Remove ${f.name}`}
              >
                <Trash2 className="w-3.5 h-3.5" />
              </button>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
