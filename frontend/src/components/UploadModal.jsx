import React, { useState, useEffect } from 'react';
import { UploadCloud, FileText, Database, ShieldCheck, CheckCircle2, AlertCircle } from 'lucide-react';
import { toast } from 'sonner';
import InfoTooltip from './InfoTooltip';

export default function UploadModal({ isOpen, onClose, onSessionReady }) {
  const [samples, setSamples] = useState([]);
  const [selectedSample, setSelectedSample] = useState('bank_fraud');
  const [selectedFile, setSelectedFile] = useState(null);
  const [isSupervised, setIsSupervised] = useState(true);
  const [targetCol, setTargetCol] = useState('is_fraud');
  const [isLoading, setIsLoading] = useState(false);
  const [uploadMode, setUploadMode] = useState('sample'); // 'sample' | 'custom'

  useEffect(() => {
    fetch('/api/samples')
      .then(res => res.json())
      .then(data => {
        setSamples(data);
        if (data.length > 0) {
          setSelectedSample(data[0].id);
          setTargetCol(data[0].default_target || '');
        }
      })
      .catch(() => {});
  }, []);

  const handleSampleChange = (sampleId) => {
    setSelectedSample(sampleId);
    const s = samples.find(x => x.id === sampleId);
    if (s && s.default_target) {
      setTargetCol(s.default_target);
    }
  };

  const handleFileDrop = (e) => {
    e.preventDefault();
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      const file = e.dataTransfer.files[0];
      setSelectedFile(file);
      setUploadMode('custom');
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setIsLoading(true);

    try {
      const formData = new FormData();
      formData.append('is_supervised', isSupervised ? 'true' : 'false');
      if (isSupervised && targetCol) {
        formData.append('target_col', targetCol);
      }

      if (uploadMode === 'custom') {
        if (!selectedFile) {
          toast.error("Please select a CSV or Excel file to upload.");
          setIsLoading(false);
          return;
        }
        formData.append('file', selectedFile);
      } else {
        formData.append('sample_id', selectedSample);
      }

      const res = await fetch('/api/upload', {
        method: 'POST',
        body: formData,
      });

      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || "Failed to upload dataset");
      }

      const sessionData = await res.json();
      toast.success(`Loaded "${sessionData.name}" (${sessionData.rows_total} rows, ${sessionData.columns.length} columns)`);
      if (Object.keys(sessionData.dtype_conversions || {}).length > 0) {
        toast.info(`Smart parser cleaned ${Object.keys(sessionData.dtype_conversions).length} formatted string/currency columns.`);
      }

      onSessionReady(sessionData);
      onClose();
    } catch (err) {
      toast.error(err.message);
    } finally {
      setIsLoading(false);
    }
  };

  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-900/60 backdrop-blur-sm animate-in fade-in duration-200">
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl shadow-2xl max-w-xl w-full p-6 relative overflow-hidden">
        {/* Anti-Leakage Header Accent */}
        <div className="absolute top-0 left-0 right-0 h-1.5 bg-gradient-to-r from-blue-500 via-emerald-500 to-purple-600" />

        <div className="flex items-center justify-between mb-4">
          <div>
            <h2 className="text-xl font-bold text-slate-900 dark:text-white flex items-center gap-2">
              <Database className="w-5 h-5 text-blue-600 dark:text-blue-400" />
              Dataset Ingestion & Session Setup
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Generic preprocessing engine with built-in Anti-Data Leakage protection.
            </p>
          </div>
          <button
            onClick={onClose}
            className="text-slate-400 hover:text-slate-600 dark:hover:text-slate-200 text-lg font-bold p-1"
          >
            ✕
          </button>
        </div>

        {/* Mode Selector Tabs */}
        <div className="flex bg-slate-100 dark:bg-slate-800 p-1 rounded-xl mb-5 text-xs font-semibold">
          <button
            type="button"
            onClick={() => setUploadMode('sample')}
            className={`flex-1 py-2 rounded-lg transition-all ${
              uploadMode === 'sample'
                ? 'bg-white dark:bg-slate-900 text-blue-600 dark:text-blue-400 shadow-sm'
                : 'text-slate-600 dark:text-slate-400 hover:text-slate-900'
            }`}
          >
            Preloaded Datasets (Instant Demo)
          </button>
          <button
            type="button"
            onClick={() => setUploadMode('custom')}
            className={`flex-1 py-2 rounded-lg transition-all ${
              uploadMode === 'custom'
                ? 'bg-white dark:bg-slate-900 text-blue-600 dark:text-blue-400 shadow-sm'
                : 'text-slate-600 dark:text-slate-400 hover:text-slate-900'
            }`}
          >
            Upload Custom File (CSV/Excel)
          </button>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4">
          {uploadMode === 'sample' ? (
            <div className="space-y-2">
              <label className="text-xs font-semibold text-slate-700 dark:text-slate-300">
                Select Benchmark Dataset
              </label>
              <div className="grid grid-cols-1 gap-2.5">
                {samples.map((s) => (
                  <div
                    key={s.id}
                    onClick={() => handleSampleChange(s.id)}
                    className={`p-3.5 rounded-xl border cursor-pointer transition-all ${
                      selectedSample === s.id
                        ? 'border-blue-500 bg-blue-50/50 dark:bg-blue-950/30 text-blue-900 dark:text-blue-200'
                        : 'border-slate-200 dark:border-slate-800 hover:border-slate-300 dark:hover:border-slate-700'
                    }`}
                  >
                    <div className="flex items-center justify-between font-medium text-sm">
                      <span className="flex items-center gap-2">
                        <FileText className="w-4 h-4 text-blue-500" />
                        {s.name}
                      </span>
                      {selectedSample === s.id && (
                        <CheckCircle2 className="w-4 h-4 text-blue-600 dark:text-blue-400" />
                      )}
                    </div>
                    <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
                      {s.description}
                    </p>
                  </div>
                ))}
              </div>
            </div>
          ) : (
            <div>
              <label className="text-xs font-semibold text-slate-700 dark:text-slate-300 mb-1.5 block">
                Upload CSV or Excel File
              </label>
              <div
                onDragOver={(e) => e.preventDefault()}
                onDrop={handleFileDrop}
                className="border-2 border-dashed border-slate-300 dark:border-slate-700 hover:border-blue-500 dark:hover:border-blue-400 rounded-xl p-6 text-center cursor-pointer transition-colors bg-slate-50/50 dark:bg-slate-800/30"
                onClick={() => document.getElementById('file-upload-input').click()}
              >
                <UploadCloud className="w-9 h-9 text-blue-500 mx-auto mb-2" />
                <p className="text-sm font-medium text-slate-700 dark:text-slate-200">
                  {selectedFile ? selectedFile.name : "Drag & drop your file here, or click to browse"}
                </p>
                <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
                  Supports .csv, .xlsx, .xls (Handles currency $, spaces, & mixed formats)
                </p>
                <input
                  id="file-upload-input"
                  type="file"
                  accept=".csv, .xlsx, .xls"
                  className="hidden"
                  onChange={(e) => {
                    if (e.target.files && e.target.files[0]) {
                      setSelectedFile(e.target.files[0]);
                    }
                  }}
                />
              </div>
            </div>
          )}

          {/* Machine Learning Mode & Target */}
          <div className="bg-slate-50 dark:bg-slate-800/50 p-4 rounded-xl border border-slate-200 dark:border-slate-800 space-y-3">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-700 dark:text-slate-300">
                <span>Learning Paradigm</span>
              </div>
              <div className="flex items-center gap-3 text-xs">
                <label className="flex items-center gap-1.5 cursor-pointer">
                  <input
                    type="radio"
                    name="mode"
                    checked={isSupervised}
                    onChange={() => setIsSupervised(true)}
                    className="text-blue-600 focus:ring-blue-500"
                  />
                  <span>Supervised</span>
                </label>
                <label className="flex items-center gap-1.5 cursor-pointer">
                  <input
                    type="radio"
                    name="mode"
                    checked={!isSupervised}
                    onChange={() => setIsSupervised(false)}
                    className="text-blue-600 focus:ring-blue-500"
                  />
                  <span>Unsupervised</span>
                </label>
              </div>
            </div>

            {isSupervised && (
              <div className="pt-2 border-t border-slate-200 dark:border-slate-700 flex items-center justify-between gap-4">
                <label className="text-xs text-slate-600 dark:text-slate-400">
                  Target Variable (y):
                </label>
                <input
                  type="text"
                  value={targetCol}
                  onChange={(e) => setTargetCol(e.target.value)}
                  placeholder="e.g. is_fraud or churn"
                  className="flex-1 max-w-[200px] text-xs px-3 py-1.5 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-800 dark:text-slate-200 focus:outline-none focus:ring-1 focus:ring-blue-500"
                />
              </div>
            )}
          </div>

          {/* Anti-Data Leakage Banner */}
          <div className="flex items-start gap-2.5 p-3 rounded-xl bg-emerald-50 dark:bg-emerald-950/30 border border-emerald-200 dark:border-emerald-800/50 text-emerald-900 dark:text-emerald-200 text-xs">
            <ShieldCheck className="w-5 h-5 text-emerald-600 dark:text-emerald-400 shrink-0 mt-0.5" />
            <div>
              <span className="font-semibold flex items-center gap-1">
                Strict Anti-Data Leakage Split: 80% Train / 20% Test
                <InfoTooltip topic="leakage" />
              </span>
              <p className="text-emerald-700 dark:text-emerald-300 text-[11px] mt-0.5 leading-relaxed">
                The dataset is partitioned before computing baseline statistics or transformation fits. Test partition remains strictly untouched until evaluation.
              </p>
            </div>
          </div>

          <div className="flex justify-end gap-2.5 pt-2">
            <button
              type="button"
              onClick={onClose}
              className="px-4 py-2 text-xs font-semibold text-slate-600 dark:text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800 rounded-xl transition-colors"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={isLoading}
              className="px-5 py-2 text-xs font-semibold text-white bg-blue-600 hover:bg-blue-700 active:scale-95 rounded-xl shadow-md transition-all flex items-center gap-2 disabled:opacity-50"
            >
              {isLoading ? (
                <>
                  <div className="w-3.5 h-3.5 border-2 border-white border-t-transparent rounded-full animate-spin" />
                  Analyzing & Partitioning...
                </>
              ) : (
                "Ingest & Analyze Dataset"
              )}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}

