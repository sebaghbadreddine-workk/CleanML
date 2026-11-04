import React from 'react';
import {
  FileSpreadsheet,
  Download,
  ShieldCheck,
  CheckCircle2,
  FileText,
  FileCheck2,
  Sparkles,
  Layers,
  ArrowDownToLine,
  Database
} from 'lucide-react';
import { toast } from 'sonner';

export default function TabExport({ sessionData, benchmarkData }) {
  const sessionId = sessionData?.session_id;

  const downloadFile = (url, fallbackName) => {
    try {
      const link = document.createElement('a');
      link.href = url;
      link.setAttribute('download', fallbackName);
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      toast.success(`Download started: ${fallbackName}`);
    } catch (err) {
      toast.error(`Download failed: ${err.message}`);
    }
  };

  return (
    <div className="space-y-6 animate-in fade-in duration-300">
      {/* 1. Header Banner (Deep Purple Theme) */}
      <div className="bg-gradient-to-br from-purple-500/10 via-purple-500/5 to-transparent border border-purple-300 dark:border-purple-900/60 rounded-3xl p-6 shadow-sm">
        <div className="flex items-center gap-3">
          <div className="p-2.5 rounded-2xl bg-purple-600 text-white shadow-md shadow-purple-600/25">
            <FileSpreadsheet className="w-5 h-5" />
          </div>
          <div>
            <h2 className="text-xl font-extrabold text-slate-900 dark:text-white">
              Safe Execution & Formatted Excel Export Studio
            </h2>
            <p className="text-xs text-slate-600 dark:text-slate-400 mt-0.5">
              Strict anti-data leakage pipeline execution and professional multi-sheet Excel audit workbook generation.
            </p>
          </div>
        </div>

        {/* Verification Checklist */}
        <div className="mt-5 grid grid-cols-1 sm:grid-cols-3 gap-3">
          <div className="p-3 rounded-2xl bg-white dark:bg-slate-900 border border-purple-200 dark:border-purple-900/40 text-xs flex items-center gap-2.5">
            <CheckCircle2 className="w-4 h-4 text-purple-600 dark:text-purple-400 shrink-0" />
            <div>
              <div className="font-bold text-slate-800 dark:text-slate-200">80% Train Fit Only</div>
              <div className="text-[10px] text-slate-400">Zero test leakage guaranteed</div>
            </div>
          </div>

          <div className="p-3 rounded-2xl bg-white dark:bg-slate-900 border border-purple-200 dark:border-purple-900/40 text-xs flex items-center gap-2.5">
            <CheckCircle2 className="w-4 h-4 text-purple-600 dark:text-purple-400 shrink-0" />
            <div>
              <div className="font-bold text-slate-800 dark:text-slate-200">OpenPyXL Styled</div>
              <div className="text-[10px] text-slate-400">Dark Navy fills & conditional colors</div>
            </div>
          </div>

          <div className="p-3 rounded-2xl bg-white dark:bg-slate-900 border border-purple-200 dark:border-purple-900/40 text-xs flex items-center gap-2.5">
            <CheckCircle2 className="w-4 h-4 text-purple-600 dark:text-purple-400 shrink-0" />
            <div>
              <div className="font-bold text-slate-800 dark:text-slate-200">Audited Transformations</div>
              <div className="text-[10px] text-slate-400">Feature-by-feature traceability</div>
            </div>
          </div>
        </div>
      </div>

      {/* 2. Download Options Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        {/* Advanced OpenPyXL Excel Audit Report */}
        <div className="bg-white dark:bg-slate-900 border-2 border-purple-300 dark:border-purple-800/80 rounded-3xl p-6 shadow-md flex flex-col justify-between space-y-4 relative overflow-hidden">
          <div className="absolute top-0 right-0 px-3 py-1 bg-purple-600 text-white text-[10px] font-bold rounded-bl-xl tracking-wider uppercase">
            Mandatory CDC Deliverable
          </div>

          <div className="space-y-3">
            <div className="p-3 rounded-2xl bg-purple-50 dark:bg-purple-950/50 text-purple-600 dark:text-purple-300 w-fit">
              <FileSpreadsheet className="w-8 h-8" />
            </div>

            <div>
              <h3 className="text-base font-bold text-slate-900 dark:text-white">
                Advanced Styled Audit Report (.xlsx)
              </h3>
              <p className="text-xs text-slate-500 dark:text-slate-400 mt-1 leading-relaxed">
                Generated via OpenPyXL with 4 formatted sheets:
              </p>
              <ul className="text-xs text-slate-600 dark:text-slate-300 space-y-1 mt-2 list-disc list-inside">
                <li><strong>Sheet 1: Executive Summary</strong> (Hygiene & metadata)</li>
                <li><strong>Sheet 2: Feature-by-Feature Audit</strong> (Dark Navy `#1E293B` headers, conditional red highlight for missing &gt; 20%, green for clean)</li>
                <li><strong>Sheet 3: Model Benchmark Lift</strong> (Raw vs Cleaned comparison)</li>
                <li><strong>Sheet 4: Descriptive Statistics</strong> (Full parametric summary)</li>
              </ul>
            </div>
          </div>

          <button
            onClick={() => downloadFile(`/api/session/${sessionId}/export/excel`, `Audit_Report_${sessionData?.name}.xlsx`)}
            className="w-full py-3 px-4 rounded-2xl bg-purple-600 hover:bg-purple-700 active:scale-95 text-white font-bold text-xs shadow-lg shadow-purple-600/25 flex items-center justify-center gap-2 transition-all"
          >
            <ArrowDownToLine className="w-4 h-4" />
            Download Formatted Excel Audit Workbook (.xlsx)
          </button>
        </div>

        {/* Cleaned Train & Test Datasets */}
        <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-3xl p-6 shadow-sm flex flex-col justify-between space-y-4">
          <div className="space-y-3">
            <div className="p-3 rounded-2xl bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-300 w-fit">
              <Database className="w-8 h-8" />
            </div>

            <div>
              <h3 className="text-base font-bold text-slate-900 dark:text-white">
                Export Cleaned Machine Learning Datasets
              </h3>
              <p className="text-xs text-slate-500 dark:text-slate-400 mt-1 leading-relaxed">
                Download the transformed, leakage-free partitions ready for model training and production inference.
              </p>
            </div>

            <div className="space-y-2 pt-2">
              {/* Train set download */}
              <div className="p-3 rounded-xl border border-slate-100 dark:border-slate-800 bg-slate-50/50 dark:bg-slate-800/40 flex items-center justify-between">
                <div>
                  <div className="font-semibold text-xs text-slate-800 dark:text-slate-200">
                    Cleaned Training Partition (80%)
                  </div>
                  <div className="text-[10px] text-slate-400">
                    {sessionData?.train_rows} rows • Full feature transformations applied
                  </div>
                </div>

                <div className="flex gap-1.5">
                  <button
                    onClick={() => downloadFile(`/api/session/${sessionId}/export/data?partition=train&format=csv`, `${sessionData?.name}_train.csv`)}
                    className="px-2.5 py-1 text-[11px] font-semibold rounded-lg bg-white dark:bg-slate-700 border border-slate-200 dark:border-slate-600 hover:bg-slate-50 dark:hover:bg-slate-600 text-slate-700 dark:text-slate-200"
                  >
                    CSV
                  </button>
                  <button
                    onClick={() => downloadFile(`/api/session/${sessionId}/export/data?partition=train&format=excel`, `${sessionData?.name}_train.xlsx`)}
                    className="px-2.5 py-1 text-[11px] font-semibold rounded-lg bg-white dark:bg-slate-700 border border-slate-200 dark:border-slate-600 hover:bg-slate-50 dark:hover:bg-slate-600 text-slate-700 dark:text-slate-200"
                  >
                    Excel
                  </button>
                </div>
              </div>

              {/* Test set download */}
              <div className="p-3 rounded-xl border border-slate-100 dark:border-slate-800 bg-slate-50/50 dark:bg-slate-800/40 flex items-center justify-between">
                <div>
                  <div className="font-semibold text-xs text-slate-800 dark:text-slate-200">
                    Cleaned Testing Partition (20%)
                  </div>
                  <div className="text-[10px] text-slate-400">
                    {sessionData?.test_rows} rows • Evaluated with fitted train parameters
                  </div>
                </div>

                <div className="flex gap-1.5">
                  <button
                    onClick={() => downloadFile(`/api/session/${sessionId}/export/data?partition=test&format=csv`, `${sessionData?.name}_test.csv`)}
                    className="px-2.5 py-1 text-[11px] font-semibold rounded-lg bg-white dark:bg-slate-700 border border-slate-200 dark:border-slate-600 hover:bg-slate-50 dark:hover:bg-slate-600 text-slate-700 dark:text-slate-200"
                  >
                    CSV
                  </button>
                  <button
                    onClick={() => downloadFile(`/api/session/${sessionId}/export/data?partition=test&format=excel`, `${sessionData?.name}_test.xlsx`)}
                    className="px-2.5 py-1 text-[11px] font-semibold rounded-lg bg-white dark:bg-slate-700 border border-slate-200 dark:border-slate-600 hover:bg-slate-50 dark:hover:bg-slate-600 text-slate-700 dark:text-slate-200"
                  >
                    Excel
                  </button>
                </div>
              </div>
            </div>
          </div>

          <div className="text-[11px] text-slate-400 text-center">
            Files are streamed directly with standard Content-Disposition attachments.
          </div>
        </div>
      </div>
    </div>
  );
}

