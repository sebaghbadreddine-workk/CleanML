import React, { useState, useEffect } from 'react';
import {
  Database,
  BarChart2,
  Wand2,
  Hammer,
  Trophy,
  FileSpreadsheet,
  Moon,
  Sun,
  ShieldCheck,
  UploadCloud,
  ChevronRight,
  Info
} from 'lucide-react';
import { Toaster, toast } from 'sonner';
import { motion, AnimatePresence } from 'framer-motion';

import UploadModal from './components/UploadModal';
import TabEDA from './components/TabEDA';
import TabPreprocessing from './components/TabPreprocessing';
import TabBuild from './components/TabBuild';
import TabBenchmark from './components/TabBenchmark';
import TabExport from './components/TabExport';

export default function App() {
  const [activeTab, setActiveTab] = useState('eda');
  const [isModalOpen, setIsModalOpen] = useState(false);
  const [sessionData, setSessionData] = useState(null);
  const [benchmarkData, setBenchmarkData] = useState(null);
  const [isDark, setIsDark] = useState(false);
  const [prepVersion, setPrepVersion] = useState(0);
  const [buildMode, setBuildMode] = useState('guided');
  const [advancedDraft, setAdvancedDraft] = useState(null);

  // Initialize Dark / Light mode
  useEffect(() => {
    const savedTheme = localStorage.getItem('theme');
    const prefersDark = window.matchMedia('(prefers-color-scheme: dark)').matches;
    if (savedTheme === 'dark' || (!savedTheme && prefersDark)) {
      setIsDark(true);
      document.documentElement.classList.add('dark');
    } else {
      setIsDark(false);
      document.documentElement.classList.remove('dark');
    }
  }, []);

  const toggleTheme = () => {
    if (isDark) {
      document.documentElement.classList.remove('dark');
      localStorage.setItem('theme', 'light');
      setIsDark(false);
    } else {
      document.documentElement.classList.add('dark');
      localStorage.setItem('theme', 'dark');
      setIsDark(true);
    }
  };

  // Auto-load bank_fraud on initial start for instant demo
  useEffect(() => {
    const initDefaultSession = async () => {
      try {
        const formData = new FormData();
        formData.append('sample_id', 'bank_fraud');
        formData.append('is_supervised', 'true');
        formData.append('target_col', 'is_fraud');

        const res = await fetch('/api/upload', {
          method: 'POST',
          body: formData,
        });
        if (res.ok) {
          const data = await res.json();
          setSessionData(data);
        } else {
          setIsModalOpen(true);
        }
      } catch (err) {
        setIsModalOpen(true);
      }
    };
    initDefaultSession();
  }, []);

  const handlePipelineApplied = (data) => {
    setPrepVersion((v) => v + 1);
  };

  const tabs = [
    {
      id: 'eda',
      label: '1. Understand (EDA)',
      shortLabel: 'EDA',
      icon: BarChart2,
      color: 'text-sky-600 dark:text-sky-400',
      activeBg: 'bg-sky-500/10 dark:bg-sky-950/40 border-sky-500 text-sky-700 dark:text-sky-300',
      badge: 'Ocean Blue',
    },
    {
      id: 'preprocessing',
      label: '2. Prepare (Clean)',
      shortLabel: 'Prepare',
      icon: Wand2,
      color: 'text-emerald-600 dark:text-emerald-400',
      activeBg: 'bg-emerald-500/10 dark:bg-emerald-950/40 border-emerald-500 text-emerald-700 dark:text-emerald-300',
      badge: 'Emerald Green',
    },
    {
      id: 'build',
      label: '3. Build (ML Studio)',
      shortLabel: 'Build',
      icon: Hammer,
      color: 'text-indigo-600 dark:text-indigo-400',
      activeBg: 'bg-indigo-500/10 dark:bg-indigo-950/40 border-indigo-500 text-indigo-700 dark:text-indigo-300',
      badge: 'Indigo V2',
    },
    {
      id: 'benchmark',
      label: '4. Benchmark (V1)',
      shortLabel: 'Benchmark',
      icon: Trophy,
      color: 'text-amber-600 dark:text-amber-400',
      activeBg: 'bg-amber-500/10 dark:bg-amber-950/40 border-amber-500 text-amber-700 dark:text-amber-300',
      badge: 'Amber',
    },
    {
      id: 'export',
      label: '5. Export & Audit',
      shortLabel: 'Export',
      icon: FileSpreadsheet,
      color: 'text-purple-600 dark:text-purple-400',
      activeBg: 'bg-purple-500/10 dark:bg-purple-950/40 border-purple-500 text-purple-700 dark:text-purple-300',
      badge: 'Deep Purple',
    },
  ];

  return (
    <div className="min-h-screen bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100 flex flex-col transition-colors duration-200">
      <Toaster position="top-right" richColors />

      {/* Top Navigation Header */}
      <header className="sticky top-0 z-40 bg-white/80 dark:bg-slate-900/80 backdrop-blur-md border-b border-slate-200 dark:border-slate-800">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between gap-4">
          {/* Logo & Subtitle */}
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-2xl bg-gradient-to-tr from-blue-600 via-emerald-500 to-purple-600 flex items-center justify-center shadow-md shadow-blue-500/20 text-white font-black text-lg">
              DS
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="font-extrabold text-sm sm:text-base tracking-tight text-slate-900 dark:text-white">
                  AutoDataPrep <span className="text-blue-600 dark:text-blue-400">Studio</span>
                </span>
                <span className="hidden sm:inline-flex text-[10px] font-bold px-2 py-0.5 rounded-full bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300 border border-slate-200 dark:border-slate-700">
                  v1.0 Generic ML
                </span>
              </div>
              <p className="text-[11px] text-slate-400 dark:text-slate-500 hidden sm:block">
                Automated EDA • Anti-Data Leakage Preprocessing • Live ML Lift Benchmark
              </p>
            </div>
          </div>

          {/* Active Session & Actions */}
          <div className="flex items-center gap-3">
            {sessionData && (
              <div className="hidden md:flex items-center gap-2 px-3 py-1.5 rounded-xl bg-slate-100 dark:bg-slate-800/60 border border-slate-200 dark:border-slate-700 text-xs">
                <ShieldCheck className="w-4 h-4 text-emerald-500" />
                <span className="font-semibold text-slate-700 dark:text-slate-300 truncate max-w-[140px]">
                  {sessionData.name}
                </span>
                <span className="text-slate-400">•</span>
                <span className="text-slate-500 dark:text-slate-400 font-mono text-[11px]">
                  Train: {sessionData.train_rows} | Test: {sessionData.test_rows}
                </span>
                {sessionData.target_col && (
                  <>
                    <span className="text-slate-400">•</span>
                    <span className="font-mono text-sky-600 dark:text-sky-400 font-bold text-[11px]">
                      y: {sessionData.target_col}
                    </span>
                  </>
                )}
              </div>
            )}

            <button
              onClick={() => setIsModalOpen(true)}
              className="px-3.5 py-1.5 rounded-xl border border-slate-300 dark:border-slate-700 hover:border-blue-500 hover:text-blue-600 dark:hover:text-blue-400 text-xs font-semibold flex items-center gap-1.5 transition-all bg-white dark:bg-slate-900 shadow-sm"
            >
              <UploadCloud className="w-4 h-4 text-blue-500" />
              <span className="hidden sm:inline">Change Dataset</span>
              <span className="sm:hidden">Upload</span>
            </button>

            {/* Dark/Light Mode Toggle */}
            <button
              onClick={toggleTheme}
              className="p-2 rounded-xl border border-slate-200 dark:border-slate-800 hover:bg-slate-100 dark:hover:bg-slate-800 text-slate-600 dark:text-slate-400 transition-colors"
              aria-label="Toggle Theme"
            >
              {isDark ? <Sun className="w-4 h-4 text-amber-400" /> : <Moon className="w-4 h-4 text-slate-600" />}
            </button>
          </div>
        </div>

        {/* Thematic Tabs Navigation Bar */}
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 flex overflow-x-auto gap-2 py-2 no-scrollbar">
          {tabs.map((tab) => {
            const Icon = tab.icon;
            const isActive = activeTab === tab.id;

            return (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id)}
                className={`flex items-center gap-2 px-4 py-2 rounded-xl text-xs font-semibold transition-all whitespace-nowrap border ${
                  isActive
                    ? `${tab.activeBg} font-bold shadow-sm`
                    : 'border-transparent text-slate-500 dark:text-slate-400 hover:text-slate-800 dark:hover:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800/50'
                }`}
              >
                <Icon className={`w-4 h-4 ${tab.color}`} />
                <span className="hidden sm:inline">{tab.label}</span>
                <span className="sm:hidden">{tab.shortLabel}</span>
              </button>
            );
          })}
        </div>
      </header>

      {/* Main Content Area */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-6">
        <AnimatePresence mode="wait">
          <motion.div
            key={activeTab}
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -8 }}
            transition={{ duration: 0.18 }}
          >
            {activeTab === 'eda' && <TabEDA sessionData={sessionData} />}
            {activeTab === 'preprocessing' && (
              <TabPreprocessing
                sessionData={sessionData}
                onPipelineApplied={handlePipelineApplied}
              />
            )}
            {activeTab === 'build' && (
              <TabBuild
                sessionData={sessionData}
                prepVersion={prepVersion}
                buildMode={buildMode}
                onChangeBuildMode={setBuildMode}
                advancedDraft={advancedDraft}
                onChangeAdvancedDraft={setAdvancedDraft}
              />
            )}
            {activeTab === 'benchmark' && (
              <TabBenchmark
                sessionData={sessionData}
                benchmarkData={benchmarkData}
                onBenchmarkRun={(data) => setBenchmarkData(data)}
              />
            )}
            {activeTab === 'export' && (
              <TabExport sessionData={sessionData} benchmarkData={benchmarkData} />
            )}
          </motion.div>
        </AnimatePresence>
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-200 dark:border-slate-800 py-4 bg-white/50 dark:bg-slate-900/50 text-[11px] text-slate-400 text-center">
        Generic Data Preprocessing, Cleaning & ML Evaluation Web Application • TP Data Science S3
      </footer>

      {/* Dataset Upload Modal */}
      <UploadModal
        isOpen={isModalOpen}
        onClose={() => setIsModalOpen(false)}
        onSessionReady={(data) => {
          setSessionData(data);
          setBenchmarkData(null);
          setAdvancedDraft(null);
          setPrepVersion(0);
          setActiveTab('eda');
        }}
      />
    </div>
  );
}
