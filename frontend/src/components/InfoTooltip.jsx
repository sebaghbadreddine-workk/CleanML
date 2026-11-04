import React, { useState } from 'react';
import { HelpCircle } from 'lucide-react';

export const TOOLTIP_EXPLANATIONS = {
  skewness: {
    title: "Skewness (Asymmetry)",
    desc: "Measures asymmetry of the distribution around its mean. A skewness between -0.5 and 0.5 is approximately symmetric. Values > 1.0 or < -1.0 indicate highly skewed data requiring logarithmic, power, or Robust scaling."
  },
  kurtosis: {
    title: "Kurtosis (Tail Heaviness)",
    desc: "Measures extreme values in the tails compared to a normal distribution (excess kurtosis = 0). High positive kurtosis flags heavy tails and severe outlier presence."
  },
  iqr: {
    title: "IQR (Interquartile Range)",
    desc: "IQR = Q3 - Q1 (the middle 50% spread). Tukey's rule flags data points outside [Q1 - 1.5×IQR, Q3 + 1.5×IQR] as statistical outliers."
  },
  zscore: {
    title: "Z-Score (|Z| > 3)",
    desc: "Measures distance from the mean in standard deviations. Points with |Z| > 3 represent extreme tail deviations (<0.3% probability under a Gaussian assumption)."
  },
  leakage: {
    title: "Data Leakage Prevention",
    desc: "Statistical parameters (mean, median, scalers, target encoders) MUST only be learned ('fit') on the 80% training set. Applying them to the 20% test set evaluates realistic unseen generalization."
  },
  target_encoding: {
    title: "Target Encoding",
    desc: "Replaces high-cardinality categories with the expected target value. Requires smoothing and cross-fold regularization to prevent target leakage into the feature space."
  },
  robust_scaler: {
    title: "RobustScaler",
    desc: "Scales features using median and Interquartile Range (IQR = Q3 - Q1). Unlike StandardScaler, it does not get distorted by extreme outliers or heavy-tailed distributions."
  }
};

export default function InfoTooltip({ topic, label, className = "" }) {
  const [open, setOpen] = useState(false);
  const info = TOOLTIP_EXPLANATIONS[topic] || { title: label || "Info", desc: "Statistical definition." };

  return (
    <div className={`relative inline-flex items-center gap-1 group ${className}`}>
      {label && <span>{label}</span>}
      <button
        type="button"
        onClick={() => setOpen(!open)}
        onMouseEnter={() => setOpen(true)}
        onMouseLeave={() => setOpen(false)}
        className="text-slate-400 hover:text-slate-600 dark:hover:text-slate-200 transition-colors focus:outline-none"
        aria-label={`Info about ${info.title}`}
      >
        <HelpCircle className="w-3.5 h-3.5" />
      </button>

      {open && (
        <div className="absolute z-50 bottom-full left-1/2 -translate-x-1/2 mb-2 w-64 p-3 bg-slate-900 text-slate-100 dark:bg-slate-800 dark:text-slate-100 text-xs rounded-lg shadow-xl border border-slate-700 pointer-events-none animate-in fade-in duration-150">
          <div className="font-semibold text-sky-400 dark:text-sky-300 mb-1 flex items-center gap-1">
            <span>ℹ️</span> {info.title}
          </div>
          <p className="leading-relaxed text-slate-300">{info.desc}</p>
          <div className="absolute top-full left-1/2 -translate-x-1/2 border-4 border-transparent border-t-slate-900 dark:border-t-slate-800" />
        </div>
      )}
    </div>
  );
}

