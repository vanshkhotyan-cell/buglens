"use client";

import { useState } from "react";

type ReplayItem = {
  family: string;
  predicted_expression: string | null;
  predicted_latex?: string | null;
  trace_steps?: string[];
  matches_student: boolean;
};

type DiagnoseResponse = {
  action: "TEACH" | "PROBE" | "ABSTAIN" | string;
  target_bug: string | null;
  confidence: number;
  reason: string;
  posterior: Record<string, number>;
  replays: ReplayItem[];
};

const PRESETS = [
  { label: "Fraction Add", expr: "1/2 + 1/3", ans: "2/5" },
  { label: "Binomial Expand", expr: "(x + 3)*(x + 3)", ans: "x^2 + 9" },
  { label: "Order of Ops", expr: "2 + 3 * 4", ans: "20" },
  { label: "Unary Minus", expr: "3 - (x - 5)", ans: "3 - x - 5" },
  { label: "Transposition Sign", expr: "x + 5 = 12", ans: "17" },
  { label: "Out-of-Scope Abstain", expr: "sqrt(16 + 9)", ans: "7" },
];

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000";

export default function Home() {
  const [expression, setExpression] = useState("1/2 + 1/3");
  const [studentAnswer, setStudentAnswer] = useState("2/5");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<DiagnoseResponse | null>(null);

  async function runDiagnosis(expr = expression, ans = studentAnswer) {
    setLoading(true);
    setError(null);
    try {
      const res = await fetch(`${API_BASE}/api/v1/diagnose`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ expression: expr, student_answer: ans }),
      });
      if (!res.ok) throw new Error(`API error (${res.status})`);
      const data: DiagnoseResponse = await res.json();
      setResult(data);
    } catch (err) {
      setError(
        err instanceof Error
          ? `${err.message} — start FastAPI via: uvicorn buglens.api:app --reload`
          : "Request failed"
      );
    } finally {
      setLoading(false);
    }
  }

  const badgeColor =
    result?.action === "TEACH"
      ? "bg-emerald-500/15 text-emerald-300 border-emerald-500/40"
      : result?.action === "PROBE"
      ? "bg-amber-500/15 text-amber-300 border-amber-500/40"
      : "bg-slate-700/60 text-slate-300 border-slate-500/40";

  return (
    <main className="min-h-screen bg-slate-950 text-slate-100 px-6 py-10">
      <div className="max-w-4xl mx-auto space-y-8">
        <header className="space-y-2 border-b border-slate-800 pb-6">
          <div className="inline-flex items-center gap-2 rounded-full border border-cyan-500/30 bg-cyan-500/10 px-3 py-1 text-xs font-medium text-cyan-300">
            4th Place · IIT Bombay Techfest Perceptron Hackathon · Symbolic + Bayesian Engine
          </div>
          <h1 className="text-3xl font-bold tracking-tight">BugLens Diagnostic Console</h1>
          <p className="text-sm text-slate-400">
            Zero-evaluation AST symbolic replay with Bayesian posterior diagnosis and selective abstention.
          </p>
        </header>

        <section className="rounded-2xl border border-slate-800 bg-slate-900/70 p-6 space-y-5">
          <div className="flex flex-wrap gap-2">
            {PRESETS.map((p) => (
              <button
                key={p.label}
                type="button"
                onClick={() => {
                  setExpression(p.expr);
                  setStudentAnswer(p.ans);
                  void runDiagnosis(p.expr, p.ans);
                }}
                className="rounded-lg border border-slate-700 bg-slate-800/80 px-3 py-1.5 text-xs font-medium text-slate-200 hover:border-cyan-400 hover:text-cyan-300 transition"
              >
                {p.label}
              </button>
            ))}
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <label className="space-y-1.5">
              <span className="text-xs font-medium text-slate-400">Math Problem / Expression</span>
              <input
                value={expression}
                onChange={(e) => setExpression(e.target.value)}
                className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2.5 font-mono text-sm text-white focus:border-cyan-400 focus:outline-none"
                placeholder="e.g. 1/2 + 1/3"
              />
            </label>
            <label className="space-y-1.5">
              <span className="text-xs font-medium text-slate-400">Student Attempt</span>
              <input
                value={studentAnswer}
                onChange={(e) => setStudentAnswer(e.target.value)}
                className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2.5 font-mono text-sm text-white focus:border-cyan-400 focus:outline-none"
                placeholder="e.g. 2/5"
              />
            </label>
          </div>

          <button
            type="button"
            disabled={loading}
            onClick={() => void runDiagnosis()}
            className="rounded-xl bg-cyan-500 px-5 py-2.5 text-sm font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-50 transition"
          >
            {loading ? "Running Symbolic Replay..." : "Diagnose Misconception"}
          </button>

          {error && (
            <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-xs text-rose-300">
              {error}
            </div>
          )}
        </section>

        {result && (
          <section className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-6 space-y-4">
              <div className="flex items-center justify-between">
                <span className="text-xs uppercase tracking-wider text-slate-400">Policy Decision</span>
                <span className={`rounded-full border px-3 py-1 text-xs font-semibold ${badgeColor}`}>
                  {result.action}
                </span>
              </div>

              <div>
                <div className="text-xs text-slate-400">Diagnosed Misconception</div>
                <div className="text-xl font-bold font-mono text-white mt-0.5">
                  {result.target_bug ?? "Abstained (Out of Scope / Low Confidence)"}
                </div>
                <div className="text-xs text-slate-400 mt-1">
                  Confidence: <span className="text-cyan-300 font-semibold">{(result.confidence * 100).toFixed(1)}%</span>
                </div>
              </div>

              {Object.keys(result.posterior).length > 0 && (
                <div className="space-y-2 pt-2 border-t border-slate-800">
                  <div className="text-xs font-medium text-slate-400">Bayesian Posterior Distribution</div>
                  {Object.entries(result.posterior).map(([family, prob]) => (
                    <div key={family} className="space-y-1">
                      <div className="flex justify-between text-xs font-mono">
                        <span className="text-slate-300">{family}</span>
                        <span className="text-slate-400">{(prob * 100).toFixed(1)}%</span>
                      </div>
                      <div className="h-1.5 rounded-full bg-slate-800 overflow-hidden">
                        <div
                          className="h-full bg-cyan-400 rounded-full"
                          style={{ width: `${Math.min(100, Math.round(prob * 100))}%` }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>

            <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-6 space-y-4">
              <div className="text-xs uppercase tracking-wider text-slate-400">Symbolic AST Replay Trace</div>
              {result.replays.filter((r) => r.matches_student).length === 0 ? (
                <p className="text-sm text-slate-400">
                  {result.reason || "No symbolic bug operator reproduced the student answer."}
                </p>
              ) : (
                result.replays
                  .filter((r) => r.matches_student)
                  .map((r) => (
                    <div key={r.family} className="space-y-2 rounded-xl border border-slate-800 bg-slate-950/80 p-4">
                      <div className="text-xs font-mono text-cyan-300">Matched Rule: {r.family}</div>
                      <ol className="list-decimal list-inside space-y-1 text-xs text-slate-300">
                        {(r.trace_steps ?? []).map((step, i) => (
                          <li key={i}>{step}</li>
                        ))}
                      </ol>
                    </div>
                  ))
              )}
            </div>
          </section>
        )}
      </div>
    </main>
  );
}
