import ConfidenceChart from "./ConfidenceChart";

export default function ResultCard({ result }) {
  const isFake = result.verdict === "FAKE";
  const confidencePct = Math.round(result.confidence * 100);

  return (
    <div className="w-full max-w-2xl mx-auto mt-8 animate-fade-in">
      {/* Verdict banner */}
      <div
        className={`rounded-xl px-6 py-4 border mb-4 flex items-center justify-between ${
          isFake
            ? "bg-red-900/40 border-red-500"
            : "bg-green-900/40 border-green-500"
        }`}
      >
        <span className={`text-lg font-bold ${isFake ? "text-red-400" : "text-green-400"}`}>
          {isFake ? "⚠ FAKE DETECTED" : "✅ AUTHENTIC"}
        </span>
        <span className={`text-2xl font-mono font-bold ${isFake ? "text-red-300" : "text-green-300"}`}>
          {confidencePct}%
        </span>
      </div>

      {/* Media grid */}
      <div className="bg-[#131621] rounded-2xl p-5 border border-white/10 mb-4">
        <div className="grid grid-cols-2 gap-4">
          {/* Original */}
          <div>
            <p className="text-white/50 text-xs mb-2 uppercase tracking-widest">Original</p>
            {result._previewUrl ? (
              <img
                src={result._previewUrl}
                alt="Original"
                className="w-full rounded-xl object-cover border border-white/10 max-h-48"
              />
            ) : (
              <div className="w-full h-48 rounded-xl bg-white/5 border border-white/10 flex items-center justify-center">
                <span className="text-white/30 text-sm">
                  {result._fileType === "video" ? "Video file" : "Audio file"}
                </span>
              </div>
            )}
          </div>

          {/* Heatmap */}
          <div>
            <p className="text-white/50 text-xs mb-2 uppercase tracking-widest">AI Suspicion Map</p>
            {result.heatmap_b64 ? (
              <img
                src={result.heatmap_b64}
                alt="Grad-CAM heatmap"
                className="w-full rounded-xl object-cover border border-white/10 max-h-48"
              />
            ) : (
              <div className="w-full h-48 rounded-xl bg-white/5 border border-white/10 flex items-center justify-center">
                <span className="text-white/30 text-sm">No heatmap</span>
              </div>
            )}
            {/* Legend */}
            <div className="flex items-center gap-3 mt-2">
              <span className="flex items-center gap-1 text-xs text-white/40">
                <span className="w-3 h-3 rounded-full bg-red-500 inline-block" />
                Suspicious
              </span>
              <span className="flex items-center gap-1 text-xs text-white/40">
                <span className="w-3 h-3 rounded-full bg-sky-400 inline-block" />
                Normal
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* Confidence chart + explanation */}
      <div className="bg-[#131621] rounded-2xl p-5 border border-white/10">
        <p className="text-white/50 text-xs uppercase tracking-widest mb-4">Branch Scores</p>
        <ConfidenceChart scores={result.scores} />

        {result.explanation && (
          <p className="mt-5 text-white/50 text-sm leading-relaxed border-t border-white/10 pt-4">
            {result.explanation}
          </p>
        )}
      </div>
    </div>
  );
}
