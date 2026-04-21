const BRANCHES = [
  { key: "image", label: "Image Analysis" },
];

export default function ConfidenceChart({ scores }) {
  return (
    <div className="flex flex-col gap-3">
      {BRANCHES.map(({ key, label }) => {
        const score = scores?.[key];
        const pct = score != null ? Math.round(score * 100) : null;
        const isFake = score != null && score > 0.5;

        return (
          <div key={key} className="flex items-center gap-3">
            <span className="text-white/60 text-sm w-36 shrink-0">{label}</span>

            {pct != null ? (
              <>
                <div className="flex-1 h-2 bg-white/10 rounded-full overflow-hidden">
                  <div
                    className={`h-full rounded-full transition-all duration-700 ${
                      isFake ? "bg-red-500" : "bg-green-500"
                    }`}
                    style={{ width: `${pct}%` }}
                  />
                </div>
                <span
                  className={`text-sm font-mono w-10 text-right shrink-0 ${
                    isFake ? "text-red-400" : "text-green-400"
                  }`}
                >
                  {pct}%
                </span>
              </>
            ) : (
              <>
                <div className="flex-1 h-2 bg-white/10 rounded-full" />
                <span className="text-sm text-white/30 w-10 text-right shrink-0">N/A</span>
              </>
            )}
          </div>
        );
      })}
    </div>
  );
}
