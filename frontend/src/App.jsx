import { useState } from "react";
import Navbar from "./components/Navbar";
import UploadZone from "./components/UploadZone";
import ResultCard from "./components/ResultCard";

export default function App() {
  const [result, setResult] = useState(null);

  return (
    <div className="min-h-screen bg-[#0a0c14] text-white">
      <Navbar />

      <main className="max-w-5xl mx-auto px-6 py-16">
        {/* Hero */}
        <div className="text-center mb-14">
          <h1 className="text-6xl font-extrabold tracking-tight text-white mb-4">
            Mirage
          </h1>
          <p className="text-white/60 text-xl max-w-xl mx-auto leading-relaxed">
            See through the illusion.{" "}
            <span className="text-white/90">Detect AI-generated media in seconds.</span>
          </p>

          {/* Tech badges */}
          <div className="flex items-center justify-center gap-3 mt-6 flex-wrap">
            {["PyTorch", "EfficientNet-B4", "Grad-CAM XAI"].map((badge) => (
              <span
                key={badge}
                className="text-xs text-indigo-300 bg-indigo-400/10 border border-indigo-400/20 px-3 py-1 rounded-full"
              >
                {badge}
              </span>
            ))}
          </div>
        </div>

        {/* Upload */}
        <UploadZone onResult={setResult} />

        {/* Result */}
        {result && <ResultCard result={result} />}
      </main>

      <footer className="text-center text-white/20 text-sm pb-8 mt-16">
        Mirage · Built for portfolio purposes only · Not for production use
      </footer>
    </div>
  );
}
