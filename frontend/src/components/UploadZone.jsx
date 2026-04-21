import { useRef, useState } from "react";
import { Upload, FileImage, Loader2 } from "lucide-react";
import { analyzeImage } from "../api/client";

const ACCEPT = ".jpg,.jpeg,.png";

function getFileType(file) {
  if (file.type.startsWith("image/")) return "image";
  return "unknown";
}

function FileIcon({ type, className }) {
  if (type === "image") return <FileImage className={className} />;
  return <Upload className={className} />;
}

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export default function UploadZone({ onResult }) {
  const inputRef = useRef(null);
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [dragging, setDragging] = useState(false);

  function handleFile(f) {
    if (!f) return;
    setFile(f);
    setError(null);
    onResult(null);

    if (f.type.startsWith("image/")) {
      const url = URL.createObjectURL(f);
      setPreview(url);
    } else {
      setPreview(null);
    }
  }

  function onDrop(e) {
    e.preventDefault();
    setDragging(false);
    const f = e.dataTransfer.files[0];
    handleFile(f);
  }

  async function onAnalyze() {
    if (!file) return;
    setLoading(true);
    setError(null);

    try {
      const type = getFileType(file);
      if (type !== "image") throw new Error("Unsupported file type");
      let result = await analyzeImage(file);

      // Pass the original file preview URL alongside API result
      result._previewUrl = preview;
      result._fileType = type;
      onResult(result);
    } catch (err) {
      setError(err?.response?.data?.detail || err.message || "Analysis failed");
    } finally {
      setLoading(false);
    }
  }

  const type = file ? getFileType(file) : null;

  return (
    <div className="w-full max-w-2xl mx-auto">
      {/* Drop zone */}
      <div
        onClick={() => !file && inputRef.current?.click()}
        onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        className={`
          relative min-h-[400px] rounded-2xl border-2 border-dashed flex flex-col items-center justify-center gap-4 transition-all cursor-pointer
          ${dragging ? "border-indigo-400 bg-indigo-400/5" : "border-white/20 bg-[#131621] hover:border-indigo-400/50 hover:bg-[#131621]/80"}
          ${file ? "cursor-default" : ""}
        `}
      >
        <input
          ref={inputRef}
          type="file"
          accept={ACCEPT}
          className="hidden"
          onChange={(e) => handleFile(e.target.files[0])}
        />

        {!file ? (
          <>
            <div className="w-16 h-16 rounded-2xl bg-indigo-400/10 flex items-center justify-center">
              <Upload className="w-8 h-8 text-indigo-400" />
            </div>
            <div className="text-center">
              <p className="text-white font-medium text-lg">Drop your file here or click to browse</p>
              <p className="text-white/40 text-sm mt-1">JPG · PNG</p>
            </div>
          </>
        ) : (
          <div className="w-full p-6 flex flex-col items-center gap-4">
            {/* Image preview */}
            {preview && (
              <img
                src={preview}
                alt="Preview"
                className="max-h-48 rounded-xl object-contain border border-white/10"
              />
            )}

            {/* File info */}
            <div className="flex items-center gap-3 bg-white/5 px-4 py-3 rounded-xl w-full max-w-sm">
              <FileIcon type={type} className="w-5 h-5 text-indigo-400 shrink-0" />
              <div className="overflow-hidden">
                <p className="text-white text-sm font-medium truncate">{file.name}</p>
                <p className="text-white/40 text-xs">{formatBytes(file.size)}</p>
              </div>
              <span className="ml-auto text-xs px-2 py-0.5 rounded-full font-medium shrink-0 bg-sky-400/20 text-sky-400">
                {type?.toUpperCase()}
              </span>
            </div>

            {/* Change file link */}
            <button
              onClick={(e) => { e.stopPropagation(); setFile(null); setPreview(null); onResult(null); }}
              className="text-white/40 text-xs hover:text-white/70 transition-colors"
            >
              Choose a different file
            </button>
          </div>
        )}
      </div>

      {/* Error */}
      {error && (
        <p className="mt-3 text-red-400 text-sm text-center">{error}</p>
      )}

      {/* Analyze button */}
      <button
        onClick={onAnalyze}
        disabled={!file || loading}
        className={`
          mt-4 w-full py-3.5 rounded-xl font-semibold text-base transition-all
          ${!file || loading
            ? "bg-indigo-400/30 text-indigo-400/50 cursor-not-allowed"
            : "bg-indigo-500 hover:bg-indigo-400 text-white cursor-pointer"
          }
        `}
      >
        {loading ? (
          <span className="flex items-center justify-center gap-2">
            <Loader2 className="w-5 h-5 animate-spin" />
            Analyzing media with AI...
          </span>
        ) : (
          "Analyze"
        )}
      </button>
    </div>
  );
}
