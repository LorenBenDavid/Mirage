export default function Navbar() {
  return (
    <nav className="sticky top-0 z-50 bg-[#0a0c14] border-b border-white/10">
      <div className="max-w-5xl mx-auto px-6 py-4 flex items-center justify-between">
        <div className="flex items-center gap-2">
          <span className="text-indigo-400 text-2xl font-bold">◈</span>
          <span className="text-white text-xl font-bold tracking-tight">Mirage</span>
        </div>
        <a
          href="#"
          className="text-sm text-indigo-400 border border-indigo-400/50 px-4 py-1.5 rounded-lg hover:bg-indigo-400/10 transition-colors"
        >
          View on GitHub
        </a>
      </div>
    </nav>
  );
}
