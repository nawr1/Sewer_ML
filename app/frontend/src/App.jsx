import React, { useState, useEffect } from 'react';
import axios from 'axios';
import { 
  Upload, X, ShieldAlert, CheckCircle, FileSearch, Info, Search, 
  History, BarChart3, Activity, AlertTriangle, Clock, Database
} from 'lucide-react';

const API_URL = "http://localhost:8000";

export default function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [models, setModels] = useState([]);
  const [selectedModel, setSelectedModel] = useState("");
  
  const [history, setHistory] = useState(() => {
    const saved = localStorage.getItem("sewer_ai_history");
    return saved ? JSON.parse(saved) : [];
  });

  useEffect(() => {
    localStorage.setItem("sewer_ai_history", JSON.stringify(history));
  }, [history]);

  useEffect(() => {
    axios.get(`${API_URL}/models`).then(res => {
      setModels(res.data.available_models);
      if (res.data.available_models.length > 0) setSelectedModel(res.data.available_models[0]);
    });
  }, []);

  const handleFile = (e) => {
    const f = e.target.files[0];
    if (f) {
      setFile(f);
      setPreview(URL.createObjectURL(f));
      setResult(null);
    }
  };

  const analyzeImage = async () => {
    setLoading(true);
    const formData = new FormData();
    formData.append('file', file);
    try {
      const res = await axios.post(`${API_URL}/predict?model_type=${selectedModel}`, formData);
      
      const analysisResult = {
        ...res.data,
        id: Date.now(),
        fileName: file.name,
        date: new Date().toLocaleString(),
        engine: selectedModel
      };

      setResult(analysisResult);
      setHistory(prev => [analysisResult, ...prev].slice(0, 10));
      
    } catch (err) { 
      alert("Error analyzing image. Make sure the backend is running."); 
    }
    setLoading(false);
  };

  const stats = {
    total: history.length,
    defects: history.filter(h => h.status === 'defect').length,
    healthy: history.filter(h => h.status === 'normal').length,
    avgConfidence: history.length 
      ? (history.reduce((acc, curr) => acc + curr.stage1_confidence, 0) / history.length * 100).toFixed(1)
      : 0
  };

  return (
    <div className="min-h-screen bg-slate-50 font-sans text-slate-900 pb-20">
      <nav className="bg-white border-b border-slate-200 px-8 py-4 flex justify-between items-center sticky top-0 z-50">
        <div className="flex items-center gap-2 text-emerald-600 font-bold text-xl uppercase tracking-tight">
          <Activity size={24} strokeWidth={2.5} />
          <span>SewerAI <span className="text-slate-400 font-light italic text-sm capitalize">Decision Support</span></span>
        </div>
        <div className="flex items-center gap-4">
            <div className="text-[10px] bg-slate-100 px-3 py-1 rounded-full font-bold text-slate-500 uppercase tracking-widest">
                System Status: <span className="text-emerald-500">Online</span>
            </div>
        </div>
      </nav>

      <main className="max-w-7xl mx-auto px-4 mt-8 space-y-8">
        
        
        <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
          {[
            { label: "Analyses", val: stats.total, icon: <Database size={20}/>, color: "text-blue-600", bg: "bg-blue-50" },
            { label: "Defects", val: stats.defects, icon: <AlertTriangle size={20}/>, color: "text-red-600", bg: "bg-red-50" },
            { label: "Healthy", val: stats.healthy, icon: <CheckCircle size={20}/>, color: "text-emerald-600", bg: "bg-emerald-50" },
            { label: "Avg Conf.", val: stats.avgConfidence + "%", icon: <BarChart3 size={20}/>, color: "text-purple-600", bg: "bg-purple-50" },
          ].map((item, i) => (
            <div key={i} className="bg-white p-5 rounded-2xl border border-slate-100 shadow-sm flex items-center gap-4">
              <div className={`p-3 rounded-xl ${item.bg} ${item.color}`}>{item.icon}</div>
              <div>
                <p className="text-[10px] font-black text-slate-400 uppercase tracking-widest">{item.label}</p>
                <p className="text-xl font-black text-slate-800">{item.val}</p>
              </div>
            </div>
          ))}
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
          <div className="bg-white rounded-3xl shadow-sm border border-slate-100 p-8 flex flex-col min-h-[450px]">
            <div className="flex justify-between items-center mb-6">
                <h3 className="font-bold text-slate-800 flex items-center gap-2 text-sm uppercase tracking-wider">
                    <Upload size={16}/> Inspection Media
                </h3>
                <div className="flex items-center gap-2">
                    <span className="text-[10px] font-bold text-slate-400">MODEL:</span>
                    <select 
                        value={selectedModel}
                        onChange={(e) => setSelectedModel(e.target.value)}
                        className="bg-slate-50 border border-slate-200 rounded-lg text-xs px-2 py-1 outline-none text-emerald-600 font-bold"
                    >
                        {models.map(m => <option key={m} value={m}>{m.toUpperCase()}</option>)}
                    </select>
                </div>
            </div>

            {!preview ? (
              <div className="flex-1 border-2 border-dashed border-slate-200 rounded-2xl flex flex-col items-center justify-center p-12 hover:bg-emerald-50/30 transition-all group relative">
                <input type="file" className="absolute inset-0 opacity-0 cursor-pointer" onChange={handleFile} />
                <Upload className="text-slate-300 mb-4 group-hover:text-emerald-500 transition-colors" size={48} strokeWidth={1.5} />
                <p className="text-slate-500 font-medium">Drop CCTV capture here</p>
                <p className="text-slate-400 text-xs mt-1">Supports JPG, PNG (Max 10MB)</p>
              </div>
            ) : (
              <div className="flex-1 flex flex-col">
                <div className="relative rounded-2xl overflow-hidden border border-slate-200 shadow-inner bg-slate-100">
                  <button 
                    onClick={() => {setPreview(null); setFile(null); setResult(null);}}
                    className="absolute top-3 right-3 bg-white/90 backdrop-blur shadow-sm rounded-full p-1.5 text-slate-400 hover:text-red-500 z-10 transition-colors"
                  >
                    <X size={18} />
                  </button>
                  <img src={preview} className="w-full h-[300px] object-contain mx-auto" alt="Preview" />
                </div>
                {!result && (
                  <button 
                    onClick={analyzeImage}
                    disabled={loading}
                    className="mt-6 w-full bg-emerald-500 text-white py-4 rounded-xl font-black uppercase tracking-widest shadow-lg shadow-emerald-200 hover:bg-emerald-600 transition-all active:scale-[0.98] flex justify-center items-center gap-3"
                  >
                    {loading ? <div className="animate-spin rounded-full h-5 w-5 border-b-2 border-white"></div> : "Run AI Diagnosis"}
                  </button>
                )}
              </div>
            )}
          </div>

          <div className="bg-white rounded-3xl shadow-sm border border-slate-100 p-8 min-h-[450px] flex flex-col">
            {!result ? (
              <div className="flex-1 flex flex-col items-center justify-center text-slate-300">
                <FileSearch size={64} strokeWidth={1} />
                <p className="mt-4 text-center text-slate-400 italic">Analysis results will be displayed here.</p>
              </div>
            ) : (
              <div className="space-y-6 animate-in fade-in slide-in-from-right-4 duration-500">
                

                <div className="flex items-center justify-between px-4 py-2 bg-slate-50 rounded-xl border border-slate-100">
                    <div className="flex items-center gap-2">
                        <div className="w-6 h-6 bg-emerald-500 text-white rounded-full flex items-center justify-center text-[10px] font-bold">1</div>
                        <span className="text-[10px] font-bold text-slate-400 uppercase tracking-tighter">Binaire</span>
                    </div>
                    <div className="flex-1 border-t-2 border-dotted border-slate-200 mx-4"></div>
                    <div className="flex items-center gap-2">
                        <div className={`w-6 h-6 flex items-center justify-center text-[10px] font-bold rounded-full ${result.stage2_done ? 'bg-emerald-500 text-white' : 'bg-slate-200 text-slate-400'}`}>2</div>
                        <span className="text-[10px] font-bold text-slate-400 uppercase tracking-tighter">Multi-label</span>
                    </div>
                </div>

                <div className="flex items-center gap-4">
                  <div className={`p-4 rounded-2xl ${result.status === 'normal' ? 'bg-emerald-100 text-emerald-600' : 'bg-red-100 text-red-600'}`}>
                    {result.status === 'normal' ? <CheckCircle size={32} /> : <ShieldAlert size={32} />}
                  </div>
                  <div>
                    <h2 className={`text-2xl font-black leading-tight ${result.status === 'normal' ? 'text-emerald-600' : 'text-red-600'}`}>
                      {result.status === 'normal' ? "Normal Condition" : "Defect Detected"}
                    </h2>
                    <p className="text-xs font-bold text-slate-400 uppercase tracking-widest">Two-Stage Pipeline Output</p>
                  </div>
                </div>

                <div>
                  <div className="flex justify-between text-xs font-bold uppercase mb-2">
                    <span className="text-slate-500 tracking-wider">Classification Confidence</span>
                    <span className={result.status === 'normal' ? 'text-emerald-600' : 'text-red-600'}>
                      {(result.stage1_confidence * 100).toFixed(2)}%
                    </span>
                  </div>
                  <div className="w-full bg-slate-100 h-2.5 rounded-full overflow-hidden">
                    <div 
                      className={`${result.status === 'normal' ? 'bg-emerald-500' : 'bg-red-500'} h-full transition-all duration-1000`} 
                      style={{ width: `${result.stage1_confidence * 100}%` }}
                    ></div>
                  </div>
                </div>

                {result.detections.length > 0 && (
                  <div className="pt-2">
                    <p className="text-[10px] font-black text-slate-400 uppercase tracking-widest mb-4 border-b pb-2">Pathology Breakdown (Sewer-ML CIW)</p>
                    <div className="space-y-3 max-h-[180px] overflow-y-auto pr-2 custom-scrollbar">
                      {result.detections.map((det, i) => (
                        <div key={i} className="flex flex-col p-3 rounded-xl bg-slate-50 border border-slate-100 group hover:border-emerald-200 transition-colors">
                          <div className="flex justify-between items-start">
                            <div className="flex items-center gap-3">
                                <span className="bg-white w-8 h-8 rounded-lg flex items-center justify-center font-black text-slate-700 text-xs border border-slate-100 shadow-sm">{det.code}</span>
                                <div>
                                    <p className="text-xs font-bold text-slate-800">{det.description}</p>
                                    <p className="text-[10px] font-medium text-slate-400 italic">Severity Index (CIW): {det.ciw.toFixed(4)}</p>
                                </div>
                            </div>
                            <span className="text-xs font-black text-slate-800">{(det.probability * 100).toFixed(1)}%</span>
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                <div className={`p-4 rounded-xl border-l-4 ${result.status === 'normal' ? 'bg-emerald-50 border-emerald-500' : 'bg-red-50 border-red-500'}`}>
                  <div className={`flex items-center gap-2 font-black text-[10px] uppercase mb-1 ${result.status === 'normal' ? 'text-emerald-700' : 'text-red-700'}`}>
                    <Info size={14} /> Recommended Action
                  </div>
                  <p className="text-xs text-slate-600 leading-relaxed italic">
                    {result.status === 'normal' 
                      ? "Infrastructure integrity appears standard. Continue scheduled preventive maintenance."
                      : "Critical defect detected. On-site structural validation and CIW-based priority assessment required."}
                  </p>
                </div>
              </div>
            )}
          </div>
        </div>
        <div className="bg-white rounded-3xl shadow-sm border border-slate-100 overflow-hidden">
            <div className="px-8 py-5 border-b border-slate-100 flex justify-between items-center bg-slate-50/50">
                <h3 className="font-bold text-slate-800 flex items-center gap-2 text-sm uppercase tracking-wider">
                    <History size={16}/> Analysis History
                </h3>
                <button 
                  onClick={() => { if(window.confirm("Clear all history?")) setHistory([]); }}
                  className="text-[10px] font-bold text-slate-400 hover:text-red-500 transition-colors uppercase tracking-widest"
                >
                    Clear All
                </button>
            </div>
            <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                    <thead className="bg-slate-50 text-slate-400 font-bold uppercase tracking-widest border-b border-slate-100">
                        <tr>
                            <th className="px-8 py-4">Timestamp</th>
                            <th className="px-8 py-4">File Name</th>
                            <th className="px-8 py-4">Model Engine</th>
                            <th className="px-8 py-4">Status</th>
                            <th className="px-8 py-4 text-right">Confidence</th>
                        </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-50">
                        {history.length === 0 ? (
                            <tr><td colSpan="5" className="px-8 py-10 text-center text-slate-400 italic">No historical data recorded yet.</td></tr>
                        ) : history.map((item) => (
                            <tr key={item.id} className="hover:bg-slate-50/80 transition-colors">
                                <td className="px-8 py-4 text-slate-500 font-medium flex items-center gap-2">
                                    <Clock size={12}/> {item.date}
                                </td>
                                <td className="px-8 py-4 font-bold text-slate-700">{item.fileName}</td>
                                <td className="px-8 py-4"><span className="bg-slate-100 px-2 py-0.5 rounded uppercase font-bold text-[10px]">{item.engine}</span></td>
                                <td className="px-8 py-4">
                                    <span className={`px-2 py-0.5 rounded-full text-[10px] font-bold ${item.status === 'normal' ? 'bg-emerald-100 text-emerald-600' : 'bg-red-100 text-red-600'}`}>
                                        {item.status.toUpperCase()}
                                    </span>
                                </td>
                                <td className="px-8 py-4 text-right font-black text-slate-800">
                                    {(item.stage1_confidence * 100).toFixed(1)}%
                                </td>
                            </tr>
                        ))}
                    </tbody>
                </table>
            </div>
        </div>

      </main>
    </div>
  );
}