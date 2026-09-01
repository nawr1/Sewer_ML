import React, { useState, useEffect } from 'react';
import axios from 'axios';
// Changement des icônes ici
import { Upload, X, ShieldAlert, CheckCircle, FileSearch, Info, Search } from 'lucide-react';

const API_URL = "http://localhost:8000";

export default function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [models, setModels] = useState([]);
  const [selectedModel, setSelectedModel] = useState("");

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
      setResult(res.data);
    } catch (err) { alert("Error analyzing image"); }
    setLoading(false);
  };

  return (
    <div className="min-h-screen bg-slate-50 font-sans text-slate-900">
      <nav className="bg-white border-b border-slate-200 px-8 py-4 flex justify-between items-center">
        <div className="flex items-center gap-2 text-emerald-600 font-bold text-xl uppercase tracking-tight">
          <Search size={24} strokeWidth={2.5} />
          <span>Sewer Defect Detection</span>
        </div>
      </nav>

      <header className="text-center py-12">
        <h1 className="text-3xl font-bold text-slate-800">Sewer Defect Detection</h1>
        <p className="text-slate-500 mt-2">Upload a sewer inspection image to analyze for structural defects</p>
        
        <div className="mt-4 flex justify-center items-center gap-2">
          <span className="text-xs font-bold text-slate-400 uppercase">Model:</span>
          <select 
            value={selectedModel}
            onChange={(e) => setSelectedModel(e.target.value)}
            className="bg-white border border-slate-200 rounded-md text-sm px-2 py-1 outline-none text-emerald-600 font-semibold cursor-pointer"
          >
            {models.map(m => <option key={m} value={m}>{m}</option>)}
          </select>
        </div>
      </header>


      <main className="max-w-6xl mx-auto px-4 grid grid-cols-1 md:grid-cols-2 gap-8 pb-20">
        
        <div className="bg-white rounded-3xl shadow-sm border border-slate-100 p-8 flex flex-col items-center justify-center min-h-[400px] relative">
          {!preview ? (
            <div className="w-full h-full border-2 border-dashed border-emerald-200 rounded-2xl flex flex-col items-center justify-center p-12 transition-colors hover:bg-emerald-50/50">
              <input type="file" className="absolute inset-0 opacity-0 cursor-pointer" onChange={handleFile} />
              <Upload className="text-emerald-500 mb-4" size={48} strokeWidth={1.5} />
              <h3 className="text-lg font-semibold text-slate-700 text-center">Drag & drop your sewer image here</h3>
              <p className="text-slate-400 text-sm mt-1">Supports JPG, PNG (Max 10MB)</p>
              <button className="mt-8 bg-emerald-50 text-emerald-600 px-6 py-2 rounded-xl font-bold hover:bg-emerald-100 transition-colors">
                Choose Image
              </button>
            </div>
          ) : (
            <div className="relative w-full h-full flex flex-col items-center">
              <button 
                onClick={() => {setPreview(null); setFile(null); setResult(null);}}
                className="absolute top-2 right-2 bg-white/80 backdrop-blur-sm shadow-md rounded-full p-1 text-slate-400 hover:text-red-500 z-10"
              >
                <X size={20} />
              </button>
              <img src={preview} className="w-full h-[350px] object-cover rounded-2xl border border-slate-100 shadow-inner" alt="Preview" />
              {!result && (
                <button 
                  onClick={analyzeImage}
                  disabled={loading}
                  className="mt-6 w-full bg-emerald-500 text-white py-4 rounded-2xl font-bold shadow-lg shadow-emerald-200 hover:bg-emerald-600 transition-all active:scale-95"
                >
                  {loading ? "Analyzing..." : "Analyze Image"}
                </button>
              )}
            </div>
          )}
        </div>

        <div className="bg-white rounded-3xl shadow-sm border border-slate-100 p-8 min-h-[400px]">
          {!result ? (
            <div className="h-full flex flex-col items-center justify-center text-slate-300">
              <FileSearch size={64} strokeWidth={1} />
              <p className="mt-4 text-center text-slate-400">Upload and analyze an image to see results here.</p>
            </div>
          ) : (
            <div className="space-y-6 animate-in fade-in duration-500">
              <div className="flex items-center gap-4">
                <div className={`p-3 rounded-full ${result.status === 'normal' ? 'bg-emerald-100 text-emerald-600' : 'bg-red-100 text-red-600'}`}>
                  {result.status === 'normal' ? <CheckCircle size={28} /> : <ShieldAlert size={28} />}
                </div>
                <div>
                  <p className="text-xs font-bold text-slate-400 uppercase tracking-wider">Classification</p>
                  <h2 className="text-2xl font-bold text-slate-800">
                    {result.status === 'normal' ? "Infrastructure Healthy" : "Structural Defect Detected"}
                  </h2>
                </div>
              </div>

              <div>
                <div className="flex justify-between text-sm mb-2">
                  <span className="font-semibold text-slate-600">Confidence Level</span>
                  <span className={`font-bold ${result.status === 'normal' ? 'text-emerald-600' : 'text-red-600'}`}>
                    {(result.confidence * 100).toFixed(2)}%
                  </span>
                </div>
                <div className="w-full bg-slate-100 h-3 rounded-full overflow-hidden">
                  <div 
                    className={`${result.status === 'normal' ? 'bg-emerald-500' : 'bg-red-500'} h-full transition-all duration-1000`} 
                    style={{ width: `${result.confidence * 100}%` }}
                  ></div>
                </div>
              </div>

              {result.detections.length > 0 && (
                <div>
                  <p className="text-[10px] font-bold text-slate-400 uppercase tracking-widest mb-3">Defect Breakdown</p>
                  <div className="space-y-2">
                    {result.detections.map((det, i) => (
                      <div key={i} className="flex justify-between items-center text-sm p-3 rounded-xl bg-slate-50 border border-slate-100">
                        <span className="text-slate-600 font-bold">{det.code}</span>
                        <span className="font-extrabold text-slate-800">{(det.probability * 100).toFixed(2)}%</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              <div className={`mt-8 p-4 rounded-2xl border ${result.status === 'normal' ? 'bg-emerald-50 border-emerald-100' : 'bg-red-50 border-red-100'}`}>
                <div className={`flex items-center gap-2 font-bold text-sm mb-2 ${result.status === 'normal' ? 'text-emerald-700' : 'text-red-700'}`}>
                  <Info size={16} />
                  <span>Recommended Action</span>
                </div>
                <p className="text-xs text-slate-600 leading-relaxed italic">
                  {result.status === 'normal' 
                    ? "Infrastructure appears stable. Standard monitoring is recommended."
                    : "Urgent structural assessment required. Defect detected by AI model."}
                </p>
              </div>
            </div>
          )}
        </div>
      </main>


    </div>
  );
}