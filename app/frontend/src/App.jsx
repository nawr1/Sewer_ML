import React, { useState, useEffect } from 'react';
import axios from 'axios';
import './App.css';
import { Upload, X, ShieldAlert, CheckCircle, Activity, AlertTriangle, Clock, Database, LogOut, Plus, Search, LayoutDashboard, ChevronRight } from 'lucide-react';

const API_URL = "http://localhost:8000";

function Login({ onLogin }) {
    const [isRegister, setIsRegister] = useState(false);
    const [form, setForm] = useState({ username: '', password: '' });

    const handleSubmit = async (e) => {
        e.preventDefault();
        try {
            const path = isRegister ? 'register' : 'login';
            const res = await axios.post(`${API_URL}/${path}`, form);
            if (isRegister) { setIsRegister(false); alert("Compte créé !"); }
            else onLogin(res.data.username);
        } catch (err) { alert("Échec de l'authentification"); }
    };

    return (
        <div className="min-h-screen bg-white flex flex-col items-center justify-center p-4 font-sans">
            <div className="w-full max-w-[380px] space-y-8">
                <div className="text-center space-y-3">
                    <div className="w-9 h-9 bg-[#0e5e82] rounded-md flex items-center justify-center text-white font-bold italic mx-auto">S</div>
                    <h1 className="text-3xl font-serif text-slate-900">{isRegister ? "Créez votre compte" : "Connectez-vous"}</h1>
                    <p className="text-slate-500 text-sm">Accédez à votre tableau de bord d'inspection</p>
                </div>
                <form onSubmit={handleSubmit} className="space-y-3">
                    <input type="text" placeholder="Adresse e-mail" className="w-full border border-slate-200 rounded-lg px-4 py-3 text-sm outline-none focus:border-slate-400" onChange={e => setForm({...form, username: e.target.value})} required />
                    <input type="password" placeholder="Mot de passe" className="w-full border border-slate-200 rounded-lg px-4 py-3 text-sm outline-none focus:border-slate-400" onChange={e => setForm({...form, password: e.target.value})} required />
                    <button type="submit" className="w-full bg-[#0e5e82] text-white py-3 rounded-full font-semibold text-sm hover:bg-[#0a4a66]">
                        {isRegister ? "Créer le compte" : "Se connecter"}
                    </button>
                </form>
                <button onClick={() => setIsRegister(!isRegister)} className="w-full text-[#0e5e82] text-sm font-medium hover:underline">
                    {isRegister ? "Retour à la connexion" : "Pas de compte ? Inscrivez-vous"}
                </button>
            </div>
        </div>
    );
}

export default function App() {
    const [username, setUsername] = useState(localStorage.getItem("user") || "");
    const [file, setFile] = useState(null);
    const [preview, setPreview] = useState(null);
    const [result, setResult] = useState(null);
    const [loading, setLoading] = useState(false);
    const [history, setHistory] = useState([]);
    const [model, setModel] = useState("resnet101");

    useEffect(() => { if(username) fetchHistory(); }, [username]);
    const fetchHistory = () => axios.get(`${API_URL}/history/${username}`).then(res => setHistory(res.data)).catch(e => console.log(e));
    const resetScan = () => { setFile(null); setPreview(null); setResult(null); };

    const analyze = async () => {
        if (!file) return;
        setLoading(true);
        const fd = new FormData(); fd.append('file', file);
        try {
            const res = await axios.post(`${API_URL}/predict?model_type=${model}&username=${username}`, fd);
            setResult(res.data);
            fetchHistory();
        } catch(e) { alert("Échec de l'analyse"); }
        setLoading(false);
    };

    if (!username) return <Login onLogin={(u) => { setUsername(u); localStorage.setItem("user", u); }} />;

    return (
        <div className="flex h-screen overflow-hidden bg-white font-sans">
            {/* SIDEBAR */}
            <aside className="w-56 border-r border-slate-100 flex-col hidden md:flex">
                <div className="px-5 py-5 flex items-center gap-2.5">
                    <div className="w-7 h-7 bg-[#0e5e82] rounded-md flex items-center justify-center text-white font-bold italic text-sm">S</div>
                    <span className="font-semibold text-slate-900 text-[15px]">SewerAI</span>
                </div>
                <nav className="flex-1 px-3 space-y-0.5">
                    <button className="w-full flex items-center gap-2.5 px-3 py-2 text-slate-900 font-medium text-sm rounded-md bg-slate-50">
                        <LayoutDashboard size={16}/> Vue d'ensemble
                    </button>
                </nav>
                <div className="px-4 py-4 border-t border-slate-100 flex items-center justify-between">
                    <div className="flex items-center gap-2 overflow-hidden">
                        <div className="w-6 h-6 bg-slate-800 rounded-full flex items-center justify-center text-white text-[10px] font-bold">{username[0].toUpperCase()}</div>
                        <span className="text-xs font-medium truncate text-slate-600">{username}</span>
                    </div>
                    <button onClick={() => { setUsername(""); localStorage.clear(); }} className="text-slate-300 hover:text-slate-600"><LogOut size={15}/></button>
                </div>
            </aside>

            {/* MAIN */}
            <main className="flex-1 flex flex-col overflow-hidden">
                <header className="h-14 border-b border-slate-100 flex items-center justify-between px-8">
                    <div className="flex items-center gap-1.5 text-xs text-slate-400">
                        Opérateurs / <span className="text-slate-900 font-medium">Tableau de bord</span>
                    </div>
                    <button onClick={resetScan} className="bg-[#0e5e82] text-white px-4 py-2 text-xs font-semibold rounded-full hover:bg-[#0a4a66] flex items-center gap-1.5">
                        <Plus size={13}/> Nouvelle analyse
                    </button>
                </header>

                <div className="flex-1 overflow-y-auto">
                    <div className="max-w-5xl mx-auto px-8 py-12 space-y-10">

                        {/* HERO */}
                        <div className="text-center space-y-3 pb-2">
                            <h1 className="text-4xl font-serif text-slate-900">Analyse d'inspection par IA</h1>
                            <p className="text-slate-500 text-sm max-w-lg mx-auto leading-relaxed">
                                <p className="text-slate-500 text-sm max-w-md mx-auto leading-relaxed">Déposez une image d'inspection et notre IA détecte automatiquement les défauts structurels (fissures, infiltrations, racines, joints déplacés et évalue leur gravité.)
</p>
                            </p>
                            <div className="flex items-center justify-center gap-6 pt-2 text-xs text-slate-500">
                                <span className="flex items-center gap-1.5"><Activity size={14} className="text-slate-400"/> Confiance de 94,8 %</span>
                                <span className="flex items-center gap-1.5"><Database size={14} className="text-slate-400"/> {history.length} analyses effectuées</span>
                                <span className="flex items-center gap-1.5"><AlertTriangle size={14} className="text-slate-400"/> {history.filter(h => h.status === 'defect').length} défauts détectés</span>
                            </div>
                        </div>

                        {/* UPLOAD BOX */}
                        <div className="border border-slate-200 rounded-2xl p-2">
                            {!file ? (
                                <label className="rounded-xl p-16 flex flex-col items-center justify-center cursor-pointer hover:bg-slate-50 transition-colors">
                                    <Upload className="text-slate-300 mb-3" size={26} />
                                    <span className="text-sm font-medium text-slate-500">Déposez une image ici, ou cliquez pour en choisir une</span>
                                    <span className="text-xs text-slate-400 mt-1">PNG, JPG jusqu'à 10 Mo</span>
                                    <input type="file" className="hidden" onChange={e => { const f = e.target.files[0]; if(f){setFile(f); setPreview(URL.createObjectURL(f));}}} />
                                </label>
                            ) : (
                                <div className="relative bg-slate-900 rounded-xl overflow-hidden">
                                    <img src={preview} className="w-full max-h-[420px] object-contain mx-auto" alt="Preview" />
                                    <button onClick={resetScan} className="absolute top-3 right-3 bg-white/90 hover:bg-white text-slate-700 p-1.5 rounded-full"><X size={15}/></button>
                                    {!result && (
                                        <div className="absolute inset-0 bg-slate-900/30 flex items-center justify-center">
                                            <button onClick={analyze} disabled={loading} className="bg-white text-slate-900 px-7 py-2.5 font-semibold text-sm rounded-full hover:bg-slate-100">
                                                {loading ? "Analyse en cours..." : "Lancer le diagnostic"}
                                            </button>
                                        </div>
                                    )}
                                </div>
                            )}
                        </div>

                        {/* RESULT */}
                        {result && (
                            <div className="border border-slate-200 rounded-2xl p-6">
                                <div className="flex items-center justify-between mb-5">
                                    <div>
                                        <p className="text-xs text-slate-400 mb-1">Résultat du diagnostic</p>
                                        <p className={`text-2xl font-serif ${result.status === 'normal' ? 'text-emerald-700' : 'text-red-700'}`}>
                                            {result.status === 'normal' ? 'Aucune anomalie' : 'Anomalies détectées'}
                                        </p>
                                    </div>
                                    {result.status === 'normal' ? <CheckCircle className="text-emerald-500" size={28}/> : <ShieldAlert className="text-red-500" size={28}/>}
                                </div>
                                {result.detections.length > 0 && (
                                    <div className="grid sm:grid-cols-2 gap-2">
                                        {result.detections.map((d, i) => (
                                            <div key={i} className="flex justify-between items-center px-4 py-3 border border-slate-100 rounded-lg">
                                                <span className="font-medium text-slate-700 text-sm">{d.code}</span>
                                                <span className="text-slate-500 text-sm">{(d.probability * 100).toFixed(1)}%</span>
                                            </div>
                                        ))}
                                    </div>
                                )}
                            </div>
                        )}

                        {/* HISTORY */}
                        <div>
                            <div className="flex items-center gap-2 mb-4 text-xs font-semibold text-slate-400 uppercase tracking-wide">
                                <Clock size={13}/> Historique complet
                            </div>
                            <div className="border border-slate-200 rounded-2xl overflow-hidden">
                                <table className="w-full text-left text-sm">
                                    <thead className="text-slate-400 text-xs border-b border-slate-100">
                                        <tr>
                                            <th className="px-5 py-3 font-medium">Fichier</th>
                                            <th className="px-5 py-3 font-medium text-center">Statut</th>
                                            <th className="px-5 py-3 font-medium text-center">Confiance</th>
                                            <th className="px-5 py-3 font-medium text-right">Date</th>
                                        </tr>
                                    </thead>
                                    <tbody className="divide-y divide-slate-50">
                                        {history.length > 0 ? history.map((h, i) => (
                                            <tr key={i} className="hover:bg-slate-50/60">
                                                <td className="px-5 py-3.5 font-medium text-slate-700">{h.filename}</td>
                                                <td className="px-5 py-3.5 text-center">
                                                    <span className={`text-xs font-medium ${h.status === 'normal' ? 'text-emerald-600' : 'text-red-600'}`}>
                                                        {h.status === 'normal' ? 'Normal' : 'Défaut'}
                                                    </span>
                                                </td>
                                                <td className="px-5 py-3.5 text-center text-slate-500">{(h.stage1_confidence * 100).toFixed(1)}%</td>
                                                <td className="px-5 py-3.5 text-right text-slate-400">{new Date(h.date).toLocaleString()}</td>
                                            </tr>
                                        )) : <tr><td colSpan="4" className="px-5 py-12 text-center text-slate-300">Aucun historique</td></tr>}
                                    </tbody>
                                </table>
                            </div>
                        </div>

                        {/* SOURCES */}
                        <div>
                            <div className="mb-4 text-xs font-semibold text-slate-400 uppercase tracking-wide">Sources d'information</div>
                            <div className="flex gap-3">
                                <SourceLink label="Manuel officiel" />
                                <SourceLink label="Directives techniques" />
                            </div>
                        </div>

                    </div>
                </div>
            </main>
        </div>
    );
}

function SourceLink({ label }) {
    return (
        <div className="flex items-center gap-2 text-sm px-4 py-2.5 border border-slate-200 rounded-full hover:border-slate-300 cursor-pointer transition-colors">
            <span className="font-medium text-slate-600">{label}</span>
            <ChevronRight size={13} className="text-slate-300"/>
        </div>
    );
}