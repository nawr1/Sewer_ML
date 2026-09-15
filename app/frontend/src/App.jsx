import React, { useState, useEffect } from 'react';
import axios from 'axios';
import './App.css';
import { LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid } from 'recharts';
import {
    Upload, X, ShieldAlert, CheckCircle, Activity, AlertTriangle, Clock, Database,
    LogOut, Plus, Search, LayoutDashboard, ChevronRight, Settings, HelpCircle,
    BarChart3, History as HistoryIcon, Check, TrendingUp, Percent, ScanLine
} from 'lucide-react';

const API_URL = "http://localhost:8000";

function Login({ onLogin }) {
    const [isRegister, setIsRegister] = useState(false);
    const [form, setForm] = useState({ username: '', password: '' });
    const [error, setError] = useState('');
    const [successMsg, setSuccessMsg] = useState('');

    const emptyForm = () => setForm({ username: '', password: '' });

    const handleSubmit = async (e) => {
        e.preventDefault();
        setError('');
        setSuccessMsg('');
        try {
            const path = isRegister ? 'register' : 'login';
            const res = await axios.post(`${API_URL}/${path}`, form);
            if (isRegister) {
                setIsRegister(false);
                setSuccessMsg("Compte créé avec succès, vous pouvez vous connecter.");
                emptyForm();
            } else {
                onLogin(res.data.username);
            }
        } catch (err) {
            const detail = err?.response?.data?.detail;
            if (isRegister && err?.response?.status === 400) {
                setError("Ce compte existe déjà. Essayez de vous connecter ou utilisez une autre adresse e-mail.");
            } else if (!isRegister && err?.response?.status === 401) {
                setError("Identifiants incorrects. Vérifiez votre e-mail et votre mot de passe.");
            } else {
                setError(detail || "Échec de l'authentification");
            }
            emptyForm();
        }
    };

    const switchMode = () => {
        setIsRegister(!isRegister);
        setError('');
        setSuccessMsg('');
        emptyForm();
    };

    return (
        <div className="min-h-screen bg-white flex flex-col items-center justify-center p-4 font-sans">
            <div className="w-full max-w-[380px] space-y-8">
                <div className="text-center space-y-3">
                    <div className="w-9 h-9 bg-[#0e5e82] rounded-md flex items-center justify-center text-white font-bold italic mx-auto">S</div>
                    <h1 className="text-3xl font-serif text-slate-900">{isRegister ? "Créez votre compte" : "Connectez-vous"}</h1>
                    <p className="text-slate-500 text-sm">Accédez à votre tableau de bord d'inspection</p>
                </div>

                {error && (
                    <div className="bg-red-50 border border-red-100 text-red-600 text-sm px-4 py-3 rounded-lg text-center">
                        {error}
                    </div>
                )}
                {successMsg && (
                    <div className="bg-emerald-50 border border-emerald-100 text-emerald-700 text-sm px-4 py-3 rounded-lg text-center">
                        {successMsg}
                    </div>
                )}

                <form onSubmit={handleSubmit} className="space-y-3">
                    <input
                        type="text"
                        placeholder="Adresse e-mail"
                        className="w-full border border-slate-200 rounded-lg px-4 py-3 text-sm outline-none focus:border-slate-400"
                        value={form.username}
                        onChange={e => setForm({...form, username: e.target.value})}
                        required
                    />
                    <input
                        type="password"
                        placeholder="Mot de passe"
                        className="w-full border border-slate-200 rounded-lg px-4 py-3 text-sm outline-none focus:border-slate-400"
                        value={form.password}
                        onChange={e => setForm({...form, password: e.target.value})}
                        required
                    />
                    <button type="submit" className="w-full bg-[#0e5e82] text-white py-3 rounded-full font-semibold text-sm hover:bg-[#0a4a66]">
                        {isRegister ? "Créer le compte" : "Se connecter"}
                    </button>
                </form>
                <button onClick={switchMode} className="w-full text-[#0e5e82] text-sm font-medium hover:underline">
                    {isRegister ? "Retour à la connexion" : "Pas de compte ? Inscrivez-vous"}
                </button>
            </div>
        </div>
    );
}

function SettingsPanel({ model, setModel, threshold, setThreshold, onClose }) {
    return (
        <div className="fixed inset-0 bg-slate-900/40 flex items-center justify-center z-50 p-4" onClick={onClose}>
            <div className="bg-white rounded-2xl p-6 w-full max-w-md space-y-6" onClick={e => e.stopPropagation()}>
                <div className="flex items-center justify-between">
                    <h2 className="text-xl font-serif text-slate-900">Paramètres</h2>
                    <button onClick={onClose} className="text-slate-300 hover:text-slate-600"><X size={18}/></button>
                </div>

                <div className="space-y-3">
                    <label className="text-xs font-semibold text-slate-400 uppercase tracking-wide">Modèle par défaut</label>
                    <div className="grid grid-cols-2 gap-2">
                        {[
                            { id: "resnet101", label: "ResNet-101", desc: "Précision élevée" },
                            { id: "yolov8_cls", label: "YOLOv8", desc: "Inférence rapide" },
                        ].map(m => (
                            <button
                                key={m.id}
                                onClick={() => setModel(m.id)}
                                className={`text-left p-3 rounded-xl border transition-colors ${model === m.id ? 'border-[#0e5e82] bg-[#0e5e82]/5' : 'border-slate-200 hover:border-slate-300'}`}
                            >
                                <div className="flex items-center justify-between mb-1">
                                    <span className="font-semibold text-sm text-slate-800">{m.label}</span>
                                    {model === m.id && <Check size={14} className="text-[#0e5e82]"/>}
                                </div>
                                <span className="text-xs text-slate-400">{m.desc}</span>
                            </button>
                        ))}
                    </div>
                </div>

                <button onClick={onClose} className="w-full bg-[#0e5e82] text-white py-2.5 rounded-full font-semibold text-sm hover:bg-[#0a4a66]">
                    Enregistrer
                </button>
            </div>
        </div>
    );
}

function HelpPanel({ onClose }) {
    return (
        <div className="fixed inset-0 bg-slate-900/40 flex items-center justify-center z-50 p-4" onClick={onClose}>
            <div className="bg-white rounded-2xl p-6 w-full max-w-lg space-y-4 max-h-[80vh] overflow-y-auto" onClick={e => e.stopPropagation()}>
                <div className="flex items-center justify-between">
                    <h2 className="text-xl font-serif text-slate-900">Aide & Documentation</h2>
                    <button onClick={onClose} className="text-slate-300 hover:text-slate-600"><X size={18}/></button>
                </div>
                <div className="space-y-4 text-sm text-slate-600">
                    <div>
                        <p className="font-semibold text-slate-800 mb-1">Comment lancer une analyse ?</p>
                        <p>Déposez une image d'inspection au format PNG ou JPG, puis cliquez sur "Lancer le diagnostic". Le modèle détecte d'abord si l'image présente un défaut (Stage 1), puis identifie précisément le type de défaut (Stage 2).</p>
                    </div>
                    <div>
                        <p className="font-semibold text-slate-800 mb-1">Quelle différence entre ResNet-101 et YOLOv8 ?</p>
                        <p>ResNet-101 offre généralement une meilleure précision, tandis que YOLOv8 est optimisé pour une inférence plus rapide. Le choix se fait dans les Paramètres.</p>
                    </div>
                    <div>
                        <p className="font-semibold text-slate-800 mb-1">Que signifie le seuil de confiance ?</p>
                        <p>Il détermine à partir de quel score de probabilité un défaut est considéré comme détecté. Un seuil plus bas augmente la sensibilité mais aussi le risque de faux positifs.</p>
                    </div>
                </div>
            </div>
        </div>
    );
}

function StatCard({ label, value, sublabel, color }) {
    return (
        <div className={`rounded-2xl p-5 ${color}`}>
            <p className="text-xs font-medium text-slate-500 mb-2">{label}</p>
            <p className="text-2xl font-serif text-slate-900">{value}</p>
            <p className="text-xs text-slate-400 mt-1">{sublabel}</p>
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
    const [threshold, setThreshold] = useState(0.5);
    const [activeView, setActiveView] = useState("overview");
    const [showSettings, setShowSettings] = useState(false);
    const [showHelp, setShowHelp] = useState(false);

    useEffect(() => { if(username) fetchHistory(); }, [username]);
    const fetchHistory = () => axios.get(`${API_URL}/history/${username}`).then(res => setHistory(res.data)).catch(e => console.log(e));
    const resetScan = () => { setFile(null); setPreview(null); setResult(null); setActiveView("overview"); };

    const avgConfidence = history.length > 0
        ? (history.reduce((sum, h) => sum + h.stage1_confidence, 0) / history.length) * 100
        : 0;

    const totalScans = history.length;
    const defectsFound = history.filter(h => h.status === 'defect').length;
    const defectRate = totalScans > 0 ? (defectsFound / totalScans) * 100 : 0;

    // Regroupe les scans par jour pour le graphique de tendance
    const trendData = Object.values(
        history.reduce((acc, h) => {
            const day = new Date(h.date).toLocaleDateString('fr-FR', { day: '2-digit', month: 'short' });
            if (!acc[day]) acc[day] = { day, scans: 0, defects: 0 };
            acc[day].scans += 1;
            if (h.status === 'defect') acc[day].defects += 1;
            return acc;
        }, {})
    ).reverse();

    const analyze = async () => {
        if (!file) return;
        setLoading(true);
        const fd = new FormData(); fd.append('file', file);
        try {
            const res = await axios.post(`${API_URL}/predict?model_type=${model}&threshold=${threshold}&username=${username}`, fd);
            setResult(res.data);
            fetchHistory();
        } catch(e) { alert("Échec de l'analyse"); }
        setLoading(false);
    };

    if (!username) return <Login onLogin={(u) => { setUsername(u); localStorage.setItem("user", u); }} />;

    const defectCounts = history.reduce((acc, h) => {
        (h.detections || []).forEach(d => { acc[d.code] = (acc[d.code] || 0) + 1; });
        return acc;
    }, {});

    return (
        <div className="flex h-screen overflow-hidden bg-white font-sans">
            {showSettings && <SettingsPanel model={model} setModel={setModel} threshold={threshold} setThreshold={setThreshold} onClose={() => setShowSettings(false)} />}
            {showHelp && <HelpPanel onClose={() => setShowHelp(false)} />}

            {/* SIDEBAR */}
            <aside className="w-56 border-r border-slate-100 flex-col hidden md:flex">
                <div className="px-5 py-5 flex items-center gap-2.5">
                    <div className="w-7 h-7 bg-[#0e5e82] rounded-md flex items-center justify-center text-white font-bold italic text-sm">S</div>
                    <span className="font-semibold text-slate-900 text-[15px]">SewerAI</span>
                </div>
                <nav className="flex-1 px-3 space-y-0.5">
                    <button
                        onClick={() => setActiveView("overview")}
                        className={`w-full flex items-center gap-2.5 px-3 py-2 font-medium text-sm rounded-md ${activeView === "overview" ? 'text-slate-900 bg-slate-50' : 'text-slate-500 hover:bg-slate-50'}`}
                    >
                        <LayoutDashboard size={16}/> Vue d'ensemble
                    </button>
                    <button
                        onClick={() => setActiveView("history")}
                        className={`w-full flex items-center gap-2.5 px-3 py-2 font-medium text-sm rounded-md ${activeView === "history" ? 'text-slate-900 bg-slate-50' : 'text-slate-500 hover:bg-slate-50'}`}
                    >
                        <HistoryIcon size={16}/> Historique
                    </button>
                    <button
                        onClick={() => setActiveView("stats")}
                        className={`w-full flex items-center gap-2.5 px-3 py-2 font-medium text-sm rounded-md ${activeView === "stats" ? 'text-slate-900 bg-slate-50' : 'text-slate-500 hover:bg-slate-50'}`}
                    >
                        <BarChart3 size={16}/> Statistiques
                    </button>
                    <button
                        onClick={resetScan}
                        className="w-full flex items-center gap-2.5 px-3 py-2 text-slate-500 hover:bg-slate-50 font-medium text-sm rounded-md"
                    >
                        <Plus size={16}/> Nouvelle analyse
                    </button>
                    <div className="pt-3 mt-3 border-t border-slate-100 space-y-0.5">
                        <button
                            onClick={() => setShowSettings(true)}
                            className="w-full flex items-center gap-2.5 px-3 py-2 text-slate-500 hover:bg-slate-50 font-medium text-sm rounded-md"
                        >
                            <Settings size={16}/> Paramètres
                        </button>
                        <button
                            onClick={() => setShowHelp(true)}
                            className="w-full flex items-center gap-2.5 px-3 py-2 text-slate-500 hover:bg-slate-50 font-medium text-sm rounded-md"
                        >
                            <HelpCircle size={16}/> Aide
                        </button>
                    </div>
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
                        Opérateurs / <span className="text-slate-900 font-medium">
                            {activeView === "overview" ? "Tableau de bord" : activeView === "history" ? "Historique" : "Statistiques"}
                        </span>
                    </div>
                    <div className="flex items-center gap-2">
                        <span className="text-xs text-slate-400 hidden sm:inline">Modèle actif : <span className="font-medium text-slate-600">{model === "resnet101" ? "ResNet-101" : "YOLOv8"}</span></span>
                        <button onClick={resetScan} className="bg-[#0e5e82] text-white px-4 py-2 text-xs font-semibold rounded-full hover:bg-[#0a4a66] flex items-center gap-1.5">
                            <Plus size={13}/> Nouvelle analyse
                        </button>
                    </div>
                </header>

                <div className="flex-1 overflow-y-auto">
                    <div className="max-w-5xl mx-auto px-8 py-12 space-y-10">

                        {activeView === "overview" && (
                            <>
                                {/* HERO */}
                                <div className="text-center space-y-3 pb-2">
                                    <h1 className="text-4xl font-serif text-slate-900">Analyse d'inspection par IA</h1>
                                    <p className="text-slate-500 text-sm max-w-md mx-auto leading-relaxed">
                                        Déposez une image d'inspection et notre IA détecte automatiquement les défauts structurels et évalue leur gravité.
                                    </p>
                                    <div className="flex items-center justify-center gap-6 pt-2 text-xs text-slate-500">
                                        <span className="flex items-center gap-1.5">
                                            <Activity size={14} className="text-slate-400"/>
                                            Confiance de {history.length > 0 ? avgConfidence.toFixed(1) : "—"} %
                                        </span>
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
                                                {[...result.detections].sort((a, b) => b.probability - a.probability).map((d, i) => (
                                                    <div key={i} className="flex justify-between items-center px-4 py-3 border border-slate-100 rounded-lg">
                                                        <span className="font-medium text-slate-700 text-sm">{d.code}</span>
                                                        <span className="text-slate-500 text-sm">{(d.probability * 100).toFixed(1)}%</span>
                                                    </div>
                                                ))}
                                            </div>
                                        )}
                                    </div>
                                )}

                                {/* SOURCES */}
                                <div>
                                    <div className="mb-4 text-xs font-semibold text-slate-400 uppercase tracking-wide">Sources d'information</div>
                                    <div className="flex gap-3">
                                        <SourceLink label="Manuel officiel" href="https://arxiv.org/pdf/2103.10895" />
                                        <SourceLink label="Directives techniques" onClick={() => setShowHelp(true)} />
                                    </div>
                                </div>
                            </>
                        )}

                        {activeView === "history" && (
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
                        )}

                        {activeView === "stats" && (
                            <div className="space-y-8">
                                {/* CARTES DE STATS */}
                                <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
                                    <StatCard
                                        label="Analyses"
                                        value={totalScans}
                                        sublabel="Total effectuées"
                                        color="bg-blue-50"
                                    />
                                    <StatCard
                                        label="Défauts détectés"
                                        value={defectsFound}
                                        sublabel={`${defectRate.toFixed(1)}% du total`}
                                        color="bg-red-50"
                                    />
                                    <StatCard
                                        label="Confiance moy."
                                        value={`${avgConfidence.toFixed(1)}%`}
                                        sublabel="Stage 1"
                                        color="bg-emerald-50"
                                    />
                                    <StatCard
                                        label="Modèle actif"
                                        value={model === "resnet101" ? "ResNet-101" : "YOLOv8"}
                                        sublabel="Utilisé actuellement"
                                        color="bg-slate-50"
                                    />
                                </div>

                                {/* GRAPHIQUE DE TENDANCE */}
                                <div className="border border-slate-200 rounded-2xl p-6">
                                    <div className="flex items-center gap-2 mb-4 text-xs font-semibold text-slate-400 uppercase tracking-wide">
                                        <TrendingUp size={13}/> Évolution des analyses
                                    </div>
                                    {trendData.length > 0 ? (
                                        <ResponsiveContainer width="100%" height={220}>
                                            <LineChart data={trendData}>
                                                <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                                                <XAxis dataKey="day" tick={{ fontSize: 11, fill: '#94a3b8' }} axisLine={false} tickLine={false} />
                                                <YAxis tick={{ fontSize: 11, fill: '#94a3b8' }} axisLine={false} tickLine={false} allowDecimals={false} />
                                                <Tooltip />
                                                <Line type="monotone" dataKey="scans" name="Analyses" stroke="#0e5e82" strokeWidth={2} dot={false} />
                                                <Line type="monotone" dataKey="defects" name="Défauts" stroke="#dc2626" strokeWidth={2} dot={false} />
                                            </LineChart>
                                        </ResponsiveContainer>
                                    ) : (
                                        <div className="text-center text-slate-300 text-sm py-12">Aucune donnée disponible pour le moment.</div>
                                    )}
                                </div>

                                <div className="grid sm:grid-cols-2 gap-6">
                                    {/* RÉPARTITION DES DÉFAUTS */}
                                    <div className="border border-slate-200 rounded-2xl p-6">
                                        <div className="flex items-center gap-2 mb-4 text-xs font-semibold text-slate-400 uppercase tracking-wide">
                                            <BarChart3 size={13}/> Répartition des défauts
                                        </div>
                                        {Object.keys(defectCounts).length > 0 ? (
                                            <div className="space-y-3">
                                                {Object.entries(defectCounts).sort((a,b) => b[1]-a[1]).map(([code, count]) => (
                                                    <div key={code} className="flex items-center gap-3">
                                                        <span className="w-16 text-sm font-medium text-slate-700">{code}</span>
                                                        <div className="flex-1 bg-slate-100 rounded-full h-2 overflow-hidden">
                                                            <div className="bg-[#0e5e82] h-2 rounded-full" style={{ width: `${(count / Math.max(...Object.values(defectCounts))) * 100}%` }} />
                                                        </div>
                                                        <span className="text-xs text-slate-400 w-6 text-right">{count}</span>
                                                    </div>
                                                ))}
                                            </div>
                                        ) : (
                                            <div className="text-center text-slate-300 text-sm py-12">Aucune donnée disponible.</div>
                                        )}
                                    </div>

                                    {/* ACTIVITÉ RÉCENTE */}
                                    <div className="border border-slate-200 rounded-2xl p-6">
                                        <div className="flex items-center gap-2 mb-4 text-xs font-semibold text-slate-400 uppercase tracking-wide">
                                            <ScanLine size={13}/> Activité récente
                                        </div>
                                        <div className="space-y-3">
                                            {history.slice(0, 5).map((h, i) => (
                                                <div key={i} className="flex items-center gap-3">
                                                    <div className={`w-2 h-2 rounded-full ${h.status === 'normal' ? 'bg-emerald-500' : 'bg-red-500'}`} />
                                                    <div className="flex-1 min-w-0">
                                                        <p className="text-sm text-slate-700 truncate">{h.filename}</p>
                                                        <p className="text-xs text-slate-400">{new Date(h.date).toLocaleString('fr-FR')}</p>
                                                    </div>
                                                    <span className={`text-xs font-medium ${h.status === 'normal' ? 'text-emerald-600' : 'text-red-600'}`}>
                                                        {h.status === 'normal' ? 'Normal' : 'Défaut'}
                                                    </span>
                                                </div>
                                            ))}
                                            {history.length === 0 && <p className="text-center text-slate-300 text-sm py-8">Aucune activité.</p>}
                                        </div>
                                    </div>
                                </div>
                            </div>
                        )}

                    </div>
                </div>
            </main>
        </div>
    );
}

function SourceLink({ label, href, onClick }) {
    if (href) {
        return (
            <a href={href} target="_blank" rel="noopener noreferrer" className="flex items-center gap-2 text-sm px-4 py-2.5 border border-slate-200 rounded-full hover:border-slate-300 cursor-pointer transition-colors">
                <span className="font-medium text-slate-600">{label}</span>
                <ChevronRight size={13} className="text-slate-300"/>
            </a>
        );
    }
    return (
        <button onClick={onClick} className="flex items-center gap-2 text-sm px-4 py-2.5 border border-slate-200 rounded-full hover:border-slate-300 cursor-pointer transition-colors">
            <span className="font-medium text-slate-600">{label}</span>
            <ChevronRight size={13} className="text-slate-300"/>
        </button>
    );
}