import React, { useEffect, useState } from 'react';
import { explainabilityService } from '../services/explainabilityService';
import { ExplainabilityResponse, PatientDiagnosisRequest } from '../types';
import { 
  Activity, 
  Brain, 
  AlertTriangle, 
  Sparkles, 
  Sliders, 
  ArrowRight,
  Layers,
  BarChart3,
  ShieldCheck,
  UploadCloud,
  FileSpreadsheet,
  Download,
  CheckCircle2,
  X
} from 'lucide-react';


interface PresetCase {
  id: string;
  name: string;
  badge: string;
  badgeColor: string;
  description: string;
  data: PatientDiagnosisRequest;
}

const PRESET_CASES: PresetCase[] = [
  {
    id: 'case_healthy',
    name: 'Cognitively Normal (Control)',
    badge: 'Healthy Baseline',
    badgeColor: '#22c55e',
    description: '70yo female with intact cognitive function, MMSE 29/30, no functional impairment.',
    data: {
      age: 70,
      gender: 'female',
      mmse: 29,
      cdr_sb: 0.0,
      adas_cog13: 8.5,
      faq: 0.0,
      apoe4: 0,
      mri_source: 'synthetic',
    },
  },
  {
    id: 'case_mci',
    name: 'Mild Cognitive Impairment (MCI)',
    badge: 'Early Prodromal',
    badgeColor: '#f59e0b',
    description: '74yo male presenting with mild episodic memory loss, MMSE 25/30, CDR-SB 1.5, APOE4 heterozygous.',
    data: {
      age: 74,
      gender: 'male',
      mmse: 25,
      cdr_sb: 1.5,
      adas_cog13: 20.0,
      faq: 3.5,
      apoe4: 1,
      mri_source: 'synthetic',
    },
  },
  {
    id: 'case_ad',
    name: 'Probable Alzheimer\'s Disease (AD)',
    badge: 'Severe Clinical Risk',
    badgeColor: '#ef4444',
    description: '79yo female with significant cognitive decline, MMSE 17/30, CDR-SB 5.5, ADAS-Cog 38, APOE4 homozygous.',
    data: {
      age: 79,
      gender: 'female',
      mmse: 17,
      cdr_sb: 5.5,
      adas_cog13: 38.0,
      faq: 14.0,
      apoe4: 2,
      mri_source: 'synthetic',
    },
  },
];

export const Diagnosis: React.FC = () => {
  // Input Mode
  const [inputMode, setInputMode] = useState<'form' | 'upload'>('form');

  // Form State
  const [age, setAge] = useState<number>(74);
  const [gender, setGender] = useState<string>('female');
  const [mmse, setMmse] = useState<number>(25);
  const [cdrSb, setCdrSb] = useState<number>(1.5);
  const [adasCog, setAdasCog] = useState<number>(20.0);
  const [faq, setFaq] = useState<number>(4.0);
  const [apoe4, setApoe4] = useState<number>(1);
  const [mriSource, setMriSource] = useState<string>('synthetic');
  const [selectedSampleIndex, setSelectedSampleIndex] = useState<number>(0);

  // File Upload State
  const [reportFile, setReportFile] = useState<File | null>(null);
  const [mriFile, setMriFile] = useState<File | null>(null);
  const [fileParseNotice, setFileParseNotice] = useState<string | null>(null);

  // Model & Inference State
  const [checkpoints, setCheckpoints] = useState<Array<{ id: string; label: string; path: string }>>([]);
  const [selectedCheckpoint, setSelectedCheckpoint] = useState<string>('');
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [diagnosisResult, setDiagnosisResult] = useState<ExplainabilityResponse | null>(null);

  // Active Brain Slice View
  const [activeSliceView, setActiveSliceView] = useState<'axial' | 'sagittal' | 'coronal'>('axial');

  useEffect(() => {
    explainabilityService
      .getAvailableCheckpoints()
      .then((data) => {
        setCheckpoints(data);
        if (data.length > 0) {
          setSelectedCheckpoint(data[0].path);
        }
      })
      .catch((err) => {
        setError(err.message || 'Failed to load model checkpoints');
      });
  }, []);

  const loadPreset = (preset: PresetCase) => {
    setAge(preset.data.age);
    setGender(preset.data.gender);
    setMmse(preset.data.mmse);
    setCdrSb(preset.data.cdr_sb);
    setAdasCog(preset.data.adas_cog13);
    setFaq(preset.data.faq);
    setApoe4(preset.data.apoe4);
    setMriSource(preset.data.mri_source || 'synthetic');
    setReportFile(null);
    setFileParseNotice(null);
  };

  const handleReportFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      const file = e.target.files[0];
      setReportFile(file);
      const reader = new FileReader();
      reader.onload = (event) => {
        try {
          const text = event.target?.result as string;
          if (file.name.endsWith('.csv')) {
            const lines = text.trim().split('\n');
            if (lines.length > 1) {
              const headers = lines[0].split(',').map((h) => h.trim().toLowerCase());
              const values = lines[1].split(',').map((v) => v.trim());
              headers.forEach((h, i) => {
                const val = values[i];
                if (!val) return;
                if (h === 'age') setAge(Number(val));
                if (h === 'gender') setGender(val.toLowerCase().includes('m') ? 'male' : 'female');
                if (h === 'mmse') setMmse(Number(val));
                if (h === 'cdr_sb' || h === 'cdrsb') setCdrSb(Number(val));
                if (h === 'adas_cog13' || h === 'adas' || h === 'adascog') setAdasCog(Number(val));
                if (h === 'faq') setFaq(Number(val));
                if (h === 'apoe4' || h === 'apoe') setApoe4(Number(val));
              });
              setFileParseNotice(`Successfully parsed patient records from ${file.name}`);
            }
          } else if (file.name.endsWith('.json')) {
            const data = JSON.parse(text);
            if (data.age) setAge(Number(data.age));
            if (data.gender) setGender(String(data.gender).toLowerCase().includes('m') ? 'male' : 'female');
            if (data.mmse !== undefined) setMmse(Number(data.mmse));
            if (data.cdr_sb !== undefined) setCdrSb(Number(data.cdr_sb));
            if (data.adas_cog13 !== undefined) setAdasCog(Number(data.adas_cog13));
            if (data.faq !== undefined) setFaq(Number(data.faq));
            if (data.apoe4 !== undefined) setApoe4(Number(data.apoe4));
            setFileParseNotice(`Successfully parsed JSON clinical data from ${file.name}`);
          }
        } catch (err: any) {
          setError(`Could not parse clinical file: ${err.message}`);
        }
      };
      reader.readAsText(file);
    }
  };

  const handleMriFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      const file = e.target.files[0];
      setMriFile(file);
      setMriSource('uploaded');
    }
  };

  const downloadSampleReportCsv = () => {
    const csvContent = 'data:text/csv;charset=utf-8,age,gender,mmse,cdr_sb,adas_cog13,faq,apoe4\n73,female,23.5,2.0,24.0,5.0,1\n';
    const encodedUri = encodeURI(csvContent);
    const link = document.createElement('a');
    link.setAttribute('href', encodedUri);
    link.setAttribute('download', 'fedxai_patient_test_report.csv');
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const handleRunDiagnosis = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    setError(null);

    try {
      if (mriFile || reportFile) {
        // Use multipart file upload API
        const formData = new FormData();
        if (mriFile) formData.append('mri_file', mriFile);
        if (reportFile) formData.append('report_file', reportFile);
        if (selectedCheckpoint) formData.append('checkpoint_path', selectedCheckpoint);
        formData.append('age', String(age));
        formData.append('gender', gender);
        formData.append('mmse', String(mmse));
        formData.append('cdr_sb', String(cdrSb));
        formData.append('adas_cog13', String(adasCog));
        formData.append('faq', String(faq));
        formData.append('apoe4', String(apoe4));

        const res = await explainabilityService.diagnoseWithFileUpload(formData);
        setDiagnosisResult(res);
      } else {
        // Use standard JSON API
        const res = await explainabilityService.diagnosePatient({
          checkpoint_path: selectedCheckpoint || undefined,
          age: Number(age),
          gender,
          mmse: Number(mmse),
          cdr_sb: Number(cdrSb),
          adas_cog13: Number(adasCog),
          faq: Number(faq),
          apoe4: Number(apoe4),
          mri_source: mriSource,
          sample_index: mriSource === 'sample_index' ? Number(selectedSampleIndex) : undefined,
        });
        setDiagnosisResult(res);
      }
      setLoading(false);
    } catch (err: any) {
      setError(err.message || 'Failed to execute multimodal diagnosis');
      setLoading(false);
    }
  };

  const getPredictionColor = (className: string) => {
    if (className.includes('Normal') || className.includes('CN')) return '#22c55e';
    if (className.includes('Mild') || className.includes('MCI')) return '#f59e0b';
    return '#ef4444';
  };

  return (
    <div style={{ maxWidth: '1440px', margin: '0 auto', padding: '2rem 1.5rem' }}>
      {/* Header Banner */}
      <div style={{ marginBottom: '2rem', display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: '1rem' }}>
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem', marginBottom: '0.4rem' }}>
            <span style={{ background: '#0284c7', color: '#ffffff', fontSize: '0.75rem', padding: '0.2rem 0.6rem', borderRadius: '999px', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.05em' }}>
              Live Clinical AI Studio
            </span>
            <span style={{ color: '#64748b', fontSize: '0.85rem' }}>File Upload & Patient Diagnosis</span>
          </div>
          <h1 style={{ fontSize: '1.85rem', fontWeight: 800, color: '#f8fafc', margin: '0 0 0.4rem 0' }}>
            Patient Diagnosis & Medical Report Studio
          </h1>
          <p style={{ color: '#94a3b8', fontSize: '0.95rem', margin: 0, maxWidth: '850px' }}>
            Upload patient clinical lab reports (.csv / .json) and 3D structural MRI scans (.nii / .pt / .npy) for real-time multimodal deep learning diagnosis, 3D Grad-CAM brain visualization, and SHAP risk factor breakdown.
          </p>
        </div>

        <div style={{ display: 'flex', gap: '0.75rem', flexWrap: 'wrap' }}>
          <button
            type="button"
            onClick={downloadSampleReportCsv}
            style={{
              background: '#1e293b',
              border: '1px solid #334155',
              color: '#38bdf8',
              padding: '0.6rem 1rem',
              borderRadius: '8px',
              display: 'flex',
              alignItems: 'center',
              gap: '0.5rem',
              fontSize: '0.82rem',
              fontWeight: 600,
              cursor: 'pointer',
            }}
          >
            <Download size={16} />
            Download Sample CSV Report
          </button>
          <div style={{ background: '#1e293b', border: '1px solid #334155', padding: '0.6rem 1rem', borderRadius: '8px', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
            <ShieldCheck size={18} color="#22c55e" />
            <span style={{ fontSize: '0.8rem', color: '#cbd5e1' }}>HIPAA Privacy Guarded</span>
          </div>
        </div>
      </div>

      {error && (
        <div style={{ background: '#451a1a', border: '1px solid #991b1b', color: '#fca5a5', padding: '1rem 1.25rem', borderRadius: '8px', marginBottom: '1.5rem', display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
          <AlertTriangle size={20} color="#f87171" />
          <div>
            <strong>Diagnostic Error:</strong> {error}
          </div>
        </div>
      )}

      {fileParseNotice && (
        <div style={{ background: '#064e3b', border: '1px solid #047857', color: '#6ee7b7', padding: '0.85rem 1.25rem', borderRadius: '8px', marginBottom: '1.5rem', display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', fontSize: '0.88rem' }}>
            <CheckCircle2 size={18} color="#4ade80" />
            <span>{fileParseNotice}</span>
          </div>
          <button type="button" onClick={() => setFileParseNotice(null)} style={{ background: 'transparent', border: 'none', color: '#6ee7b7', cursor: 'pointer' }}>
            <X size={16} />
          </button>
        </div>
      )}

      {/* Preset Fast-Select Toolbar */}
      <div style={{ background: '#1e293b', border: '1px solid #334155', borderRadius: '12px', padding: '1.25rem', marginBottom: '2rem' }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '0.8rem', flexWrap: 'wrap', gap: '0.5rem' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
            <Sparkles size={16} color="#38bdf8" />
            <span style={{ fontSize: '0.85rem', fontWeight: 700, color: '#e2e8f0', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
              Clinical Benchmark Presets (One-Click)
            </span>
          </div>

          <div style={{ display: 'flex', gap: '0.4rem', background: '#0f172a', padding: '0.25rem', borderRadius: '6px' }}>
            <button
              type="button"
              onClick={() => setInputMode('form')}
              style={{
                background: inputMode === 'form' ? '#0284c7' : 'transparent',
                color: inputMode === 'form' ? '#ffffff' : '#94a3b8',
                border: 'none',
                padding: '0.3rem 0.75rem',
                borderRadius: '4px',
                fontSize: '0.75rem',
                fontWeight: 600,
                cursor: 'pointer',
              }}
            >
              Interactive Form
            </button>
            <button
              type="button"
              onClick={() => setInputMode('upload')}
              style={{
                background: inputMode === 'upload' ? '#0284c7' : 'transparent',
                color: inputMode === 'upload' ? '#ffffff' : '#94a3b8',
                border: 'none',
                padding: '0.3rem 0.75rem',
                borderRadius: '4px',
                fontSize: '0.75rem',
                fontWeight: 600,
                cursor: 'pointer',
              }}
            >
              File Uploader (.csv / .nii)
            </button>
          </div>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: '1rem' }}>
          {PRESET_CASES.map((preset) => (
            <button
              key={preset.id}
              onClick={() => loadPreset(preset)}
              type="button"
              style={{
                background: '#0f172a',
                border: '1px solid #334155',
                borderRadius: '8px',
                padding: '0.9rem',
                textAlign: 'left',
                cursor: 'pointer',
                transition: 'all 0.2s ease',
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.4rem' }}>
                <strong style={{ color: '#f8fafc', fontSize: '0.9rem' }}>{preset.name}</strong>
                <span style={{ fontSize: '0.7rem', padding: '0.15rem 0.5rem', borderRadius: '4px', background: `${preset.badgeColor}20`, color: preset.badgeColor, fontWeight: 700 }}>
                  {preset.badge}
                </span>
              </div>
              <p style={{ fontSize: '0.78rem', color: '#94a3b8', margin: 0, lineHeight: 1.4 }}>
                {preset.description}
              </p>
            </button>
          ))}
        </div>
      </div>

      {/* Main Grid: Input Form & Uploads (Left) & Live Report (Right) */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(440px, 1fr))', gap: '2rem', alignItems: 'start' }}>
        
        {/* LEFT COLUMN: PATIENT INPUTS & FILE UPLOADS */}
        <div style={{ background: '#1e293b', border: '1px solid #334155', borderRadius: '12px', padding: '1.75rem' }}>
          
          {/* File Upload Section */}
          <div style={{ marginBottom: '1.5rem', paddingBottom: '1.25rem', borderBottom: '1px solid #334155' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.85rem' }}>
              <UploadCloud size={18} color="#38bdf8" />
              <h3 style={{ margin: 0, color: '#f8fafc', fontSize: '1.05rem' }}>Upload Patient Files (Optional)</h3>
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: '1rem' }}>
              {/* Clinical Lab Report Uploader */}
              <div style={{ background: '#0f172a', border: '2px dashed #334155', borderRadius: '8px', padding: '1rem', textAlign: 'center', position: 'relative' }}>
                <FileSpreadsheet size={24} color="#38bdf8" style={{ margin: '0 auto 0.4rem auto' }} />
                <span style={{ fontSize: '0.8rem', color: '#f8fafc', fontWeight: 600, display: 'block' }}>
                  {reportFile ? reportFile.name : 'Upload Clinical Report'}
                </span>
                <span style={{ fontSize: '0.7rem', color: '#94a3b8', display: 'block', marginBottom: '0.5rem' }}>
                  .csv or .json lab values
                </span>
                <input
                  type="file"
                  accept=".csv,.json,.txt"
                  onChange={handleReportFileUpload}
                  style={{ position: 'absolute', top: 0, left: 0, width: '100%', height: '100%', opacity: 0, cursor: 'pointer' }}
                />
              </div>

              {/* 3D MRI Scan Uploader */}
              <div style={{ background: '#0f172a', border: '2px dashed #334155', borderRadius: '8px', padding: '1rem', textAlign: 'center', position: 'relative' }}>
                <Brain size={24} color="#a855f7" style={{ margin: '0 auto 0.4rem auto' }} />
                <span style={{ fontSize: '0.8rem', color: '#f8fafc', fontWeight: 600, display: 'block' }}>
                  {mriFile ? mriFile.name : 'Upload 3D MRI Volume'}
                </span>
                <span style={{ fontSize: '0.7rem', color: '#94a3b8', display: 'block', marginBottom: '0.5rem' }}>
                  .nii, .nii.gz, .pt, .npy
                </span>
                <input
                  type="file"
                  accept=".nii,.gz,.pt,.npy"
                  onChange={handleMriFileUpload}
                  style={{ position: 'absolute', top: 0, left: 0, width: '100%', height: '100%', opacity: 0, cursor: 'pointer' }}
                />
              </div>
            </div>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem', marginBottom: '1.25rem' }}>
            <Sliders size={20} color="#38bdf8" />
            <h3 style={{ margin: 0, color: '#f8fafc', fontSize: '1.15rem' }}>Patient Parameters & Cognitive Battery</h3>
          </div>

          <form onSubmit={handleRunDiagnosis} style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
            {/* Model Checkpoint Selector */}
            <div>
              <label style={{ display: 'block', fontSize: '0.82rem', color: '#cbd5e1', marginBottom: '0.35rem', fontWeight: 600 }}>
                Active Federated / Centralized Checkpoint
              </label>
              <select
                value={selectedCheckpoint}
                onChange={(e) => setSelectedCheckpoint(e.target.value)}
                disabled={loading}
                style={{ width: '100%', background: '#0f172a', border: '1px solid #38bdf8', color: '#f8fafc', padding: '0.65rem', borderRadius: '6px', fontSize: '0.85rem' }}
              >
                {checkpoints.length === 0 ? (
                  <option value="">Default Best Global Model (experiments/)</option>
                ) : (
                  checkpoints.map((ckpt) => (
                    <option key={ckpt.id} value={ckpt.path}>
                      {ckpt.label}
                    </option>
                  ))
                )}
              </select>
            </div>

            {/* Demographics Row */}
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1rem' }}>
              <div>
                <label style={{ display: 'block', fontSize: '0.82rem', color: '#cbd5e1', marginBottom: '0.35rem', fontWeight: 600 }}>
                  Patient Age ({age} yrs)
                </label>
                <input
                  type="number"
                  min={40}
                  max={105}
                  value={age}
                  onChange={(e) => setAge(Number(e.target.value))}
                  style={{ width: '100%', background: '#0f172a', border: '1px solid #334155', color: '#f8fafc', padding: '0.6rem', borderRadius: '6px' }}
                />
              </div>

              <div>
                <label style={{ display: 'block', fontSize: '0.82rem', color: '#cbd5e1', marginBottom: '0.35rem', fontWeight: 600 }}>
                  Biological Gender
                </label>
                <select
                  value={gender}
                  onChange={(e) => setGender(e.target.value)}
                  style={{ width: '100%', background: '#0f172a', border: '1px solid #334155', color: '#f8fafc', padding: '0.6rem', borderRadius: '6px' }}
                >
                  <option value="female">Female</option>
                  <option value="male">Male</option>
                </select>
              </div>
            </div>

            {/* MMSE & CDR-SB */}
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1rem' }}>
              <div>
                <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '0.35rem' }}>
                  <label style={{ fontSize: '0.82rem', color: '#cbd5e1', fontWeight: 600 }}>MMSE Score (0-30)</label>
                  <strong style={{ color: mmse >= 27 ? '#4ade80' : mmse >= 21 ? '#fbbf24' : '#f87171', fontSize: '0.85rem' }}>{mmse}</strong>
                </div>
                <input
                  type="range"
                  min={0}
                  max={30}
                  step={1}
                  value={mmse}
                  onChange={(e) => setMmse(Number(e.target.value))}
                  style={{ width: '100%', accentColor: '#38bdf8' }}
                />
                <span style={{ fontSize: '0.7rem', color: '#64748b' }}>≥27 Normal • 21-26 Mild • ≤20 Impaired</span>
              </div>

              <div>
                <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '0.35rem' }}>
                  <label style={{ fontSize: '0.82rem', color: '#cbd5e1', fontWeight: 600 }}>CDR-SB (0-18)</label>
                  <strong style={{ color: cdrSb === 0 ? '#4ade80' : cdrSb <= 2 ? '#fbbf24' : '#f87171', fontSize: '0.85rem' }}>{cdrSb}</strong>
                </div>
                <input
                  type="range"
                  min={0}
                  max={18}
                  step={0.5}
                  value={cdrSb}
                  onChange={(e) => setCdrSb(Number(e.target.value))}
                  style={{ width: '100%', accentColor: '#a855f7' }}
                />
                <span style={{ fontSize: '0.7rem', color: '#64748b' }}>0 None • 0.5-4.0 Mild • &gt;4.0 Mod/Severe</span>
              </div>
            </div>

            {/* ADAS-Cog-13 & FAQ */}
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1rem' }}>
              <div>
                <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '0.35rem' }}>
                  <label style={{ fontSize: '0.82rem', color: '#cbd5e1', fontWeight: 600 }}>ADAS-Cog-13 (0-85)</label>
                  <strong style={{ color: adasCog <= 12 ? '#4ade80' : adasCog <= 25 ? '#fbbf24' : '#f87171', fontSize: '0.85rem' }}>{adasCog}</strong>
                </div>
                <input
                  type="range"
                  min={0}
                  max={85}
                  step={0.5}
                  value={adasCog}
                  onChange={(e) => setAdasCog(Number(e.target.value))}
                  style={{ width: '100%', accentColor: '#38bdf8' }}
                />
                <span style={{ fontSize: '0.7rem', color: '#64748b' }}>Higher indicates worse cognitive deficit</span>
              </div>

              <div>
                <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '0.35rem' }}>
                  <label style={{ fontSize: '0.82rem', color: '#cbd5e1', fontWeight: 600 }}>FAQ Score (0-30)</label>
                  <strong style={{ color: faq <= 2 ? '#4ade80' : faq <= 8 ? '#fbbf24' : '#f87171', fontSize: '0.85rem' }}>{faq}</strong>
                </div>
                <input
                  type="range"
                  min={0}
                  max={30}
                  step={1}
                  value={faq}
                  onChange={(e) => setFaq(Number(e.target.value))}
                  style={{ width: '100%', accentColor: '#a855f7' }}
                />
                <span style={{ fontSize: '0.7rem', color: '#64748b' }}>Daily activity functional impairment</span>
              </div>
            </div>

            {/* Genetic Biomarker (APOE-4) */}
            <div>
              <label style={{ display: 'block', fontSize: '0.82rem', color: '#cbd5e1', marginBottom: '0.35rem', fontWeight: 600 }}>
                APOE-ε4 Allele Count (Genetic Risk Factor)
              </label>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: '0.75rem' }}>
                {[0, 1, 2].map((count) => (
                  <button
                    key={count}
                    type="button"
                    onClick={() => setApoe4(count)}
                    style={{
                      background: apoe4 === count ? '#0284c7' : '#0f172a',
                      color: '#ffffff',
                      border: `1px solid ${apoe4 === count ? '#38bdf8' : '#334155'}`,
                      borderRadius: '6px',
                      padding: '0.55rem',
                      fontSize: '0.85rem',
                      fontWeight: 600,
                      cursor: 'pointer',
                    }}
                  >
                    {count === 0 ? '0 (None)' : count === 1 ? '1 (Hetero)' : '2 (Homo)'}
                  </button>
                ))}
              </div>
            </div>

            {/* 3D MRI Input Mode */}
            <div style={{ background: '#0f172a', border: '1px solid #334155', borderRadius: '8px', padding: '1rem' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.6rem' }}>
                <Brain size={16} color="#38bdf8" />
                <span style={{ fontSize: '0.85rem', fontWeight: 600, color: '#f8fafc' }}>
                  3D Structural MRI Source
                </span>
              </div>

              <div style={{ display: 'flex', gap: '1rem', marginBottom: '0.75rem', flexWrap: 'wrap' }}>
                <label style={{ fontSize: '0.8rem', color: '#cbd5e1', display: 'flex', alignItems: 'center', gap: '0.4rem', cursor: 'pointer' }}>
                  <input
                    type="radio"
                    name="mri_source"
                    value="synthetic"
                    checked={mriSource === 'synthetic' && !mriFile}
                    onChange={() => {
                      setMriSource('synthetic');
                      setMriFile(null);
                    }}
                  />
                  Auto-Synthesize 3D Voxel Scan
                </label>
                <label style={{ fontSize: '0.8rem', color: '#cbd5e1', display: 'flex', alignItems: 'center', gap: '0.4rem', cursor: 'pointer' }}>
                  <input
                    type="radio"
                    name="mri_source"
                    value="sample_index"
                    checked={mriSource === 'sample_index'}
                    onChange={() => {
                      setMriSource('sample_index');
                      setMriFile(null);
                    }}
                  />
                  Pick From Test Cohort Bank
                </label>
                {mriFile && (
                  <span style={{ fontSize: '0.78rem', color: '#4ade80', fontWeight: 600, display: 'flex', alignItems: 'center', gap: '0.3rem' }}>
                    <CheckCircle2 size={14} /> Using Uploaded: {mriFile.name}
                  </span>
                )}
              </div>

              {mriSource === 'sample_index' && (
                <div style={{ marginTop: '0.5rem' }}>
                  <label style={{ display: 'block', fontSize: '0.75rem', color: '#94a3b8', marginBottom: '0.2rem' }}>
                    Select Test Subject Index (0-179)
                  </label>
                  <input
                    type="number"
                    min={0}
                    max={179}
                    value={selectedSampleIndex}
                    onChange={(e) => setSelectedSampleIndex(Number(e.target.value))}
                    style={{ width: '100%', background: '#1e293b', border: '1px solid #334155', color: '#f8fafc', padding: '0.4rem', borderRadius: '4px' }}
                  />
                </div>
              )}
            </div>

            {/* Run Inference Button */}
            <button
              type="submit"
              disabled={loading}
              style={{
                background: loading ? '#475569' : 'linear-gradient(135deg, #0284c7 0%, #0369a1 100%)',
                color: '#ffffff',
                border: 'none',
                padding: '0.9rem 1.5rem',
                borderRadius: '8px',
                fontSize: '1rem',
                fontWeight: 700,
                cursor: loading ? 'not-allowed' : 'pointer',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                gap: '0.6rem',
                boxShadow: '0 4px 12px rgba(2, 132, 199, 0.3)',
                transition: 'all 0.2s ease',
              }}
            >
              {loading ? (
                <>
                  <Activity size={20} className="animate-spin" />
                  Running Neural Fusion & 3D Grad-CAM...
                </>
              ) : (
                <>
                  <Brain size={20} />
                  EXECUTE MULTIMODAL DIAGNOSIS
                  <ArrowRight size={18} />
                </>
              )}
            </button>
          </form>
        </div>

        {/* RIGHT COLUMN: REAL-TIME DIAGNOSTIC REPORT */}
        <div>
          {!diagnosisResult && !loading && (
            <div style={{ background: '#1e293b', border: '2px dashed #334155', borderRadius: '12px', padding: '3.5rem 2rem', textAlign: 'center', color: '#64748b' }}>
              <Brain size={48} color="#475569" style={{ margin: '0 auto 1rem auto' }} />
              <h3 style={{ color: '#94a3b8', margin: '0 0 0.5rem 0' }}>No Active Diagnosis Generated</h3>
              <p style={{ fontSize: '0.9rem', maxWidth: '420px', margin: '0 auto 1.5rem auto' }}>
                Upload a test report CSV / 3D MRI scan or select a preset, then click <strong>"Execute Multimodal Diagnosis"</strong>.
              </p>
              <button
                type="button"
                onClick={() => loadPreset(PRESET_CASES[1])}
                style={{ background: '#0f172a', border: '1px solid #334155', color: '#38bdf8', padding: '0.5rem 1rem', borderRadius: '6px', fontSize: '0.85rem', cursor: 'pointer', fontWeight: 600 }}
              >
                Quick Load MCI Demo Case
              </button>
            </div>
          )}

          {diagnosisResult && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
              {/* PRIMARY DIAGNOSTIC CARD */}
              <div style={{ background: '#1e293b', border: `1px solid ${getPredictionColor(diagnosisResult.prediction.class_name)}`, borderRadius: '12px', padding: '1.5rem', boxShadow: '0 8px 24px rgba(0,0,0,0.3)' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: '1rem', marginBottom: '1.25rem' }}>
                  <div>
                    <span style={{ fontSize: '0.75rem', color: '#94a3b8', textTransform: 'uppercase', letterSpacing: '0.05em', fontWeight: 700 }}>
                      Multimodal Diagnosis Result
                    </span>
                    <h2 style={{ margin: '0.2rem 0', color: getPredictionColor(diagnosisResult.prediction.class_name), fontSize: '1.8rem', fontWeight: 800 }}>
                      {diagnosisResult.prediction.class_name}
                    </h2>
                    <span style={{ fontSize: '0.85rem', color: '#cbd5e1' }}>
                      Diagnostic Confidence: <strong style={{ color: '#ffffff', fontSize: '1.1rem' }}>{(diagnosisResult.prediction.confidence * 100).toFixed(1)}%</strong>
                    </span>
                  </div>

                  <div style={{ background: '#0f172a', border: '1px solid #334155', borderRadius: '8px', padding: '0.75rem 1rem', fontSize: '0.8rem', color: '#94a3b8' }}>
                    <div>Model: <strong style={{ color: '#38bdf8' }}>{diagnosisResult.model_info.model_type}</strong></div>
                    <div>Checkpoint: <code style={{ color: '#cbd5e1' }}>{diagnosisResult.model_info.checkpoint_path.split(/[\\/]/).pop()}</code></div>
                  </div>
                </div>

                {/* Class Probability Distribution */}
                <div>
                  <span style={{ fontSize: '0.75rem', color: '#94a3b8', fontWeight: 600, display: 'block', marginBottom: '0.5rem' }}>
                    Class Probability Distribution (Softmax):
                  </span>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '0.4rem' }}>
                    {Object.entries(diagnosisResult.prediction.probabilities).map(([cls, prob]) => {
                      const pct = Math.round(prob * 100);
                      const isSelected = cls === diagnosisResult.prediction.class_name;
                      return (
                        <div key={cls}>
                          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.78rem', color: isSelected ? '#f8fafc' : '#94a3b8', marginBottom: '0.2rem' }}>
                            <span style={{ fontWeight: isSelected ? 700 : 400 }}>{cls}</span>
                            <strong>{pct}%</strong>
                          </div>
                          <div style={{ width: '100%', height: '6px', background: '#0f172a', borderRadius: '3px', overflow: 'hidden' }}>
                            <div style={{ width: `${pct}%`, height: '100%', background: getPredictionColor(cls) }} />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              </div>

              {/* 3D GRAD-CAM HEATMAP VISUALIZER */}
              <div style={{ background: '#1e293b', border: '1px solid #334155', borderRadius: '12px', padding: '1.5rem' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1rem', flexWrap: 'wrap', gap: '0.5rem' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                    <Layers size={18} color="#38bdf8" />
                    <h3 style={{ margin: 0, color: '#f8fafc', fontSize: '1rem' }}>3D Structural MRI Grad-CAM Localization</h3>
                  </div>

                  {/* Slice Selector Buttons */}
                  <div style={{ display: 'flex', gap: '0.4rem', background: '#0f172a', padding: '0.25rem', borderRadius: '6px' }}>
                    {(['axial', 'sagittal', 'coronal'] as const).map((view) => (
                      <button
                        key={view}
                        type="button"
                        onClick={() => setActiveSliceView(view)}
                        style={{
                          background: activeSliceView === view ? '#0284c7' : 'transparent',
                          color: activeSliceView === view ? '#ffffff' : '#94a3b8',
                          border: 'none',
                          padding: '0.3rem 0.75rem',
                          borderRadius: '4px',
                          fontSize: '0.75rem',
                          fontWeight: 600,
                          cursor: 'pointer',
                          textTransform: 'capitalize',
                        }}
                      >
                        {view}
                      </button>
                    ))}
                  </div>
                </div>

                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(130px, 1fr))', gap: '1rem', marginBottom: '1rem' }}>
                  {(['axial', 'sagittal', 'coronal'] as const).map((view) => (
                    <div
                      key={view}
                      onClick={() => setActiveSliceView(view)}
                      style={{
                        background: '#0f172a',
                        border: `2px solid ${activeSliceView === view ? '#38bdf8' : '#334155'}`,
                        borderRadius: '8px',
                        padding: '0.5rem',
                        cursor: 'pointer',
                        textAlign: 'center',
                      }}
                    >
                      <img
                        src={diagnosisResult.imaging_explanation.slice_images[view]}
                        alt={`${view} brain slice`}
                        style={{ width: '100%', borderRadius: '4px', display: 'block' }}
                      />
                      <span style={{ fontSize: '0.72rem', color: activeSliceView === view ? '#38bdf8' : '#94a3b8', fontWeight: 600, display: 'block', marginTop: '0.3rem', textTransform: 'capitalize' }}>
                        {view} View {activeSliceView === view && '★'}
                      </span>
                    </div>
                  ))}
                </div>

                <span style={{ fontSize: '0.72rem', color: '#64748b', display: 'block' }}>
                  Target activation layer: <code>{diagnosisResult.imaging_explanation.target_layer}</code>. High intensity highlights neurodegeneration and ventricular expansion.
                </span>
              </div>

              {/* MULTIMODAL MODALITY ABLATION GAUGE */}
              <div style={{ background: '#1e293b', border: '1px solid #334155', borderRadius: '12px', padding: '1.5rem' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.75rem' }}>
                  <Activity size={18} color="#a855f7" />
                  <h3 style={{ margin: 0, color: '#f8fafc', fontSize: '1rem' }}>Modality Contribution Share</h3>
                </div>

                <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
                  <div>
                    <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.82rem', marginBottom: '0.3rem', color: '#cbd5e1' }}>
                      <span>3D Structural MRI Brain Features</span>
                      <strong style={{ color: '#38bdf8' }}>{diagnosisResult.multimodal_explanation.contributions.mri_percentage}%</strong>
                    </div>
                    <div style={{ width: '100%', height: '10px', background: '#0f172a', borderRadius: '5px', overflow: 'hidden' }}>
                      <div style={{ width: `${diagnosisResult.multimodal_explanation.contributions.mri_percentage}%`, height: '100%', background: '#38bdf8' }} />
                    </div>
                  </div>

                  <div>
                    <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.82rem', marginBottom: '0.3rem', color: '#cbd5e1' }}>
                      <span>Tabular Cognitive & Genetic Scores</span>
                      <strong style={{ color: '#a855f7' }}>{diagnosisResult.multimodal_explanation.contributions.clinical_percentage}%</strong>
                    </div>
                    <div style={{ width: '100%', height: '10px', background: '#0f172a', borderRadius: '5px', overflow: 'hidden' }}>
                      <div style={{ width: `${diagnosisResult.multimodal_explanation.contributions.clinical_percentage}%`, height: '100%', background: '#a855f7' }} />
                    </div>
                  </div>
                </div>
              </div>

              {/* SHAP CLINICAL FEATURE ATTRIBUTION */}
              <div style={{ background: '#1e293b', border: '1px solid #334155', borderRadius: '12px', padding: '1.5rem' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.75rem' }}>
                  <BarChart3 size={18} color="#22c55e" />
                  <h3 style={{ margin: 0, color: '#f8fafc', fontSize: '1rem' }}>Clinical Feature Attribution (SHAP Decomposition)</h3>
                </div>
                <span style={{ fontSize: '0.75rem', color: '#94a3b8', display: 'block', marginBottom: '1rem' }}>
                  Green (+) pushes diagnosis towards {diagnosisResult.prediction.class_name}; Red (-) opposes.
                </span>

                <div style={{ display: 'flex', flexDirection: 'column', gap: '0.6rem' }}>
                  {diagnosisResult.clinical_explanation.features.map((feat) => {
                    const isPos = feat.direction === 'positive';
                    const absScore = Math.min(Math.abs(feat.importance) * 100, 100);
                    return (
                      <div key={feat.feature} style={{ display: 'grid', gridTemplateColumns: '110px 65px 1fr 65px', alignItems: 'center', gap: '0.75rem', fontSize: '0.8rem' }}>
                        <span style={{ color: '#f8fafc', fontWeight: 600 }}>{feat.feature.toUpperCase()}</span>
                        <span style={{ color: '#94a3b8' }}>val: {feat.value}</span>
                        <div style={{ width: '100%', height: '8px', background: '#0f172a', borderRadius: '4px', overflow: 'hidden' }}>
                          <div style={{ width: `${absScore}%`, height: '100%', background: isPos ? '#22c55e' : '#ef4444' }} />
                        </div>
                        <span style={{ color: isPos ? '#4ade80' : '#f87171', fontWeight: 700, textAlign: 'right' }}>
                          {isPos ? `+${feat.importance.toFixed(3)}` : feat.importance.toFixed(3)}
                        </span>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
