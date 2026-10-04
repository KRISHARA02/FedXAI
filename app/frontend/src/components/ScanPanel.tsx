import React, { useEffect, useRef, useState } from 'react';
import { ChevronLeft, ChevronRight, ChevronsLeft, ChevronsRight, Maximize2, Minimize2 } from 'lucide-react';
import { api } from '../services/api';
import { ScanPlane, Visit, VisitScans, VolumeName } from '../types';
import { ErrorNotice } from './Common';
import { dateTime, duration } from './format';

const PLANES: ScanPlane[] = ['axial', 'coronal', 'sagittal'];
const SLIDER_IDLE_MS = 150; // fetch a slice once the slider stops, not on every step
const POLL_MS = 5000;
const VOLUMES: Array<[VolumeName, string]> = [
  ['hippocampus', 'Hippocampus'], ['entorhinal', 'Entorhinal cortex'], ['ventricles', 'Ventricles'],
  ['whole_brain', 'Whole brain'], ['icv', 'Intracranial volume'],
];
const cm3 = (mm3: number | null | undefined) => (mm3 === null || mm3 === undefined ? '-' : `${(mm3 / 1000).toFixed(mm3 < 10000 ? 2 : 0)} cm³`);

/** MRI scans of one visit: upload a zip of DICOM files, see what was found, scroll through slices. */
export const ScanPanel: React.FC<{ visit: Visit; onValuesChanged: () => void }> = ({ visit, onValuesChanged }) => {
  const visitId = visit.id;
  const [data, setData] = useState<VisitScans | null>(null);
  const [file, setFile] = useState<string | null>(null);
  const [plane, setPlane] = useState<ScanPlane>('axial');
  const [index, setIndex] = useState(0);
  const [image, setImage] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const cache = useRef(new Map<string, string>());
  const input = useRef<HTMLInputElement>(null);
  const stage = useRef<HTMLDivElement>(null);
  const [fullscreen, setFullscreen] = useState(false);

  // Leaving the browser's own full screen (Esc) also closes the overlay.
  useEffect(() => {
    const sync = () => { if (!document.fullscreenElement) setFullscreen(false); };
    document.addEventListener('fullscreenchange', sync);
    return () => document.removeEventListener('fullscreenchange', sync);
  }, []);

  const show = (scans: VisitScans) => {
    setData(scans);
    const first = scans.scans.find((s) => s.kind === 't1') ?? scans.scans[0];
    setFile(first?.file ?? null);
    if (first) setIndex(Math.floor(first.slices.axial / 2));
    setPlane('axial');
  };

  useEffect(() => {
    setData(null);
    setImage(null);
    cache.current.forEach((url) => URL.revokeObjectURL(url));
    cache.current.clear();
    api.scans(visitId).then(show).catch((e) => setError(e.message));
  }, [visitId]);

  const running = data?.measurement?.status === 'running';
  useEffect(() => {
    if (!running) return undefined;
    const timer = window.setTimeout(() => api.scans(visitId).then(setData).catch((e) => setError(e.message)), POLL_MS);
    return () => window.clearTimeout(timer);
  }, [visitId, running, data]);

  const measure = async () => {
    setError(null);
    try {
      setData(await api.measureScans(visitId));
    } catch (err) {
      setError((err as Error).message);
    }
  };

  const applyVolumes = async () => {
    const volumes = data?.measurement?.volumes;
    if (!volumes) return;
    if (!window.confirm('Copy these brain volumes into this visit\'s values? Check them against the scan first.')) return;
    setError(null);
    try {
      await api.updateVisit(visitId, visit.clinical_stage, { ...visit.values, ...volumes });
      onValuesChanged();
    } catch (err) {
      setError((err as Error).message);
    }
  };

  useEffect(() => {
    if (!file) return undefined;
    const key = `${file}/${plane}/${index}`;
    const hit = cache.current.get(key);
    if (hit) { setImage(hit); return undefined; }
    const timer = window.setTimeout(() => {
      api.scanSlice(visitId, file, plane, index).then((url) => {
        cache.current.set(key, url);
        setImage(url);
      }).catch((e) => setError(e.message));
    }, SLIDER_IDLE_MS);
    return () => window.clearTimeout(timer);
  }, [visitId, file, plane, index]);

  const upload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const zip = e.target.files?.[0];
    e.target.value = '';
    if (!zip) return;
    if (data?.scans.length && !window.confirm('Replace this visit\'s MRI scans with the new upload?')) return;
    setBusy(true);
    setError(null);
    try {
      cache.current.clear();
      show(await api.uploadScans(visitId, zip));
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const scan = data?.scans.find((s) => s.file === file) ?? null;
  const count = scan ? scan.slices[plane] : 0;
  const step = (by: number) => setIndex((i) => Math.min(Math.max(i + by, 0), Math.max(count - 1, 0)));
  const onKey = (e: React.KeyboardEvent) => {
    const by = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1, PageDown: -10, PageUp: 10 }[e.key];
    if (by) { e.preventDefault(); step(by); }
    if (e.key === 'Escape' && fullscreen) toggleFullscreen();
  };
  // A page-filling overlay always works; true browser full screen is added where the browser allows it.
  const toggleFullscreen = () => {
    if (fullscreen) {
      setFullscreen(false);
      if (document.fullscreenElement) document.exitFullscreen().catch(() => undefined);
      return;
    }
    setFullscreen(true);
    stage.current?.requestFullscreen?.().catch(() => undefined);
    window.setTimeout(() => stage.current?.focus(), 0);
  };
  const ranges = data?.normal_ranges;

  return (
    <div className="card stack">
      <div className="card-title" style={{ marginBottom: 0 }}>
        <h2>MRI scans</h2>
        <button className="btn btn-small" type="button" disabled={busy} onClick={() => input.current?.click()}>
          {busy ? 'Converting...' : data?.scans.length ? 'Replace scans' : 'Upload scans (.zip)'}
        </button>
        <input ref={input} type="file" accept=".zip,application/zip" hidden onChange={upload} />
      </div>
      <ErrorNotice error={error} />
      {!data ? <p className="muted small">Loading...</p> : data.scans.length === 0 ? (
        <p className="small secondary" style={{ margin: 0 }}>
          No scans for this visit. Upload a .zip of the visit's DICOM files. T1 (MP-RAGE), FLAIR, T2-Star and PD/T2 series
          are kept; setup scans are ignored. Scans stay on this hospital's node.
        </p>
      ) : (
        <>
          <div className="scan-tabs" role="tablist" aria-label="Scan type">
            {data.scans.map((s) => (
              <button key={s.file} type="button" role="tab" aria-selected={s.file === file}
                      className={`btn btn-small ${s.file === file ? 'selected' : ''}`}
                      onClick={() => { setFile(s.file); setIndex(Math.floor(s.slices[plane] / 2)); }}>
                {s.label.split(':')[0]}{s.echo && s.file.includes('echo') ? ` (echo ${s.echo})` : ''}
              </button>
            ))}
          </div>
          {scan && (
            <>
              <p className="small secondary" style={{ margin: 0 }}>
                {scan.label} · {scan.series_description} · {scan.shape.join('×')} voxels of {scan.voxel_mm.join('×')} mm
                {scan.manufacturer && <> · {scan.manufacturer}{scan.field_strength_t ? ` ${scan.field_strength_t} T` : ''}</>}
              </p>
              {scan.warnings.map((w) => <div key={w} className="notice notice-warn small">{w}</div>)}
              <div className={`scan-stage ${fullscreen ? 'is-full' : ''}`} ref={stage} tabIndex={0} onKeyDown={onKey}
                   aria-label="Scan viewer: left and right arrow keys change the slice">
                <div className="scan-viewer">
                  {image ? <img src={image} alt={`${scan.label.split(':')[0]} ${plane} slice ${index + 1} of ${count}`} /> : <span className="muted small">Loading slice...</span>}
                </div>
                <div className="row scan-controls">
                  {PLANES.map((p) => (
                    <button key={p} type="button" className={`btn btn-small ${p === plane ? 'selected' : ''}`}
                            onClick={() => { setPlane(p); setIndex(Math.floor(scan.slices[p] / 2)); }}>{p}</button>
                  ))}
                  <div className="slice-nav">
                    <button type="button" className="btn btn-small" onClick={() => step(-10)} disabled={index === 0} aria-label="Back 10 slices"><ChevronsLeft size={15} /></button>
                    <button type="button" className="btn btn-small" onClick={() => step(-1)} disabled={index === 0} aria-label="Previous slice"><ChevronLeft size={15} /></button>
                    <span className="small secondary mono">Slice {index + 1} / {count}</span>
                    <button type="button" className="btn btn-small" onClick={() => step(1)} disabled={index >= count - 1} aria-label="Next slice"><ChevronRight size={15} /></button>
                    <button type="button" className="btn btn-small" onClick={() => step(10)} disabled={index >= count - 1} aria-label="Forward 10 slices"><ChevronsRight size={15} /></button>
                  </div>
                  <button type="button" className="btn btn-small" onClick={toggleFullscreen}>
                    {fullscreen ? <><Minimize2 size={14} /> Exit full screen</> : <><Maximize2 size={14} /> Full screen</>}
                  </button>
                </div>
                <p className="small muted" style={{ margin: 0 }}>Tip: click the scan, then use the ← → arrow keys to step through slices.</p>
              </div>
            </>
          )}
          <p className="small muted" style={{ margin: 0 }}>Uploaded {dateTime(data.uploaded_at)} by {data.uploaded_by}.</p>

          {data.scans.some((s) => s.kind === 't1') && (
            <div className="well stack">
              <div className="card-title" style={{ marginBottom: 0 }}>
                <h3 style={{ margin: 0 }}>Brain volumes from the T1 scan</h3>
                <button className="btn btn-small" type="button" disabled={running} onClick={measure}>
                  {running ? 'Measuring...' : data.measurement ? 'Measure again' : 'Measure brain volumes'}
                </button>
              </div>
              {!data.measurement && (
                <p className="small secondary" style={{ margin: 0 }}>
                  FastSurfer outlines the hippocampus, entorhinal cortex, ventricles and whole brain on the scan and measures
                  them. It takes a few minutes and runs on this hospital's node.
                </p>
              )}
              {running && (
                <p className="small secondary" style={{ margin: 0 }}>
                  Measuring since {dateTime(data.measurement!.started_at)}
                  ({duration((Date.now() - new Date(data.measurement!.started_at).getTime()) / 1000)} so far). This page updates by itself.
                </p>
              )}
              {data.measurement?.status === 'failed' && <div className="notice notice-error small">{data.measurement.error}</div>}
              {data.measurement?.status === 'done' && data.measurement.volumes && (
                <>
                  <table className="table">
                    <thead>
                      <tr><th>Region</th><th className="num">Measured on the scan</th><th className="num">Normal range</th>
                        <th className="num">In the visit's values</th></tr>
                    </thead>
                    <tbody>
                      {VOLUMES.map(([key, label]) => {
                        const measured = data.measurement!.volumes![key];
                        const range = ranges?.volumes[key];
                        const outside = range && measured !== undefined && (measured < range.low || measured > range.high);
                        return (
                          <tr key={key}>
                            <td>{label}</td>
                            <td className="num">
                              <span style={{ color: outside ? 'var(--amber)' : undefined }}>{cm3(measured)}</span>
                              {outside && <div className="small" style={{ color: 'var(--amber)' }}>{measured < range.low ? 'below' : 'above'} normal range</div>}
                            </td>
                            <td className="num">
                              {range ? <>{cm3(range.low)} – {cm3(range.high)}<div className="small muted">median {cm3(range.median)}</div></> : '-'}
                            </td>
                            <td className="num">{cm3(visit.values[key])}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                  {ranges && (
                    <p className="small muted" style={{ margin: 0 }}>
                      Normal range: 5th to 95th percentile of cognitively normal {ranges.sex === 1 ? 'men' : 'women'} in this hospital's
                      cohort{ranges.age_window !== null ? ` aged ${ranges.age - ranges.age_window} to ${ranges.age + ranges.age_window}` : ' (all ages; too few of the patient\'s age)'}
                      {Object.values(ranges.volumes)[0] ? `, ${Object.values(ranges.volumes)[0]!.n} people` : ''}. A value outside it is a prompt to look
                      closer, not a diagnosis. In this prototype the cohort is synthetic.
                    </p>
                  )}
                  {data.measurement.calibrated && (
                    <p className="small muted" style={{ margin: 0 }}>
                      Calibrated to the scale the model was trained on (FreeSurfer v6, fitted on ADNI participants
                      {data.measurement.calibration_fitted_at ? ` on ${dateTime(data.measurement.calibration_fitted_at)}` : ''}).
                    </p>
                  )}
                  {!data.measurement.calibrated && (
                    <div className="notice notice-warn small">
                      Not yet calibrated: FastSurfer measures slightly differently from the FreeSurfer versions the model was
                      trained on, and intracranial volume is estimated from the brain mask. Treat these as approximate until the
                      calibration step is done.
                    </div>
                  )}
                  <div className="row">
                    <button className="btn btn-small" type="button" onClick={applyVolumes}>Use in this visit's values</button>
                    <span className="small muted">Measured {dateTime(data.measurement.finished_at)}.</span>
                  </div>
                </>
              )}
            </div>
          )}
        </>
      )}
    </div>
  );
};
