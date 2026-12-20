import { useCallback, useEffect, useRef, useState } from 'react';
import type { KeyboardEvent as ReactKeyboardEvent, ReactNode } from 'react';
import {
  Activity, ArrowDown, ArrowRight, ArrowUpRight, BarChart3, BookOpen, Check,
  CheckCircle2, ChevronDown, ChevronRight, Clock3, Copy, Cpu, Database,
  FileText, Image, Info, Layers3, LoaderCircle, Menu, Network, RefreshCw,
  ScanLine, ShieldCheck, Sparkles, TriangleAlert, Upload, X,
} from 'lucide-react';
import { api, percentage } from './api';
import type { Analytics, Health, Model, Modality, PairedEvaluations, Prediction, Registry } from './api';
import { readImageUpload } from './imageUpload';
import type { UploadedImage } from './imageUpload';
import { ConfusionMatrix } from './ConfusionMatrix';
import { EvaluationSummary } from './EvaluationSummary';

type Page = 'analyze' | 'data' | 'models' | 'guide';
const navigation = [
  { id: 'analyze' as const, name: 'Analysis studio', icon: ScanLine },
  { id: 'data' as const, name: 'Data observatory', icon: BarChart3 },
  { id: 'models' as const, name: 'Model lab', icon: Cpu },
  { id: 'guide' as const, name: 'How it works', icon: BookOpen },
];
const formatNumber = (value: unknown) => typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value.toLocaleString('en-US') : '—';
const friendlyLabel = (value: string) => value.replaceAll('_', ' ').replace(/\b\w/g, (letter) => letter.toUpperCase());
export const selectableModel = (model: Model) => model.status === 'ready' && model.experimental !== true
  && !(model.modality === 'image' && model.task === 'six_class');

export function taskDefaultModel(registry: Registry | null, task: Model['task'], modality: Modality = 'text'): string {
  if (!registry) return '';
  const models = registry.models.filter((model) => selectableModel(model) && model.task === task && (model.modality || 'text') === modality);
  const preferred = modality === 'text' ? (task === 'binary' ? registry.selected_model_id : registry.selected_six_class_model_id)
    : modality === 'image' ? (task === 'binary' ? registry.selected_image_model_id : registry.selected_image_six_class_model_id)
      : task === 'binary' ? registry.selected_multimodal_model_id : registry.selected_multimodal_six_class_model_id;
  return models.find((model) => model.id === preferred)?.id || models.find((model) => model.selected)?.id || models[0]?.id || '';
}

export default function App() {
  const [page, setPage] = useState<Page>('analyze');
  const [menuOpen, setMenuOpen] = useState(false);
  const menuButtonRef = useRef<HTMLButtonElement>(null);
  const sidebarRef = useRef<HTMLElement>(null);
  const menuWasOpen = useRef(false);
  const [registry, setRegistry] = useState<Registry | null>(null);
  const [health, setHealth] = useState<Health | null>(null);
  const [analytics, setAnalytics] = useState<Analytics | null>(null);
  const [analyticsError, setAnalyticsError] = useState('');
  const [evaluations, setEvaluations] = useState<PairedEvaluations | null>(null);
  const [evaluationError, setEvaluationError] = useState('');
  const [connectionError, setConnectionError] = useState('');
  const [connecting, setConnecting] = useState(true);
  const [selectedModel, setSelectedModel] = useState('');
  const [modality, setModality] = useState<Modality>('text');
  const connectionSequence = useRef(0);
  const closeMenu = useCallback(() => { setMenuOpen(false); }, []);

  useEffect(() => {
    if (!menuOpen) {
      if (menuWasOpen.current) menuButtonRef.current?.focus();
      menuWasOpen.current = false;
      return;
    }
    menuWasOpen.current = true;
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    const focusable = () => Array.from(sidebarRef.current?.querySelectorAll<HTMLButtonElement>('button:not(:disabled), a[href], [tabindex="0"]') || []);
    focusable()[0]?.focus();
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') { event.preventDefault(); closeMenu(); }
      if (event.key !== 'Tab') return;
      const controls = focusable();
      const first = controls[0]; const last = controls.at(-1);
      if (!first || !last) return;
      if (!sidebarRef.current?.contains(document.activeElement) || (event.shiftKey && document.activeElement === first)) {
        event.preventDefault(); (event.shiftKey ? last : first).focus();
      } else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first.focus(); }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => { window.removeEventListener('keydown', onKeyDown); document.body.style.overflow = previousOverflow; };
  }, [menuOpen, closeMenu]);

  const reconnect = useCallback(async () => {
    const sequence = ++connectionSequence.current;
    setConnecting(true);
    setAnalyticsError('');
    setEvaluationError(''); setEvaluations(null);
    // Aggregate evaluation evidence is optional and must not delay a working text connection.
    if (typeof api.evaluations === 'function') void api.evaluations().then((value) => {
      if (sequence === connectionSequence.current) setEvaluations(value);
    }).catch(() => {
      if (sequence === connectionSequence.current) setEvaluationError('The matched-cohort report could not be verified. Historical model metrics remain available; reconnect to retry.');
    });
    const [healthResponse, modelResponse, analyticsResponse] = await Promise.allSettled([
      api.health(), api.models(), api.analytics(),
    ]);
    if (sequence !== connectionSequence.current) return;
    if (healthResponse.status === 'fulfilled') {
      setHealth(healthResponse.value);
      setConnectionError('');
    } else {
      setHealth(null);
      setConnectionError(healthResponse.reason instanceof Error ? healthResponse.reason.message : 'API unavailable.');
    }
    if (modelResponse.status === 'fulfilled') {
      const value = modelResponse.value;
      setRegistry(value);
      setSelectedModel((current) => value.models.some((model) => model.id === current && selectableModel(model))
        ? current : taskDefaultModel(value, 'binary') || taskDefaultModel(value, 'six_class'));
    } else {
      setRegistry(null);
      setSelectedModel('');
      if (healthResponse.status === 'fulfilled') setConnectionError('The model registry could not be loaded. Please reconnect.');
    }
    if (analyticsResponse.status === 'fulfilled') setAnalytics(analyticsResponse.value);
    else {
      setAnalytics(null);
      setAnalyticsError('Dataset analytics could not be loaded. Reconnect to retrieve the verified audit and training scope.');
    }
    setConnecting(false);
  }, []);

  useEffect(() => { void reconnect(); return () => { connectionSequence.current += 1; }; }, [reconnect]);
  const model = registry?.models.find((item) => item.id === selectedModel);
  const pageName = navigation.find((item) => item.id === page)?.name;

  const navigate = (next: Page) => { setPage(next); if (menuOpen) closeMenu(); };
  return (
    <div className="app-shell">
      {menuOpen && <button className="menu-scrim" onClick={closeMenu} aria-label="Close navigation" />}
      <aside ref={sidebarRef} className={`sidebar ${menuOpen ? 'is-open' : ''}`} role={menuOpen ? 'dialog' : undefined} aria-modal={menuOpen ? true : undefined} aria-label={menuOpen ? 'Workspace navigation' : undefined}>
        <button className="brand" onClick={() => navigate('analyze')} aria-label="Verity home">
          <span className="brand-mark"><svg viewBox="0 0 40 40" aria-hidden="true"><path d="m8 12 12 21 12-21M16 12l4 8 4-8" /></svg></span>
          <span>verity<span className="brand-period">.</span></span>
        </button>
        <div className="workspace-badge"><span className="workspace-icon"><Layers3 size={16} /></span><span>Research workspace<small>Fakeddit · Local models</small></span><ChevronDown size={14} /></div>
        <div className="nav-caption">WORKSPACE</div>
        <nav aria-label="Main navigation">
          {navigation.map(({ id, name, icon: Icon }) => <button key={id} className={`nav-item ${page === id ? 'active' : ''}`} onClick={() => navigate(id)} aria-current={page === id ? 'page' : undefined}><Icon size={18} /><span>{name}</span>{page === id && <span className="nav-dot" />}</button>)}
        </nav>
        <div className="sidebar-note"><span className="note-icon"><Sparkles size={17} /></span><p>Intelligence with<br /><strong>transparency built in.</strong></p><span>Real models. Verified metrics.<br />Every result has context.</span><button onClick={() => navigate('guide')}>Explore the approach <ArrowUpRight size={14} /></button></div>
        <div className="sidebar-footer"><span className="local-avatar"><Network size={16} /></span><span>Local environment<small>Private research session</small></span><span className={`connection-dot ${health ? 'online' : ''}`} /></div>
      </aside>
      <div className="main-shell" inert={menuOpen}>
        <header className="topbar">
          <div className="breadcrumb"><button ref={menuButtonRef} className="mobile-menu icon-button" onClick={() => setMenuOpen(true)} aria-label="Open navigation" aria-expanded={menuOpen}><Menu size={21} /></button><span className="breadcrumb-workspace">Workspace</span><ChevronRight size={13} /><strong>{pageName}</strong></div>
          <div className="topbar-actions"><span className="research-tag">RESEARCH EDITION</span><button className={`api-status ${health ? 'connected' : ''}`} onClick={() => void reconnect()} disabled={connecting} aria-busy={connecting} title="Refresh API connection" aria-label="Refresh API connection"><span className="status-dot" />{connecting ? 'Connecting' : health ? 'API connected' : 'API offline'}<RefreshCw size={12} className={connecting ? 'spin' : ''} /></button></div>
        </header>
        <main className="main-content">
          {evaluations?.environment === 'private_staging' && <div className="staging-banner" role="status"><ShieldCheck size={17} /><div><strong>PRIVATE STAGING</strong><span>Isolated candidate inference · production models and defaults are unchanged.</span></div></div>}
          {connectionError && <div className="connection-alert" role="alert"><TriangleAlert size={17} /><span>{connectionError}</span><button onClick={() => void reconnect()} disabled={connecting}>Reconnect <RefreshCw size={13} /></button></div>}
          <div key={page} className="page-enter">
            {page === 'analyze' && <AnalysisStudio registry={registry} model={model} selectedModel={selectedModel} setSelectedModel={setSelectedModel} modality={modality} setModality={setModality} loading={connecting} health={health} onNavigate={navigate} evaluatedCandidates={evaluations?.available === true} />}
            {page === 'data' && <DataObservatory analytics={analytics} loading={connecting} error={analyticsError} capabilities={registry?.capabilities} />}
            {page === 'models' && <ModelLab models={registry?.models || []} selectedModel={selectedModel} defaultIds={[registry?.selected_model_id, registry?.selected_six_class_model_id, registry?.selected_image_model_id, registry?.selected_image_six_class_model_id, registry?.selected_multimodal_model_id, registry?.selected_multimodal_six_class_model_id].filter((id): id is string => Boolean(id))} onSelect={(id) => { setSelectedModel(id); setModality(registry?.models.find((item) => item.id === id)?.modality || 'text'); navigate('analyze'); }} loading={connecting} evaluations={evaluations} evaluationError={evaluationError} />}
            {page === 'guide' && <Guide />}
          </div>
          <footer className="page-footer"><span><span className="footer-emblem">v.</span> Thoughtful intelligence. Transparent results.</span><span>Fakeddit classification · Local inference</span></footer>
        </main>
      </div>
    </div>
  );
}

function PageIntro({ eyebrow, title, description, children }: { eyebrow: string; title: ReactNode; description: string; children?: ReactNode }) {
  return <div className="page-intro"><div><div className="eyebrow"><span />{eyebrow}</div><h1>{title}</h1><p>{description}</p></div>{children}</div>;
}

function AnalysisStudio({ registry, model, selectedModel, setSelectedModel, modality, setModality, loading, health, onNavigate, evaluatedCandidates }: {
  registry: Registry | null; model?: Model; selectedModel: string;
  setSelectedModel: (id: string) => void; modality: Modality; setModality: (value: Modality) => void; loading: boolean; health: Health | null; onNavigate: (page: Page) => void;
  evaluatedCandidates: boolean;
}) {
  const [text, setText] = useState('');
  const [image, setImage] = useState<UploadedImage | null>(null);
  const [readingImage, setReadingImage] = useState(false);
  const imageSequence = useRef(0);
  const [result, setResult] = useState<Prediction | null>(null);
  const [resultInput, setResultInput] = useState('');
  const [running, setRunning] = useState(false);
  const [error, setError] = useState('');
  const [copied, setCopied] = useState(false);
  const models = registry?.models.filter((item) => selectableModel(item) && (item.modality || 'text') === modality) || [];
  const task = model?.task || 'binary';
  const taskModels = models.filter((item) => item.task === task);
  const mediaEnabled = Boolean(health?.[`${modality}_available`] && registry?.capabilities[modality].available);
  const ready = Boolean(mediaEnabled && model && selectableModel(model) && (model.modality || 'text') === modality && !loading);
  const inputValid = (modality === 'image' || text.trim().length >= 3) && (modality === 'text' || image !== null);
  const inputKey = `${modality}\0${modality === 'image' ? '' : text}\0${modality === 'text' ? '' : image?.dataUrl || ''}`;
  const staleResult = Boolean(result && (inputKey !== resultInput || selectedModel !== result.model_id || !ready));
  useEffect(() => () => { imageSequence.current += 1; }, []);
  useEffect(() => {
    if (!loading && registry && !registry.models.some((item) => item.id === selectedModel && selectableModel(item) && (item.modality || 'text') === modality)) {
      const next = taskDefaultModel(registry, task, modality) || taskDefaultModel(registry, task === 'binary' ? 'six_class' : 'binary', modality);
      if (next !== selectedModel) setSelectedModel(next);
    }
  }, [registry, selectedModel, modality, task, loading, setSelectedModel]);
  const chooseImage = async (file?: File) => {
    const sequence = ++imageSequence.current;
    setImage(null); setError(''); setResult(null);
    if (!file) { setReadingImage(false); return; }
    setReadingImage(true);
    try { const upload = await readImageUpload(file); if (sequence === imageSequence.current) setImage(upload); }
    catch (failure) { if (sequence === imageSequence.current) setError(failure instanceof Error ? failure.message : 'The image could not be read.'); }
    finally { if (sequence === imageSequence.current) setReadingImage(false); }
  };
  const changeModality = (next: Modality) => {
    if (running) return;
    setModality(next); setError(''); setResult(null); setResultInput('');
    setSelectedModel(taskDefaultModel(registry, task, next) || taskDefaultModel(registry, task === 'binary' ? 'six_class' : 'binary', next));
  };
  const predict = async () => {
    if (running || readingImage || !ready || !inputValid) return;
    setRunning(true); setError(''); setResult(null);
    try {
      const value = modality === 'text' ? await api.predict(text, selectedModel)
        : modality === 'image' ? await api.predictImage(image!.dataUrl, selectedModel)
          : await api.predictMultimodal(text, image!.dataUrl, selectedModel);
      if (value.task !== task) throw new Error('The API returned a different classification task. No result has been displayed. Please reconnect and try again.');
      setResult(value); setResultInput(inputKey);
    }
    catch (failure) { setError(failure instanceof Error ? failure.message : 'Analysis failed. Please try again.'); }
    finally { setRunning(false); }
  };
  const modalityKeyDown = (event: ReactKeyboardEvent<HTMLButtonElement>) => {
    const order: Modality[] = ['text', 'image', 'multimodal'];
    const current = order.indexOf(modality);
    const index = event.key === 'Home' ? 0 : event.key === 'End' ? order.length - 1
      : event.key === 'ArrowRight' ? (current + 1) % order.length
        : event.key === 'ArrowLeft' ? (current + order.length - 1) % order.length : null;
    if (index === null || running) return;
    event.preventDefault(); changeModality(order[index]);
    event.currentTarget.parentElement?.querySelectorAll<HTMLButtonElement>('[role="tab"]')[index]?.focus();
  };
  const copyResult = async () => {
    if (!result) return;
    try {
      await navigator.clipboard.writeText(JSON.stringify(result, null, 2));
      setCopied(true); setTimeout(() => setCopied(false), 2000);
    } catch { setError('Clipboard access is unavailable. You can copy the result from the page.'); }
  };

  return <>
    <PageIntro eyebrow="THE ANALYSIS STUDIO" title={<>A clearer signal.<br /><span>A smarter perspective.</span></>} description="Explore patterns in titles and images with deep learning. Compare verified models, inspect category scores, and see when a model declines to classify.">
      <div className="hero-orbit" aria-hidden="true"><div className="orbit orbit-outer" /><div className="orbit orbit-mid" /><div className="orbit orbit-inner" /><div className="orbit-core"><ScanLine size={31} /></div><span className="orbit-node node-one" /><span className="orbit-node node-two" /><span className="orbit-node node-three" /><span className="orbit-label">SIGNAL, WITH CONTEXT</span></div>
    </PageIntro>
    <div className="status-ribbon"><div><span className={`ribbon-dot ${ready ? 'ready' : ''}`} /><span>{loading ? 'Connecting to your workspace' : ready ? `${friendlyLabel(modality)} intelligence is ready` : `${friendlyLabel(modality)} model awaiting connection`}</span></div><div><Database size={14} /><span>Official Fakeddit splits</span></div><button onClick={() => onNavigate('models')}>Explore trained models <ArrowUpRight size={14} /></button></div>
    <div className="studio-grid">
      <section className="card input-card" aria-label="Input analysis">
        <div className="card-header"><div><h2>{modality === 'image' ? 'Classify an image' : modality === 'multimodal' ? 'Classify text + image' : 'Classify a title'}</h2><p>Fakeddit categories, with clear limits.</p></div><span className="step-badge">01 / INPUT</span></div>
        <div className="modality-tabs" role="tablist" aria-label="Analysis modality">
          {([{ id: 'text', name: 'Text', icon: FileText }, { id: 'image', name: 'Image', icon: Image }, { id: 'multimodal', name: 'Multimodal', icon: Layers3 }] as const).map(({ id, name, icon: Icon }) => <button key={id} type="button" role="tab" id={`${id}-tab`} tabIndex={modality === id ? 0 : -1} aria-selected={modality === id} aria-controls={`${id}-panel`} className={modality === id ? 'selected' : ''} onKeyDown={modalityKeyDown} onClick={() => changeModality(id)} disabled={running}><Icon size={16} />{name}{id !== 'text' && !registry?.capabilities[id].available && <span className="tab-preview-dot" title="Verified model unavailable" />}</button>)}
        </div>
        {modality === 'text' || mediaEnabled ? <div id={`${modality}-panel`} role="tabpanel" aria-labelledby={`${modality}-tab`}>
          {modality !== 'image' && <>
          <div className="editor-label"><label htmlFor="story-text">YOUR TEXT</label><span>Headline / post title</span></div>
          <textarea id="story-text" aria-describedby="title-input-help" placeholder="Paste a headline or Reddit-style title…" value={text} maxLength={10000} onChange={(event) => setText(event.target.value)} onKeyDown={(event) => { if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) { event.preventDefault(); void predict(); } }} disabled={running} />
          <div className="editor-footer"><span id="title-input-help">Short titles match the training data best.</span><span>{text.length.toLocaleString()} / 10,000</span></div>
          </>}
          {modality !== 'text' && <ImageUploader image={image} reading={readingImage} disabled={running || loading} onChoose={(file) => void chooseImage(file)} />}
          <div className="task-selector" role="group" aria-label="Prediction task"><span>Classification task</span><div>{([{ task: 'binary', text: '2-way categories', label: 'Use binary categories' }, { task: 'six_class', text: '6-way taxonomy', label: 'Use six-class taxonomy' }] as const).map((option) => <button key={option.task} aria-label={option.label} aria-pressed={task === option.task} disabled={running || !models.some((item) => item.task === option.task)} onClick={() => { setSelectedModel(taskDefaultModel(registry, option.task, modality)); setError(''); }}>{option.text}</button>)}</div></div>
          <div className="model-selector"><div><label htmlFor="model-select">Prediction model</label><span>{friendlyLabel(modality)} · {task === 'binary' ? '2-way' : '6-way'} models</span></div><div className="select-wrap"><Cpu size={15} /><select id="model-select" value={taskModels.some((item) => item.id === selectedModel) ? selectedModel : ''} onChange={(event) => { setSelectedModel(event.target.value); setError(''); }} disabled={!taskModels.length || running}><option value="" disabled>{loading ? 'Loading models…' : 'No trained model available'}</option>{taskModels.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}</select><ChevronDown size={14} /></div></div>
          {model && <ModelLimitations model={model} />}
          {modality === 'image' && <p className="experimental-note"><TriangleAlert size={14} />Six-class image inference stays experimental and unavailable because the evaluated model has 0% Manipulated-content recall.</p>}
          {error && <div className="inline-error" role="alert"><TriangleAlert size={16} /><span>{error}</span><button className="icon-button" aria-label="Dismiss error" onClick={() => setError('')}><X size={14} /></button></div>}
          {!loading && !ready && <p className="unavailable-hint"><Info size={14} />{registry?.capabilities[modality].reason || (health ? 'A verified model for this input and task is required.' : 'Connect the local API to enable analysis.')}</p>}
          {modality === 'multimodal' && (!image || text.trim().length < 3) && <p className="media-input-help">Add both an image and a title of at least 3 characters.</p>}
          <button className="analyze-button" disabled={!ready || !inputValid || running || readingImage} onClick={() => void predict()}>{running ? <><LoaderCircle size={18} className="spin" />Reading the signal…</> : <><Sparkles size={17} />{modality === 'text' ? 'Analyze text' : modality === 'image' ? 'Analyze image' : 'Analyze text + image'}<ArrowRight size={18} /></>}</button>
          <p className="input-scope-note"><Info size={14} /><span>Category classification is not a verified fact check.{modality !== 'text' && ' Fakeddit labels do not detect AI-generated versus human-created images.'}</span> {modality !== 'image' && <span className="keyboard-shortcut">Ctrl / ⌘ + Enter</span>}</p>
          <div className="privacy-note"><ShieldCheck size={13} />{models.length ? 'Inference runs locally. Input is not stored.' : 'Your local workspace is ready for trained models.'}</div>
        </div> : <UnavailableModality modality={modality} reason={registry?.capabilities[modality].reason} evaluated={evaluatedCandidates} />}
      </section>
      <section className={`card result-card ${result && !staleResult ? 'has-result' : ''}`} aria-label="Analysis result" aria-live="polite" aria-busy={running}>
        <div className="card-header"><div><h2>The signal</h2><p>A prediction with perspective.</p></div>{result && !staleResult ? <button className="icon-button copy-button" title="Copy prediction JSON" aria-label="Copy prediction JSON" onClick={() => void copyResult()}>{copied ? <Check size={17} /> : <Copy size={17} />}</button> : <span className="step-badge">02 / RESULT</span>}</div>
        {running ? <div className="result-empty"><div className="signal-visual is-running"><SignalLines /><div className="signal-center"><LoaderCircle size={23} className="spin" /></div></div><h3>Finding the pattern</h3><p>Your {modality === 'text' ? 'title' : modality === 'image' ? 'image' : 'title and image'} {modality === 'multimodal' ? 'are' : 'is'} moving through<br />the trained classification model.</p><div className="loading-line" /></div>
          : result && !staleResult ? <PredictionResult result={result} />
          : <div className="result-empty"><div className="signal-visual"><SignalLines /><div className="signal-center"><Activity size={24} /></div></div><h3>{staleResult ? 'Ready for another perspective' : 'Your next insight starts here'}</h3><p>{staleResult ? 'Your input or model has changed.\nAnalyze again to see a current result.' : `Add ${modality === 'text' ? 'a title' : modality === 'image' ? 'an image' : 'text and an image'} and run an analysis.\nYour model’s prediction will appear here.`}</p><span className="empty-result-label"><span />{staleResult ? 'AWAITING NEW ANALYSIS' : 'AWAITING YOUR FIRST ANALYSIS'}</span></div>}
        <div className="result-context"><Info size={15} /><p>“True” and “Fake” are dataset categories. A model prediction does not verify a claim; check independent evidence before drawing factual conclusions.</p></div>
      </section>
    </div>
    <div className="insights-header"><h2>Behind the intelligence</h2><span>Transparent by design</span></div>
    <div className="insight-grid">
      <button className="insight-card" onClick={() => onNavigate('models')}><span className="insight-icon"><Cpu size={19} /></span><span className="insight-caption">MODEL PERFORMANCE</span><strong>{percentage(model?.metrics.validation?.macro_f1)}<span> {model?.training?.validation_partitions ? 'tuning' : 'validation'} macro F1</span></strong><p>{model ? `${model.name} · saved category evaluation` : 'Metrics appear after a model is trained.'}</p><ArrowUpRight size={17} className="insight-arrow" /></button>
      <button className="insight-card" onClick={() => onNavigate('data')}><span className="insight-icon"><Database size={19} /></span><span className="insight-caption">DATA INTEGRITY</span><strong>Official splits<span> preserved</span></strong><p>Overlapping subsets are audited by sample ID.</p><ArrowUpRight size={17} className="insight-arrow" /></button>
      <button className="insight-card" onClick={() => changeModality('multimodal')} disabled={running}><span className="insight-icon muted-icon"><Layers3 size={19} /></span><span className="insight-caption">MULTIMODAL CONTEXT</span><strong>More context<span> with images</span></strong><p>{registry?.capabilities.multimodal.available && health?.multimodal_available ? 'Analyze a title and image with a verified fusion model.' : 'Verified multimodal inference is not available yet.'}</p><span className="small-state">{registry?.capabilities.multimodal.available && health?.multimodal_available ? 'AVAILABLE' : 'UNAVAILABLE'}</span></button>
    </div>
  </>;
}

export function ImageUploader({ image, reading, disabled, onChoose }: { image: UploadedImage | null; reading: boolean; disabled: boolean; onChoose: (file?: File) => void }) {
  const [dragging, setDragging] = useState(false);
  return <div className="image-input">
    <div className="editor-label"><label htmlFor="image-file">YOUR IMAGE</label><span>Local raster upload</span></div>
    <div className={`image-dropzone ${dragging ? 'is-dragging' : ''} ${image ? 'has-image' : ''}`} onDragOver={(event) => { event.preventDefault(); if (!disabled && !reading) setDragging(true); }} onDragLeave={() => setDragging(false)} onDrop={(event) => {
      event.preventDefault(); setDragging(false); if (!disabled && !reading) onChoose(event.dataTransfer.files[0]);
    }}>
      {image ? <><img className="image-preview" src={image.dataUrl} alt="Selected image preview" /><div className="image-preview-footer"><span><strong title={image.name}>{image.name}</strong><small>{image.width.toLocaleString()} × {image.height.toLocaleString()} px · {(image.bytes / 1024 / 1024).toFixed(2)} MiB</small></span><button type="button" className="icon-button" onClick={() => onChoose()} disabled={disabled} aria-label="Remove image"><X size={17} /></button></div></> : <label className="image-choose-label" htmlFor="image-file">{reading ? <LoaderCircle size={28} className="spin" /> : <Upload size={27} />}<strong>{reading ? 'Checking your image…' : 'Choose an image or drop it here'}</strong><span>JPEG, PNG or WebP · Up to 4 MiB</span></label>}
      <input className="sr-only" id="image-file" type="file" accept="image/jpeg,image/png,image/webp" aria-describedby="image-input-help" disabled={disabled || reading} onChange={(event) => { onChoose(event.target.files?.[0]); event.target.value = ''; }} />
      {image && <label className="replace-image" htmlFor="image-file"><Upload size={13} />Replace image</label>}
    </div>
    <p className="media-input-help" id="image-input-help">Still images only. Maximum 8,192 pixels per side and 32 megapixels. Image validation runs locally and on the API.</p>
  </div>;
}

function SignalLines() {
  return <svg className="signal-lines" viewBox="0 0 300 150" aria-hidden="true"><defs><linearGradient id="signal-fade"><stop stopColor="#c4e8a6" stopOpacity="0" /><stop offset=".5" stopColor="#c4e8a6" stopOpacity=".7" /><stop offset="1" stopColor="#c4e8a6" stopOpacity="0" /></linearGradient></defs>{[-27, -14, 0, 14, 27].map((offset) => <path key={offset} d={`M0 ${75 + offset}C50 ${75 + offset} 55 ${45 + offset} 95 ${65 + offset}S160 ${100 + offset} 190 ${75 + offset}S245 ${75 + offset} 300 ${75 + offset}`} />)}</svg>;
}

export function PredictionResult({ result }: { result: Prediction }) {
  const modality = result.modality || 'text';
  const subject = modality === 'text' ? 'title' : modality === 'image' ? 'image' : 'multimodal';
  const reliability = result.reliability;
  const abstained = reliability?.abstain === true;
  const tentativeImageTrue = modality === 'image' && result.task === 'binary' && result.label_id === 1;
  const tentative = abstained || tentativeImageTrue;
  const calibrated = reliability?.calibrated === true;
  const uncertainty = calibrated && result.uncertainty === 'uncalibrated_model_score' ? '' : ({ low_vocabulary_coverage: 'Limited explicit-vocabulary coverage. Words outside the explicit vocabulary may still have occurred in training; hash fallback does not prove training absence.', uncalibrated_model_score: 'Model score is not calibrated.', validation_calibrated_score: 'Category scores were temperature-scaled using separate validation data. They remain dataset predictions.' } as Record<string, string>)[result.uncertainty] || result.uncertainty;
  return <div className={`prediction-content ${abstained ? 'is-abstained' : ''}`}>
    <div className="prediction-kicker"><span className="tiny-live-dot" />{abstained ? 'MODEL ABSTAINED' : tentativeImageTrue ? 'TENTATIVE IMAGE CATEGORY' : 'CLASSIFICATION COMPLETE'}<span>{result.task === 'six_class' ? '6-WAY' : '2-WAY'}</span></div>
    <div className="prediction-main"><span className="result-symbol">{tentative ? <TriangleAlert size={28} /> : <Activity size={30} />}</span><div><span>{tentative ? `Tentative ${subject} category` : `Predicted ${subject} category`}</span><h3>{friendlyLabel(result.label)}</h3></div></div>
    {tentativeImageTrue && <div className="image-true-caution" role="note"><TriangleAlert size={16} /><p>An image-only “True” category remains tentative. The model misses many Fake-category images; visual appearance cannot establish that a claim is true.</p></div>}
    {reliability && <ReliabilityNote reliability={reliability} />}
    <div className="model-score"><div><span>{calibrated ? 'Temperature-scaled model score' : 'Uncalibrated model score'}</span><strong>{percentage(result.model_score)}</strong></div><div className="score-track"><span style={{ width: `${Math.min(100, Math.max(0, result.model_score * 100))}%` }} /></div><p>{calibrated ? 'Temperature scaling uses validation data to adjust category scores. It does not establish that a claim is factually true.' : 'This raw category score is uncalibrated. It is not a verified probability that a news claim is true.'}</p></div>
    <div className="probability-list"><span className="section-caption">CATEGORY DISTRIBUTION</span>{result.probabilities.map((item) => <div className={`probability-row ${item.label_id === result.label_id ? 'winner' : ''}`} key={item.label_id}><div><span>{friendlyLabel(item.label)}</span><strong>{percentage(item.probability)}</strong></div><div className="probability-track"><span style={{ width: `${Math.min(100, Math.max(0, item.probability * 100))}%` }} /></div></div>)}</div>
    <div className="inference-details"><span><Cpu size={13} />{result.model_name}</span><span><Clock3 size={13} />{result.latency_ms.toFixed(0)} ms</span>{modality !== 'image' && <><span>{result.input.token_count} tokens</span><span title="Vocabulary coverage is not proof of absence from training data.">{percentage(result.input.unknown_token_ratio)} outside explicit vocabulary</span></>}{modality !== 'text' && <><span>{result.input.image_width} × {result.input.image_height} px</span><span>{typeof result.input.image_bytes === 'number' ? `${(result.input.image_bytes / 1024 / 1024).toFixed(2)} MiB` : '—'}</span></>}</div>
    {uncertainty && <div className="uncertainty-note"><Info size={14} /><span>{uncertainty}</span></div>}
    {result.warnings.length > 0 && <div className="prediction-warnings">{result.warnings.map((warning) => <p key={warning}><TriangleAlert size={13} />{warning}</p>)}</div>}
  </div>;
}

function ReliabilityNote({ reliability }: { reliability: NonNullable<Prediction['reliability']> }) {
  const names = { supported: 'Score threshold met', low_confidence: 'Low confidence', unfamiliar_input: 'Unfamiliar input', outside_training_scope: 'Outside training scope' };
  const insufficientSupport = reliability.calibrated && reliability.status === 'low_confidence' && reliability.threshold === null;
  return <div className={`reliability-note ${reliability.abstain ? 'abstain-note' : ''}`} role={reliability.abstain ? 'alert' : 'note'}>
    <div>{reliability.abstain ? <TriangleAlert size={16} /> : <Info size={16} />}<strong>{insufficientSupport ? 'Insufficient validation support' : names[reliability.status]}</strong><span>{reliability.abstain ? 'ABSTAINED' : 'CLASSIFICATION POLICY'}</span></div>
    {reliability.reason && <p>{reliability.reason}</p>}
    {insufficientSupport && !/high score/i.test(reliability.reason) && <p>No score threshold qualified for this category in validation. A high score alone cannot support the classification.</p>}
    {reliability.abstain && <p>The category above is tentative. The model has declined to make a supported classification.</p>}
    <small>{reliability.calibrated ? `Reported calibration temperature: ${reliability.temperature.toFixed(3)}.` : 'This model does not provide calibrated category scores.'}</small>
    {reliability.threshold !== null && <small>Saved reliability threshold: {percentage(reliability.threshold)}. This is a classification policy, not a factual truth threshold.</small>}
  </div>;
}

export function UnavailableModality({ modality, reason, evaluated = false }: { modality: 'image' | 'multimodal'; reason?: string | null; evaluated?: boolean }) {
  return <div className="unavailable-panel" id={`${modality}-panel`} role="tabpanel" aria-labelledby={`${modality}-tab`}><div className="unavailable-art"><span>{modality === 'image' ? <Image size={31} /> : <Layers3 size={31} />}</span><div /><div /></div><span className="outlined-label">{evaluated ? 'EVALUATED · AWAITING ACTIVATION APPROVAL' : 'MODEL NOT YET AVAILABLE'}</span><h3>{modality === 'image' ? 'Every image has a story.' : 'A fuller view of the story.'}</h3><p>{reason || (evaluated ? 'Real candidates have completed public-test evaluation. Serving remains disabled until the deployment is separately approved.' : `The local API has not exposed a verified ${modality === 'image' ? 'image' : 'multimodal'} model for inference.`)}</p><p>Fakeddit labels do not detect AI-generated versus human-created images.</p><div className="availability-checklist"><span><CheckCircle2 size={15} />API contract prepared</span><span>{evaluated ? <CheckCircle2 size={15} /> : <Info size={15} />}{evaluated ? 'Trained candidates evaluated' : 'Check the model lab for saved results'}</span><span><Clock3 size={15} />{evaluated ? 'Separate deployment approval required' : 'Verified serving model required'}</span></div><button className="analyze-button" disabled><Layers3 size={17} />{modality === 'image' ? 'Analyze image' : 'Analyze text + image'}<span className="button-unavailable">Unavailable</span></button><span className="availability-footer">Only verified, explicitly activated models can return predictions.</span></div>;
}

export function ModelLimitations({ model }: { model: Model }) {
  const modality = model.modality || 'text';
  const limitations = model.quality?.limitations || [];
  const fakeRecall = modality === 'image' && model.task === 'binary' ? model.metrics.test?.per_class?.['0']?.recall : undefined;
  const manipulatedRecall = modality === 'multimodal' && model.task === 'six_class' ? model.metrics.test?.per_class?.['4']?.recall : undefined;
  const imposterRecall = modality === 'multimodal' && model.task === 'six_class' ? model.metrics.test?.per_class?.['3']?.recall : undefined;
  if (!limitations.length && fakeRecall == null && manipulatedRecall == null && imposterRecall == null) return null;
  return <div className="model-limitations" role="note"><div><TriangleAlert size={15} /><strong>Read this model’s limitations</strong></div>
    {fakeRecall != null && <p>Public-test Fake-category recall: <strong>{percentage(fakeRecall, 2)}</strong>. The image model misses many Fake-category examples. Image-only “True” results remain tentative.</p>}
    {(manipulatedRecall != null || imposterRecall != null) && <p>Rare categories need extra caution.{manipulatedRecall != null && <> Manipulated-content recall: <strong>{percentage(manipulatedRecall, 2)}</strong>.</>}{imposterRecall != null && <> Imposter-content recall: <strong>{percentage(imposterRecall, 2)}</strong>.</>} Validation-based abstention stays in effect.</p>}
    {limitations.map((limitation) => <p key={limitation}>{limitation}</p>)}
  </div>;
}

function SectionHeader({ title, description, children }: { title: string; description?: string; children?: ReactNode }) {
  return <div className="section-header"><div><h2>{title}</h2>{description && <p>{description}</p>}</div>{children}</div>;
}

function ModelLab({ models, selectedModel, defaultIds, onSelect, loading, evaluations, evaluationError }: { models: Model[]; selectedModel: string; defaultIds: string[]; onSelect: (id: string) => void; loading: boolean; evaluations: PairedEvaluations | null; evaluationError: string }) {
  return <><PageIntro eyebrow="THE MODEL LAB" title={<>Performance,<br /><span>in full perspective.</span></>} description="Inspect real experiments and their saved evaluation artifacts. Runs can use different training and evaluation scopes, so their headline scores are not directly comparable." /><div className="info-banner"><ShieldCheck size={18} /><p>Compare the same task, evaluation split and cohort fingerprint. Text-only historical subsets and paired image cohorts can differ. Newer runs record separate tuning, calibration and validation-evaluation roles; headline scores alone are not a controlled comparison.</p></div>
    <EvaluationSummary evidence={evaluations} error={evaluationError} currentDefaults={models.filter((model) => defaultIds.includes(model.id))} />
    <SectionHeader title="Registered experiments" description={`${models.length} registered ${models.length === 1 ? 'experiment' : 'experiments'} · values are reported directly by the API`}><span className="outlined-label">VERIFIED ARTIFACTS</span></SectionHeader>
    {!models.length ? <EmptyData icon={loading ? <LoaderCircle size={31} className="spin" /> : <Cpu size={31} />} title={loading ? 'Loading model registry' : 'Your model lab is ready'} description="Trained models and their measured evaluation results will appear here once the backend registers them." /> : <>
      <div className="table-container" tabIndex={0} role="region" aria-label="Experiment metrics, scroll horizontally when needed"><table className="model-table"><thead><tr><th>Experiment</th><th>Input</th><th>Task</th><th>Validation / tuning macro F1</th><th>Validation-evaluation macro F1</th><th>Test accuracy</th><th>Test macro F1</th><th>Inference</th></tr></thead>
      <tbody>{models.map((model) => { const isDefault = defaultIds.includes(model.id) || model.selected === true; return <tr key={model.id}>
        <td><div className="model-name"><span><Cpu size={17} /></span><div><strong>{model.name}</strong><small>{model.architecture}</small><code className="benchmark-model-id">Model ID: {model.id}</code></div>{isDefault && <span className="selected-tag" title="Saved default inference model for this modality and task">DEFAULT</span>}{!isDefault && selectedModel === model.id && <span className="selected-tag active-model-tag" title="Your current inference selection">ACTIVE</span>}</div></td>
        <td><span className="task-tag">{friendlyLabel(model.modality || 'text')}</span></td><td><span className="task-tag">{model.task === 'binary' ? '2-way' : '6-way'}</span></td>
        <td>{percentage(model.metrics.validation?.macro_f1)}<small className="metric-scope-label">{model.training?.validation_partitions || asRecord(model.training?.validation_roles).tuning ? 'Tuning partition' : 'Historical validation'}</small></td><td>{percentage(model.metrics.validation_evaluation?.macro_f1)}</td><td>{percentage(model.metrics.test?.accuracy)}</td><td>{percentage(model.metrics.test?.macro_f1)}</td>
        <td><button className="table-action" onClick={() => onSelect(model.id)} disabled={!selectableModel(model)}>Analyze <ArrowUpRight size={14} /></button>{!selectableModel(model) && <small className="metric-scope-label">{model.experimental || (model.modality === 'image' && model.task === 'six_class') ? 'Experimental · unavailable' : 'Not activated'}</small>}</td>
      </tr>; })}</tbody></table></div>
      <p className="model-selection-note">DEFAULT identifies the saved choice for each modality and task. ACTIVE identifies your current choice. Each chart describes one run; differing evaluation cohorts must not be compared as matched observations.</p>
      <div className="model-chart-grid">{models.map((model) => <ModelChart key={model.id} model={model} />)}</div>
    </>}
    <div className="method-card"><div><Layers3 size={24} /><h3>Built for a fair comparison</h3></div><p>Features follow the recorded training protocol. Separate roles do not prove component-independent generalization; read each model's limitations. Compare modalities on the same verified paired cohort, task and metric. Check fingerprints and sample counts: these scores measure Fakeddit category prediction, not factual truth.</p></div>
  </>;
}

function ModelChart({ model }: { model: Model }) {
  const partitions = asRecord(model.training?.validation_partitions);
  const roles = asRecord(model.training?.validation_roles);
  const validationName = partitions.tuning || roles.tuning ? 'Tuning' : 'Validation';
  const bars = [
    { label: `${validationName} accuracy`, value: model.metrics.validation?.accuracy, type: 'validation' },
    { label: `${validationName} macro F1`, value: model.metrics.validation?.macro_f1, type: 'validation' },
    ...(model.metrics.validation_evaluation ? [{ label: 'Validation-evaluation macro F1', value: model.metrics.validation_evaluation.macro_f1, type: 'validation' }] : []),
    { label: 'Test accuracy', value: model.metrics.test?.accuracy, type: 'test' },
    { label: 'Test macro F1', value: model.metrics.test?.macro_f1, type: 'test' },
  ];
  const scope = [{ name: 'Train', value: numberFrom(model.training?.train_samples, asRecord(model.training?.index_records).train, model.training?.examples) }, { name: validationName, value: numberFrom(asRecord(partitions.tuning).samples, model.metrics.validation?.sample_count, model.training?.validation_samples) }, { name: 'Calibration', value: numberFrom(asRecord(partitions.calibration).samples, roles.calibration) }, { name: 'Validation evaluation', value: numberFrom(asRecord(partitions.evaluation).samples, roles.evaluation, model.metrics.validation_evaluation?.sample_count) }, { name: 'Public test', value: numberFrom(model.metrics.test?.sample_count, model.training?.test_samples) }].filter((item) => item.value !== null);
  return <section className="card metric-chart"><div className="metric-chart-header"><Cpu size={18} /><div><h3>{model.name}</h3><code className="benchmark-model-id">Model ID: {model.id}</code><span>{friendlyLabel(model.modality || 'text')} · {model.task === 'binary' ? 'Binary classification' : 'Six-class taxonomy'}{model.training?.optimizer ? ` · ${String(model.training.optimizer)}` : ''}</span></div></div>
    {scope.length > 0 && <div className="model-provenance" aria-label={`${model.name} sample counts`}>{scope.map((item) => <span key={item.name}><strong>{formatNumber(item.value)}</strong> {item.name}</span>)}</div>}
    <CohortProvenance model={model} />
    <ModelLimitations model={model} />
    <div className="metric-bars" role="img" aria-label={`${model.name} evaluation chart`}>{bars.map((bar) => <div className="metric-bar-row" key={bar.label}><div><span>{bar.label}</span><strong>{percentage(bar.value)}</strong></div><div><span className={bar.type} style={{ width: typeof bar.value === 'number' && Number.isFinite(bar.value) && bar.value >= 0 && bar.value <= 1 ? `${bar.value * 100}%` : '0%' }} /></div></div>)}</div>
    <div className="chart-axis"><span>0%</span><span>50%</span><span>100%</span></div><div className="chart-legend"><span><i />{model.metrics.validation_evaluation ? `${validationName} / validation evaluation` : validationName}</span><span><i />Public test</span></div><ClassMetrics model={model} /><ConfusionMatrix model={model} />{model.history && model.history.length > 0 && <TrainingHistory model={model} />}
  </section>;
}

export function CohortProvenance({ model }: { model: Model }) {
  const cohort = asRecord(model.paired_evaluation_cohort || model.training?.paired_evaluation_cohort);
  if (!Object.keys(cohort).length) return null;
  const fingerprint = [cohort.id_sha256, cohort.fingerprint, cohort.cohort_id].find((value) => typeof value === 'string') as string | undefined;
  const samples = numberFrom(cohort.samples, cohort.sample_count);
  return <div className="cohort-provenance"><Layers3 size={14} /><div><strong>Paired evaluation cohort</strong>{fingerprint && <code title={fingerprint}>{fingerprint.slice(0, 16)}</code>}{samples !== null && <span>{formatNumber(samples)} observations</span>}<small>Only matching cohort fingerprints, task and split support a controlled comparison.</small></div></div>;
}

export function ClassMetrics({ model }: { model: Model }) {
  const rows = Object.entries(model.metrics.test?.per_class || {});
  if (!rows.length) return null;
  return <details className="class-metrics"><summary><span>Class precision, recall & F1</span><span>PUBLIC TEST <ChevronDown size={13} /></span></summary><div className="class-metrics-table"><table aria-label={`${model.name} public test per-class metrics`}><thead><tr><th>Category</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th></tr></thead><tbody>{rows.map(([id, metrics]) => <tr key={id}><td>{model.labels?.[id] || `Class ${id}`}</td><td>{percentage(metrics.precision)}</td><td>{percentage(metrics.recall)}</td><td>{percentage(metrics['f1-score'])}</td><td>{formatNumber(metrics.support)}</td></tr>)}</tbody></table></div><p>Measured on the held-out public test subset. Support is the number of samples in each category.</p></details>;
}

function TrainingHistory({ model }: { model: Model }) {
  const history = model.history!;
  const maximumLoss = Math.max(.01, ...history.flatMap((epoch) => [epoch.training_loss, epoch.validation_loss]));
  const lastEpoch = Math.max(1, ...history.map((epoch) => epoch.epoch));
  const x = (epoch: number) => 43 + (lastEpoch === 1 ? .5 : (epoch - 1) / (lastEpoch - 1)) * 346;
  const y = (loss: number) => 112 - loss / maximumLoss * 90;
  const path = (key: 'training_loss' | 'validation_loss') => history.map((epoch, index) => `${index ? 'L' : 'M'}${x(epoch.epoch)},${y(epoch[key])}`).join(' ');
  const validationName = model.training?.validation_partitions || asRecord(model.training?.validation_roles).tuning ? 'Tuning' : 'Validation';
  return <div className="training-history"><div><span>Loss by epoch</span><strong>{history.length} {history.length === 1 ? 'epoch' : 'epochs'}</strong></div><svg viewBox="0 0 400 145" role="img" aria-label={`${model.name} training and ${validationName.toLowerCase()} loss by epoch`}><path className="history-grid" d="M43 22H389M43 67H389M43 112H389" />{[maximumLoss, maximumLoss / 2, 0].map((loss) => <text key={loss} x="34" y={y(loss) + 3} textAnchor="end">{loss.toFixed(2)}</text>)}<path className="training-line" d={path('training_loss')} /><path className="validation-line" d={path('validation_loss')} />{history.map((epoch, index) => <g key={epoch.epoch}><circle cx={x(epoch.epoch)} cy={y(epoch.training_loss)} r="3" className="training-point"><title>Epoch {epoch.epoch}: training loss {epoch.training_loss.toFixed(4)}</title></circle><circle cx={x(epoch.epoch)} cy={y(epoch.validation_loss)} r="3" className="validation-point"><title>Epoch {epoch.epoch}: {validationName.toLowerCase()} loss {epoch.validation_loss.toFixed(4)}</title></circle>{(index === 0 || index === history.length - 1 || index % Math.max(1, Math.ceil((history.length - 1) / 5)) === 0) && <text x={x(epoch.epoch)} y="129" textAnchor="middle">{epoch.epoch}</text>}</g>)}<text x="220" y="144" textAnchor="middle">Epoch</text></svg><div className="chart-legend"><span><i />Training loss</span><span><i />{validationName} loss</span></div></div>;
}

type SplitRow = { name: string; train: number | null; validate: number | null; test: number | null; total: number | null };
const asRecord = (value: unknown): Record<string, unknown> => value && typeof value === 'object' && !Array.isArray(value) ? value as Record<string, unknown> : {};
const numberFrom = (...values: unknown[]): number | null => values.find((value) => typeof value === 'number' && Number.isFinite(value) && value >= 0) as number | undefined ?? null;

export function normalizeDataset(dataset: Record<string, unknown> | null): SplitRow[] {
  if (!dataset) return [];
  const files = asRecord(dataset.files);
  if (Object.keys(files).length) {
    const families = new Map<string, SplitRow>();
    for (const [fileKey, value] of Object.entries(files)) {
      const file = asRecord(value);
      const family = String(file.family || fileKey.split('/')[0]);
      const split = String(file.split || fileKey.split('/')[1]);
      const counts = asRecord(file.counts);
      const count = numberFrom(counts.rows);
      const row = families.get(family) || { name: family === 'all' ? 'All samples' : family === 'multimodal' ? 'Multimodal only samples' : family, train: null, validate: null, test: null, total: null };
      if (split === 'train') row.train = count;
      else if (['validation', 'validate', 'val'].includes(split)) row.validate = count;
      else if (['test', 'public_test'].includes(split)) row.test = count;
      families.set(family, row);
    }
    return [...families.values()].map((row) => ({ ...row, total: row.train !== null && row.validate !== null && row.test !== null ? row.train + row.validate + row.test : null }));
  }
  const collections = asRecord(dataset.datasets || dataset.collections || dataset.families);
  const input: [string, unknown][] = Array.isArray(dataset.datasets)
    ? dataset.datasets.map((item) => [String(asRecord(item).name || asRecord(item).dataset || 'Dataset'), item])
    : Object.entries(collections);
  return input.map(([name, value]) => {
    const record = asRecord(value);
    const splits = asRecord(record.splits || record);
    const count = (names: string[]) => {
      for (const key of names) {
        const split = splits[key]; const item = asRecord(split);
        const total = numberFrom(split, item.rows, item.row_count, item.total_rows, item.samples, item.unique_ids);
        if (total !== null) return total;
      }
      return null;
    };
    const train = count(['train', 'training']);
    const validate = count(['validate', 'validation', 'val', 'dev']);
    const test = count(['test', 'public_test', 'public test']);
    return { name: String(record.name || name), train, validate, test, total: numberFrom(record.total_rows, record.total_samples, record.rows, train !== null && validate !== null && test !== null ? train + validate + test : null) };
  }).filter((row) => row.total !== null || row.train !== null);
}

function DataObservatory({ analytics, loading, error, capabilities }: { analytics: Analytics | null; loading: boolean; error: string; capabilities?: Registry['capabilities'] }) {
  const dataset = analytics?.dataset || null;
  const rows = normalizeDataset(dataset);
  const largest = Math.max(1, ...rows.flatMap((row) => [row.train || 0, row.validate || 0, row.test || 0]));
  const scope = asRecord(analytics?.training_scope);
  const partitions = asRecord(scope.validation_partitions);
  const trainScope = numberFrom(scope.train_samples, scope.train, scope.train_rows);
  const validationScope = numberFrom(scope.validation_samples, scope.validation, scope.validate_rows, scope.validation_rows);
  const testScope = numberFrom(scope.test_samples, scope.test, scope.test_rows);
  const hasHistoricalScope = trainScope !== null || validationScope !== null || testScope !== null;
  const scopeFingerprint = typeof scope.dataset_audit_sha256 === 'string' && /^[a-f0-9]{64}$/.test(scope.dataset_audit_sha256) ? scope.dataset_audit_sha256 : null;
  const relationships = Object.entries(asRecord(dataset?.relationships));
  const auditPassed = dataset?.integrity_passed;
  const files = asRecord(dataset?.files);
  const allTrain = asRecord(files['all/train']);
  const distribution = asRecord(asRecord(allTrain.label_distributions)['6_way']);
  const mappings = asRecord(dataset?.label_mappings);
  const labelMappings = asRecord(mappings.six_class || mappings['6_way']);
  const labelTotal = Object.values(distribution).reduce<number>((sum, count) => sum + (typeof count === 'number' ? count : 0), 0);
  return <><PageIntro eyebrow="THE DATA OBSERVATORY" title={<>Grounded in data.<br /><span>Measured with care.</span></>} description="Inspect the official Fakeddit collections and the data actually used for training. Overlapping subsets are never added together as independent observations." />
    {error && <div className="connection-alert" role="alert"><TriangleAlert size={17} /><span>{error}</span></div>}
    <div className="calibration-context" role="note" aria-label="Historical training-scope attribution"><Info size={18} /><div><strong>{hasHistoricalScope ? 'Historical text-cohort summary' : 'Historical cohort details unavailable'}</strong><p>{hasHistoricalScope ? 'Source: saved API training_scope aggregate. These figures describe its historical text cohort, not the current five-default lineup or a combined total across models.' : 'The API did not supply historical cohort counts. No current-default counts have been inferred.'}</p><p>Some retained defaults may share this historical cohort. Promoted defaults have their own recorded cohorts; see Model lab for current model IDs and individual training, validation and test populations.</p>{scopeFingerprint && <code className="benchmark-model-id">Associated dataset audit SHA-256: {scopeFingerprint}</code>}</div></div>
    <div className="dataset-stat-grid"><Stat icon={<Database size={19} />} label="Historical training scope" value={formatNumber(trainScope)} note="Titles retained in this saved historical text cohort" /><Stat icon={<ShieldCheck size={19} />} label="Historical validation scope" value={formatNumber(validationScope)} note={Object.keys(partitions).length ? 'Saved official validation, subdivided below' : 'Saved validation cohort for this historical scope'} /><Stat icon={<CheckCircle2 size={19} />} label="Historical public test scope" value={formatNumber(testScope)} note="Saved public-test cohort; not a current-default benchmark" /></div>
    {Object.keys(partitions).length > 0 && <><SectionHeader title="Separate validation roles" description="Partitions within this historical cohort's official validation split, separate from public test. These are not current-default validation totals; independence limitations still apply." /><div className="dataset-stat-grid"><Stat icon={<Cpu size={19} />} label="Tuning partition" value={formatNumber(asRecord(partitions.tuning).samples)} note="Epochs, candidate selection and reliability thresholds" /><Stat icon={<Activity size={19} />} label="Calibration partition" value={formatNumber(asRecord(partitions.calibration).samples)} note="Temperature fitting only" /><Stat icon={<ShieldCheck size={19} />} label="Validation evaluation" value={formatNumber(asRecord(partitions.evaluation).samples)} note="Recorded evaluation role; independence limitations still apply" /></div></>}
    <SectionHeader title="Official dataset splits" description="Full TSV row counts from the memory-efficient dataset audit"><span className="split-key"><i />Train<i />Validation<i />Public test</span></SectionHeader>
    {!rows.length ? <EmptyData icon={loading ? <LoaderCircle size={31} className="spin" /> : <Database size={31} />} title={loading ? 'Reading dataset audit' : 'Audit metrics awaiting connection'} description="Dataset charts require a completed audit artifact from the API. No estimated or placeholder counts are shown." /> : <><div className="card split-chart" role="img" aria-label="Official dataset split sizes">{rows.map((row) => <div className="split-chart-group" key={row.name}><div className="split-chart-title"><h3>{friendlyLabel(row.name)}</h3><span>{formatNumber(row.total)} rows</span></div>{([{ label: 'Train', value: row.train, key: 'train' }, { label: 'Validation', value: row.validate, key: 'validation' }, { label: 'Public test', value: row.test, key: 'test' }]).map((item) => <div className="dataset-bar" key={item.key}><span>{item.label}</span><div><i className={item.key} style={{ width: `${((item.value || 0) / largest) * 100}%` }} /></div><strong>{formatNumber(item.value)}</strong></div>)}</div>)}</div><div className="table-container dataset-table"><table><thead><tr><th>Collection</th><th>Train</th><th>Validation</th><th>Public test</th><th>Total rows</th></tr></thead><tbody>{rows.map((row) => <tr key={row.name}><td>{friendlyLabel(row.name)}</td><td>{formatNumber(row.train)}</td><td>{formatNumber(row.validate)}</td><td>{formatNumber(row.test)}</td><td>{formatNumber(row.total)}</td></tr>)}</tbody></table></div></>}
    {relationships.length > 0 && <><SectionHeader title="Subset relationships" description="Multimodal rows are checked against the all-samples collection by sample ID"><span className="outlined-label">{auditPassed === true ? 'INTEGRITY VERIFIED' : 'AUDIT FINDINGS'}</span></SectionHeader><div className="table-container"><table><thead><tr><th>Official split</th><th>Shared IDs</th><th>Multimodal IDs absent from all</th><th>Label conflicts</th><th>Title conflicts</th></tr></thead><tbody>{relationships.map(([split, value]) => { const row = asRecord(value); return <tr key={split}><td>{friendlyLabel(split)}</td><td>{formatNumber(row.overlapping_ids)}</td><td>{formatNumber(row.multimodal_ids_missing_from_all)}</td><td>{formatNumber(row.label_conflicts)}</td><td>{formatNumber(row.clean_title_conflicts)}</td></tr>; })}</tbody></table></div></>}
    {Object.keys(distribution).length > 0 && <><SectionHeader title="Six-class training distribution" description="Official all-samples training collection · raw valid label counts" /><div className="card label-distribution"><div className="distribution-track" aria-hidden="true">{Object.entries(distribution).map(([id, count]) => <span key={id} className={`category-${id}`} style={{ width: typeof count === 'number' && labelTotal > 0 ? `${count / labelTotal * 100}%` : '0%' }} />)}</div><div className="distribution-legend">{Object.entries(distribution).map(([id, count]) => <div key={id}><span className={`category-${id}`} /><div><strong>{String(labelMappings[id] || `Class ${id}`)}</strong><small>{formatNumber(count)} titles · {typeof count === 'number' && labelTotal > 0 ? percentage(count / labelTotal) : '—'}</small></div></div>)}</div></div></>}
    <div className="integrity-grid"><div className="method-card"><div><ShieldCheck size={24} /><h3>One ID. One split.</h3></div><p>Official split membership is preserved. The all-samples and multimodal-only collections overlap; they represent related views of the dataset, not extra independent training examples.</p></div><div className="method-card"><div><Image size={24} /><h3>{capabilities?.image.available || capabilities?.multimodal.available ? 'Verified visual models' : 'Image models pending'}</h3></div><p>{capabilities?.image.available || capabilities?.multimodal.available ? 'The API exposes verified media checkpoints. Read each model’s paired evaluation cohort, modality and sample counts before comparing its scores with text experiments.' : 'Image and multimodal analysis stay unavailable until usable local image assets and successfully evaluated models are present.'}</p></div></div>
    {dataset && <details className="audit-details"><summary><FileText size={17} />Inspect the full dataset audit<ArrowDown size={15} /></summary><pre>{JSON.stringify(dataset, null, 2)}</pre></details>}
  </>;
}

function Stat({ icon, label, value, note }: { icon: ReactNode; label: string; value: string; note: string }) {
  return <div className="card stat-card"><div><span>{label}</span>{icon}</div><strong>{value}</strong><p>{note}</p></div>;
}
function EmptyData({ icon, title, description }: { icon: ReactNode; title: string; description: string }) {
  return <div className="card empty-data"><span>{icon}</span><h3>{title}</h3><p>{description}</p></div>;
}

function Guide() {
  const steps = [
    { title: 'Start with the right input', description: 'Models learn Fakeddit title and image categories. Use a short title, a still JPEG/PNG/WebP image, or both. Each modality is enabled only when the API reports a verified trained checkpoint.', icon: FileText },
    { title: 'Choose a real trained model', description: 'Compare multilayer perceptron, 1D CNN and baseline experiments in the Model lab. Binary and six-class tasks use their documented dataset label definitions.', icon: Cpu },
    { title: 'Read the result with context', description: 'The model returns category scores and preprocessing details. Scores are uncalibrated unless explicitly marked temperature-scaled. A model may abstain on unfamiliar or unsupported input; even a calibrated score is not evidence that a real-world claim is true.', icon: Activity },
    { title: 'Inspect the measured performance', description: 'Training fits vocabulary only on training data. Official validation and public test splits remain separate. The dashboard displays saved evaluation metrics, never simulated numbers.', icon: BarChart3 },
  ];
  return <><PageIntro eyebrow="THE APPROACH" title={<>Trust the process.<br /><span>Understand the signal.</span></>} description="A transparent workspace for learning from language. Built around reproducibility, measured performance and honest model limitations." /><div className="guide-grid">{steps.map((step, index) => <section className="card guide-card" key={step.title}><div><span className="guide-number">0{index + 1}</span><step.icon size={25} /></div><h2>{step.title}</h2><p>{step.description}</p></section>)}</div><div className="scope-banner"><span><Info size={23} /></span><div><h3>A research classifier, with a clear scope</h3><p>Fakeddit labels describe veracity-related categories inferred from Reddit communities and content. These labels carry dataset-specific assumptions. To verify a real news claim, consult original reporting and independent evidence. The platform does not browse the web or retrieve supporting sources.</p></div></div></>;
}
