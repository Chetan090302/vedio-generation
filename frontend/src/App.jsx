import React, { useEffect, useMemo, useRef, useState } from "react";

const DEFAULT_VOICES = [
  "auto",
  "marin",
  "cedar",
  "ash",
  "echo",
  "coral",
  "sage",
  "verse",
  "ballad",
  "alloy",
  "shimmer",
  "onyx",
  "fable",
  "nova",
];

const DURATION_PRESETS = [10, 15, 20, 30, 45, 60];

const DEFAULT_LANGUAGES = [
  { id: "en", label: "English" },
  { id: "te", label: "Telugu (తెలుగు)" },
];

const DEFAULT_OPENAI_VOICE_MODELS = [
  {
    id: "openai:gpt-realtime-2.1-mini",
    label: "OpenAI GPT-Realtime 2.1 Mini (Recommended Latest Voice)",
  },
  {
    id: "openai:gpt-realtime-2.1",
    label: "OpenAI GPT-Realtime 2.1 (Flagship Reasoning Voice)",
  },
  {
    id: "openai:gpt-live-1.2",
    label: "OpenAI GPT-Live 1.2 (ChatGPT Full-Duplex Live Voice)",
  },
  {
    id: "openai:gpt-audio-1.5",
    label: "OpenAI GPT-Audio 1.5 (Fast REST Chat Audio)",
  },
];

const DEFAULT_TELUGU_MODELS = [
  ...DEFAULT_OPENAI_VOICE_MODELS,
  {
    id: "auto",
    label: "Hugging Face Auto (Indic Parler-TTS -> Hima Telugu -> Svar -> Meta MMS)",
  },
  {
    id: "ai4bharat/indic-parler-tts",
    label: "HF Space: AI4Bharat Indic Parler-TTS (Lalitha / Prakash / Kiran)",
  },
  {
    id: "Prahaladha/hima-tts-nano-te",
    label: "HF Space: Hima TTS Nano Telugu (Bhavana / Srinivas / Karthik)",
  },
  {
    id: "copycat1/svar-telugu-tts-demo",
    label: "HF Space: Svar Telugu TTS Demo (Male / Female)",
  },
  {
    id: "facebook/mms-tts-tel",
    label: "HF Inference: Meta MMS-TTS Telugu",
  },
];

function createEmptyCharacter() {
  return {
    id: `${Date.now()}_${Math.random().toString(16).slice(2)}`,
    name: "",
    voice: "auto",
    notes: "",
    file: null,
    previewUrl: "",
  };
}

function countWords(text) {
  return text.trim() ? text.trim().split(/\s+/).length : 0;
}

function estimateClipSchedule(totalSeconds, maxClipSeconds) {
  const total = Math.max(4, Number(totalSeconds) || 30);
  const cap = Math.max(0.5, Number(maxClipSeconds) || 4.8);
  const clips = Math.max(1, Math.ceil(total / cap - 1e-6));
  const avgClip = Number((total / clips).toFixed(1));
  return { total, clips, avgClip };
}

function extractApiErrorMessage(data, fallback) {
  const detail = data?.detail;
  if (typeof detail === "string" && detail.trim()) {
    if (detail === "Provide character images or a planned run_id.") {
      return "Your running backend server is still on the old version. Kill any old python/uvicorn process on port 8000, restart uvicorn, and refresh the page.";
    }
    return detail;
  }
  if (Array.isArray(detail)) {
    const missingFields = detail
      .map((item) => (Array.isArray(item?.loc) ? item.loc[item.loc.length - 1] : null))
      .filter(Boolean);
    if (missingFields.includes("characters_json") || missingFields.includes("images")) {
      return "Your running backend server appears outdated (still requiring uploaded images). Please restart uvicorn in the backend terminal and try again.";
    }
    const parts = detail.map((item) => {
      if (typeof item === "string") return item;
      const loc = Array.isArray(item?.loc) ? item.loc.join(".") : "";
      const msg = item?.msg || JSON.stringify(item);
      return loc ? `${loc}: ${msg}` : msg;
    });
    if (parts.length) return parts.join(" | ");
  }
  if (detail && typeof detail === "object") {
    return JSON.stringify(detail);
  }
  return fallback;
}

export default function App() {
  const [inputMode, setInputMode] = useState("custom");
  const [characters, setCharacters] = useState(() => [createEmptyCharacter()]);
  const [storyText, setStoryText] = useState("");
  const [audioLanguage, setAudioLanguage] = useState("en");
  const [englishTtsModel, setEnglishTtsModel] = useState("openai:gpt-realtime-2.1-mini");
  const [teluguTtsModel, setTeluguTtsModel] = useState("openai:gpt-realtime-2.1-mini");
  const [deliveryMode, setDeliveryMode] = useState("omniavatar");
  const [chainingMode, setChainingMode] = useState("auto");
  const [aspectRatio, setAspectRatio] = useState("9:16");
  const [targetDuration, setTargetDuration] = useState(30);
  const [clipDuration, setClipDuration] = useState(4.8);
  const [bgmFile, setBgmFile] = useState(null);

  const [apiHealthy, setApiHealthy] = useState(null);
  const [voices, setVoices] = useState(DEFAULT_VOICES);
  const [languages, setLanguages] = useState(DEFAULT_LANGUAGES);
  const [openaiVoiceModels, setOpenaiVoiceModels] = useState(DEFAULT_OPENAI_VOICE_MODELS);
  const [teluguModels, setTeluguModels] = useState(DEFAULT_TELUGU_MODELS);
  const [recentRuns, setRecentRuns] = useState([]);
  const [selectedRunId, setSelectedRunId] = useState("");

  const [runId, setRunId] = useState(null);
  const [plan, setPlan] = useState(null);
  const [isPlanEditableForJob, setIsPlanEditableForJob] = useState(false);
  const [characterUrls, setCharacterUrls] = useState({});
  const [job, setJob] = useState(null);
  const [activeClips, setActiveClips] = useState([]);
  const [finalVideoUrl, setFinalVideoUrl] = useState(null);
  const [syncReport, setSyncReport] = useState(null);

  const [busyAction, setBusyAction] = useState("");
  const [errorMsg, setErrorMsg] = useState("");
  const pollTimerRef = useRef(null);

  const scheduleEstimate = useMemo(
    () => estimateClipSchedule(targetDuration, clipDuration),
    [targetDuration, clipDuration]
  );

  const castCards = useMemo(() => {
    if (plan?.characters?.length) {
      return plan.characters.map((ch) => ({
        key: ch.image_file || ch.name,
        name: ch.name,
        voice: ch.voice,
        summary: ch.visual_summary || "",
        url: characterUrls[ch.image_file] || null,
      }));
    }
    return Object.entries(characterUrls).map(([filename, url]) => ({
      key: filename,
      name: filename.replace(/\.[^.]+$/, "").replace(/_/g, " "),
      voice: "",
      summary: "",
      url,
    }));
  }, [plan, characterUrls]);

  useEffect(() => {
    fetch("/api/health")
      .then((r) => setApiHealthy(r.ok))
      .catch(() => setApiHealthy(false));

    fetch("/api/voices")
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (data?.voices?.length) {
          setVoices(["auto", ...data.voices]);
        }
        if (data?.languages?.length) {
          setLanguages(data.languages);
        }
        if (data?.openai_voice_models?.length) {
          setOpenaiVoiceModels(data.openai_voice_models);
        }
        if (data?.telugu_models?.length) {
          setTeluguModels(data.telugu_models);
        }
      })
      .catch(() => {});

    refreshRuns();
    window.addEventListener("focus", refreshRuns);

    return () => {
      window.removeEventListener("focus", refreshRuns);
      if (pollTimerRef.current) clearInterval(pollTimerRef.current);
    };
  }, []);

  async function refreshRuns() {
    try {
      const resp = await fetch("/api/runs", { cache: "no-store" });
      if (!resp.ok) return;
      const data = await resp.json();
      setRecentRuns(data.runs || []);
    } catch {
      // ignore initial offline probe
    }
  }

  function handleModeSwitch(nextMode) {
    if (nextMode === inputMode || isRunning || busyAction === "planning") return;
    setInputMode(nextMode);
    setErrorMsg("");
    setIsPlanEditableForJob(false);
  }

  function handleDeliveryModeChange(nextMode) {
    setDeliveryMode(nextMode);
    setIsPlanEditableForJob(false);
    if (nextMode === "omniavatar" && clipDuration > 4.8) {
      setClipDuration(4.8);
    } else if (nextMode !== "omniavatar" && clipDuration === 4.8) {
      setClipDuration(5.0);
    }
  }

  function updateCharacter(id, patch) {
    setIsPlanEditableForJob(false);
    setCharacters((prev) =>
      prev.map((c) => {
        if (c.id !== id) return c;
        if (patch.previewUrl && c.previewUrl && c.previewUrl !== patch.previewUrl) {
          URL.revokeObjectURL(c.previewUrl);
        }
        return { ...c, ...patch };
      })
    );
  }

  function handleCharacterFile(id, file) {
    if (!file) return;
    const previewUrl = URL.createObjectURL(file);
    updateCharacter(id, { file, previewUrl });
  }

  function addCharacter() {
    setIsPlanEditableForJob(false);
    setCharacters((prev) => [...prev, createEmptyCharacter()]);
  }

  function removeCharacter(id) {
    setIsPlanEditableForJob(false);
    setCharacters((prev) => {
      if (prev.length <= 1) return prev;
      const removed = prev.find((c) => c.id === id);
      if (removed?.previewUrl) URL.revokeObjectURL(removed.previewUrl);
      return prev.filter((c) => c.id !== id);
    });
  }

  function validateInputs(requireImages) {
    if (!storyText.trim()) {
      throw new Error("Please enter your story before generating.");
    }
    const secs = Number(targetDuration);
    if (!Number.isFinite(secs) || secs < 4 || secs > 120) {
      throw new Error("Video duration must be between 4 and 120 seconds.");
    }
    if (inputMode === "story_only") {
      return;
    }
    for (const c of characters) {
      if (!c.name.trim()) {
        throw new Error("Every character must have a character name.");
      }
      if (requireImages && !c.file) {
        throw new Error(`Please upload an image for character "${c.name}".`);
      }
    }
  }

  function buildFormData({ usePlannedRun = false } = {}) {
    const fd = new FormData();
    const isStoryOnly = inputMode === "story_only";
    fd.append("auto_characters", isStoryOnly ? "true" : "false");
    fd.append("story_text", storyText.trim());
    fd.append("target_duration_seconds", String(targetDuration));
    fd.append("clip_duration_seconds", String(clipDuration));
    fd.append("delivery_mode", deliveryMode);
    fd.append("chaining_mode", chainingMode);
    fd.append("aspect_ratio", aspectRatio);
    fd.append("language", audioLanguage);
    fd.append("tts_model", englishTtsModel);
    if (audioLanguage === "te") {
      fd.append("telugu_tts_model", teluguTtsModel);
    }

    if (!isStoryOnly) {
      const charMeta = characters.map((c) => ({
        name: c.name.trim(),
        voice: c.voice,
        notes: c.notes.trim(),
      }));
      fd.append("characters_json", JSON.stringify(charMeta));

      for (const c of characters) {
        if (c.file) {
          fd.append("images", c.file, c.file.name);
        }
      }
    }

    if (usePlannedRun && runId && plan) {
      fd.append("run_id", runId);
      fd.append("plan_json", JSON.stringify(plan));
    }
    if (bgmFile) {
      fd.append("bgm", bgmFile, bgmFile.name);
    }
    return fd;
  }

  async function handlePreviewPlan() {
    setErrorMsg("");
    try {
      validateInputs(true);
      setBusyAction("planning");
      const resp = await fetch("/api/plan", {
        method: "POST",
        body: buildFormData({ usePlannedRun: false }),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        throw new Error(extractApiErrorMessage(data, "Failed to generate storyboard plan."));
      }
      setRunId(data.run_id);
      setPlan(data.plan);
      setIsPlanEditableForJob(true);
      setSelectedRunId("");
      setCharacterUrls(data.character_urls || {});
      setActiveClips([]);
      setFinalVideoUrl(null);
      setSyncReport(null);
      setJob(null);
      refreshRuns();
    } catch (err) {
      setErrorMsg(err.message || String(err));
    } finally {
      setBusyAction("");
    }
  }

  function startPollingJob(jobId) {
    if (pollTimerRef.current) clearInterval(pollTimerRef.current);
    const pollOnce = async () => {
      try {
        const resp = await fetch(`/api/jobs/${jobId}`);
        if (!resp.ok) return;
        const data = await resp.json();
        setJob(data);
        if (data.character_urls && Object.keys(data.character_urls).length) {
          setCharacterUrls(data.character_urls);
        }
        if (data.plan) setPlan(data.plan);
        if (data.clips?.length) setActiveClips(data.clips);
        if (data.sync_report) setSyncReport(data.sync_report);
        if (data.final_video_url) setFinalVideoUrl(data.final_video_url);

        if (data.status === "completed" || data.status === "failed") {
          clearInterval(pollTimerRef.current);
          pollTimerRef.current = null;
          setBusyAction("");
          refreshRuns();
        }
      } catch {
        // transient poll error
      }
    };
    pollOnce();
    pollTimerRef.current = setInterval(pollOnce, 2500);
  }

  async function handleGenerateVideo() {
    setErrorMsg("");
    try {
      const hasAllFiles = characters.every((c) => Boolean(c.file));
      const usePlannedRun = Boolean(isPlanEditableForJob && runId && plan);
      if (inputMode === "story_only") {
        validateInputs(false);
      } else if (!usePlannedRun) {
        validateInputs(true);
      } else if (!hasAllFiles && !runId) {
        validateInputs(true);
      }
      setBusyAction("generating");

      const resp = await fetch("/api/jobs/generate", {
        method: "POST",
        body: buildFormData({ usePlannedRun }),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        throw new Error(extractApiErrorMessage(data, "Failed to start video generation."));
      }
      setFinalVideoUrl(null);
      setSyncReport(null);
      if (!usePlannedRun) {
        setPlan(null);
        setActiveClips([]);
        setCharacterUrls({});
      }
      setRunId(data.run_id);
      setSelectedRunId("");
      setJob(data);
      startPollingJob(data.job_id);
    } catch (err) {
      setBusyAction("");
      setErrorMsg(err.message || String(err));
    }
  }

  async function handleResumeRun() {
    if (!runId) return;
    setErrorMsg("");
    setBusyAction("generating");
    try {
      const resp = await fetch(`/api/runs/${runId}/resume`, { method: "POST" });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        throw new Error(extractApiErrorMessage(data, "Failed to resume run."));
      }
      setJob(data);
      startPollingJob(data.job_id);
    } catch (err) {
      setBusyAction("");
      setErrorMsg(err.message || String(err));
    }
  }

  async function loadExistingRun(targetRunId) {
    setSelectedRunId(targetRunId);
    if (!targetRunId) return;
    setErrorMsg("");
    try {
      const resp = await fetch(`/api/runs/${targetRunId}`, { cache: "no-store" });
      if (!resp.ok) {
        await refreshRuns();
        setSelectedRunId("");
        throw new Error("That run no longer exists on disk and was removed from the list.");
      }
      const data = await resp.json();
      setRunId(data.run_id);
      setPlan(data.plan);
      setIsPlanEditableForJob(false);
      setCharacterUrls(data.character_urls || {});
      setActiveClips(data.clips || []);
      setFinalVideoUrl(data.final_video_url || null);
      setSyncReport(data.sync_report || null);
      setJob(null);
      if (data.plan?.total_target_seconds) {
        setTargetDuration(Math.round(Number(data.plan.total_target_seconds)));
      }
      if (data.language) {
        setAudioLanguage(data.language);
      }
      if (data.tts_model) {
        setEnglishTtsModel(data.tts_model);
      }
      if (data.telugu_tts_model) {
        setTeluguTtsModel(data.telugu_tts_model);
      }
      if (data.auto_characters) {
        setInputMode("story_only");
      }
    } catch (err) {
      setErrorMsg(err.message || String(err));
    }
  }

  function updateSceneField(sceneNumber, field, value) {
    setPlan((prev) => {
      if (!prev?.scenes) return prev;
      return {
        ...prev,
        scenes: prev.scenes.map((s) => {
          if (s.scene_number !== sceneNumber) return s;
          const updated = { ...s, [field]: value };
          if (field === "dialogue") updated.narration = value;
          return updated;
        }),
      };
    });
  }

  const isRunning = busyAction === "generating" || job?.status === "running" || job?.status === "queued";

  function renderLanguageControls() {
    const modelOptions = audioLanguage === "te" ? teluguModels : openaiVoiceModels;
    const selectedVoiceModel = audioLanguage === "te" ? teluguTtsModel : englishTtsModel;
    return (
      <div style={{ marginTop: 12 }}>
        <div className="row-2">
          <div>
            <label className="field-label">Audio &amp; Dialogue Language</label>
            <select
              aria-label="Audio & Dialogue Language"
              value={audioLanguage}
              onChange={(e) => {
                setAudioLanguage(e.target.value);
                setIsPlanEditableForJob(false);
              }}
              disabled={isRunning}
            >
              {languages.map((lang) => (
                <option key={lang.id} value={lang.id}>
                  {lang.label}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="field-label">
              {audioLanguage === "te"
                ? "Telugu Voice Model (OpenAI / HF)"
                : "OpenAI Voice Model"}
            </label>
            <select
              aria-label="Voice Model"
              value={selectedVoiceModel}
              onChange={(e) => {
                const nextVal = e.target.value;
                if (audioLanguage === "te") {
                  setTeluguTtsModel(nextVal);
                } else {
                  setEnglishTtsModel(nextVal);
                }
                setIsPlanEditableForJob(false);
              }}
              disabled={isRunning}
            >
              {modelOptions.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.label}
                </option>
              ))}
            </select>
          </div>
        </div>
        <p className="muted-note">
          {audioLanguage === "te"
            ? teluguTtsModel.startsWith("openai:")
              ? "OpenAI writes spoken dialogue in Telugu (తెలుగు) and synthesizes natural Telugu audio with the selected ChatGPT/Realtime voice model for lip-syncing."
              : "OpenAI writes spoken lines in Telugu (తెలుగు), Hugging Face generates regional Telugu voice audio, and your selected lip-sync engine syncs character lips to it."
            : "Generates English spoken dialogue using OpenAI's latest Realtime / Live / Audio voice models synced to each character clip."}
        </p>
      </div>
    );
  }

  return (
    <div className="studio-shell">
      <header className="topbar">
        <div className="brand">
          <h1>Lip-Sync Character Video Studio</h1>
          <p>
            Upload character images or use Story-Only mode so OpenAI generates character portraits,
            dialogue &amp; voices for your target video duration
          </p>
        </div>

        <div className="topbar-right">
          {recentRuns.length > 0 && (
            <select
              aria-label="Load existing run"
              value={selectedRunId}
              onChange={(e) => loadExistingRun(e.target.value)}
              style={{ width: "220px" }}
            >
              <option value="">Load existing run...</option>
              {recentRuns.map((r) => (
                <option key={r.run_id} value={r.run_id}>
                  {r.title} ({r.run_id})
                </option>
              ))}
            </select>
          )}
          <span className={`pill ${apiHealthy === true ? "ok" : apiHealthy === false ? "err" : ""}`}>
            {apiHealthy === true ? "Backend Connected" : apiHealthy === false ? "Backend Offline" : "Checking API..."}
          </span>
        </div>
      </header>

      <div className="mode-tabs" role="tablist" aria-label="Creation Mode">
        <button
          type="button"
          role="tab"
          aria-selected={inputMode === "custom"}
          className={`mode-tab ${inputMode === "custom" ? "active" : ""}`}
          onClick={() => handleModeSwitch("custom")}
          disabled={isRunning || busyAction === "planning"}
        >
          <span className="mode-tab-title">Upload Characters</span>
          <span className="mode-tab-sub">Your character images, names &amp; story</span>
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={inputMode === "story_only"}
          className={`mode-tab ${inputMode === "story_only" ? "active" : ""}`}
          onClick={() => handleModeSwitch("story_only")}
          disabled={isRunning || busyAction === "planning"}
        >
          <span className="mode-tab-title">Story Only (AI Characters)</span>
          <span className="mode-tab-sub">Story + video seconds only — OpenAI generates cast portraits</span>
        </button>
      </div>

      {errorMsg && <div className="alert">{errorMsg}</div>}

      <div className="layout">
        {/* LEFT COLUMN: Mode-specific Story / Characters + Settings */}
        <div>
          {inputMode === "story_only" ? (
            <>
              <section className="card">
                <div className="card-header">
                  <h2>1. Story &amp; Video Seconds</h2>
                  <span className="pill warn">OpenAI Auto-Cast</span>
                </div>
                <p className="muted-note" style={{ marginBottom: 12 }}>
                  Enter only your story and desired video length in seconds. OpenAI will create the
                  story characters, generate consistent portraits, cast voices, and build your
                  lip-synced video.
                </p>

                <label className="field-label">Your Story</label>
                <textarea
                  rows={6}
                  placeholder="Write your full story idea here (characters, setting, mood, or conversation). OpenAI will create matching characters and split lines to fit your video seconds..."
                  value={storyText}
                  onChange={(e) => {
                    setStoryText(e.target.value);
                    setIsPlanEditableForJob(false);
                  }}
                  disabled={isRunning}
                />

                <div style={{ marginTop: 14 }}>
                  <div className="duration-header">
                    <label className="field-label" style={{ marginBottom: 0 }}>
                      Video Duration (Seconds)
                    </label>
                    <span className="pill">
                      {scheduleEstimate.clips} clips · ~{scheduleEstimate.avgClip}s each ·{" "}
                      {scheduleEstimate.total}s total
                    </span>
                  </div>
                  <div className="duration-row">
                    <input
                      type="number"
                      min={4}
                      max={120}
                      step={1}
                      value={targetDuration}
                      onChange={(e) => {
                        setTargetDuration(Number(e.target.value));
                        setIsPlanEditableForJob(false);
                      }}
                      disabled={isRunning}
                    />
                    <div className="preset-chips">
                      {DURATION_PRESETS.map((sec) => (
                        <button
                          key={sec}
                          type="button"
                          className={`chip-btn ${Number(targetDuration) === sec ? "active" : ""}`}
                          onClick={() => {
                            setTargetDuration(sec);
                            setIsPlanEditableForJob(false);
                          }}
                          disabled={isRunning}
                        >
                          {sec}s
                        </button>
                      ))}
                    </div>
                  </div>
                </div>

                {renderLanguageControls()}

                <div className="actions-bar">
                  <button
                    type="button"
                    className="btn"
                    onClick={handlePreviewPlan}
                    disabled={isRunning || busyAction === "planning"}
                  >
                    {busyAction === "planning"
                      ? "Generating Cast & Plan..."
                      : "Preview AI Characters & Plan"}
                  </button>
                  <button
                    type="button"
                    className="btn btn-primary"
                    onClick={handleGenerateVideo}
                    disabled={isRunning || busyAction === "planning"}
                  >
                    {isRunning ? "Generating Video..." : "Generate Lip-Synced Video"}
                  </button>
                </div>
              </section>

              <section className="card">
                <div className="card-header">
                  <h2>2. Engine &amp; Audio Options (Optional)</h2>
                </div>

                <div>
                  <label className="field-label">Character Audio &amp; Lip-Sync Engine</label>
                  <select
                    value={deliveryMode}
                    onChange={(e) => handleDeliveryModeChange(e.target.value)}
                    disabled={isRunning}
                  >
                    <option value="omniavatar">
                      OmniAvatar — 1-Stage Audio-Driven Lip-Synced Character (Recommended)
                    </option>
                    <option value="latentsync">
                      Wan2.2 + LatentSync — 2-Stage Scene Motion + Mouth Lip-Sync
                    </option>
                    <option value="narration">
                      Wan2.2 + Frame-Synced Voiceover (No Lip-Sync Space)
                    </option>
                  </select>
                  <p className="muted-note">
                    {deliveryMode === "omniavatar"
                      ? "Characters speak their lines directly with synced lips, eyes, and head motion (<= 4.8s per clip)."
                      : deliveryMode === "latentsync"
                      ? "Generates Wan2.2 scene clips first, then syncs visible character lips via ByteDance LatentSync."
                      : "Fastest ZeroGPU quota mode: sequential Wan2.2 clips locked to per-scene OpenAI TTS."}
                  </p>
                </div>

                <div className="row-2" style={{ marginTop: 12 }}>
                  <div>
                    <label className="field-label">Portrait Aspect Ratio</label>
                    <select
                      value={aspectRatio}
                      onChange={(e) => {
                        setAspectRatio(e.target.value);
                        setIsPlanEditableForJob(false);
                      }}
                      disabled={isRunning}
                    >
                      <option value="9:16">9:16 Portrait (Vertical)</option>
                      <option value="16:9">16:9 Landscape</option>
                      <option value="1:1">1:1 Square</option>
                    </select>
                  </div>
                  <div>
                    <label className="field-label">Max Clip Duration (s)</label>
                    <input
                      type="number"
                      min={2}
                      max={deliveryMode === "omniavatar" ? 4.8 : 5}
                      step={0.1}
                      value={clipDuration}
                      onChange={(e) => {
                        setClipDuration(Number(e.target.value));
                        setIsPlanEditableForJob(false);
                      }}
                      disabled={isRunning}
                    />
                  </div>
                </div>

                <div className="row-2" style={{ marginTop: 12 }}>
                  <div>
                    <label className="field-label">Shot Chaining Mode</label>
                    <select
                      value={chainingMode}
                      onChange={(e) => {
                        setChainingMode(e.target.value);
                        setIsPlanEditableForJob(false);
                      }}
                      disabled={isRunning}
                    >
                      <option value="auto">Auto (Cut on speaker change, chain same speaker)</option>
                      <option value="last_frame">Always Chain Previous Last Frame</option>
                    </select>
                  </div>
                  <div>
                    <label className="field-label">Background Music (optional)</label>
                    <input
                      type="file"
                      accept="audio/*"
                      onChange={(e) => setBgmFile(e.target.files?.[0] || null)}
                      disabled={isRunning}
                    />
                  </div>
                </div>
              </section>
            </>
          ) : (
            <>
              <section className="card">
                <div className="card-header">
                  <h2>1. Character Cast &amp; Images</h2>
                  <button type="button" className="btn btn-ghost" onClick={addCharacter} disabled={isRunning}>
                    + Add Character
                  </button>
                </div>

                <div className="char-list">
                  {characters.map((char, idx) => (
                    <div className="char-item" key={char.id}>
                      {characters.length > 1 && (
                        <button
                          type="button"
                          className="btn-danger"
                          title="Remove character"
                          onClick={() => removeCharacter(char.id)}
                          disabled={isRunning}
                        >
                          ×
                        </button>
                      )}

                      <label className="char-thumb">
                        <input
                          type="file"
                          accept="image/*"
                          style={{ display: "none" }}
                          onChange={(e) => handleCharacterFile(char.id, e.target.files?.[0])}
                          disabled={isRunning}
                        />
                        {char.previewUrl ? (
                          <img src={char.previewUrl} alt={char.name || `Character ${idx + 1}`} />
                        ) : (
                          <span>Click to upload image</span>
                        )}
                      </label>

                      <div className="char-fields">
                        <div>
                          <label className="field-label">Character Name</label>
                          <input
                            type="text"
                            placeholder="Enter character name"
                            value={char.name}
                            onChange={(e) => updateCharacter(char.id, { name: e.target.value })}
                            disabled={isRunning}
                          />
                        </div>
                        <div className="row-2">
                          <div>
                            <label className="field-label">Voice</label>
                            <select
                              value={char.voice}
                              onChange={(e) => updateCharacter(char.id, { voice: e.target.value })}
                              disabled={isRunning}
                            >
                              {voices.map((v) => (
                                <option key={v} value={v}>
                                  {v === "auto" ? "Auto-cast" : v}
                                </option>
                              ))}
                            </select>
                          </div>
                          <div>
                            <label className="field-label">Role / Notes</label>
                            <input
                              type="text"
                              placeholder="Optional role or notes"
                              value={char.notes}
                              onChange={(e) => updateCharacter(char.id, { notes: e.target.value })}
                              disabled={isRunning}
                            />
                          </div>
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              </section>

              <section className="card">
                <div className="card-header">
                  <h2>2. Initial Story &amp; Lip-Sync Settings</h2>
                </div>

                <label className="field-label">Whole Story / Prompt</label>
                <textarea
                  rows={4}
                  placeholder="Write your full story idea here. OpenAI will split it into sequential character-delivered scenes..."
                  value={storyText}
                  onChange={(e) => {
                    setStoryText(e.target.value);
                    setIsPlanEditableForJob(false);
                  }}
                  disabled={isRunning}
                />

                {renderLanguageControls()}

                <div style={{ marginTop: 12 }}>
                  <label className="field-label">Character Audio &amp; Lip-Sync Engine</label>
                  <select
                    value={deliveryMode}
                    onChange={(e) => handleDeliveryModeChange(e.target.value)}
                    disabled={isRunning}
                  >
                    <option value="omniavatar">
                      OmniAvatar — 1-Stage Audio-Driven Lip-Synced Character (Recommended)
                    </option>
                    <option value="latentsync">
                      Wan2.2 + LatentSync — 2-Stage Scene Motion + Mouth Lip-Sync
                    </option>
                    <option value="narration">
                      Wan2.2 + Frame-Synced Voiceover (No Lip-Sync Space)
                    </option>
                  </select>
                  <p className="muted-note">
                    {deliveryMode === "omniavatar"
                      ? "Characters speak their lines directly with synced lips, eyes, and head motion (<= 4.8s per clip)."
                      : deliveryMode === "latentsync"
                      ? "Generates Wan2.2 scene clips first, then syncs visible character lips via ByteDance LatentSync."
                      : "Fastest ZeroGPU quota mode: sequential Wan2.2 clips locked to per-scene OpenAI TTS."}
                  </p>
                </div>

                <div className="row-2" style={{ marginTop: 12 }}>
                  <div>
                    <label className="field-label">Total Target Duration (s)</label>
                    <input
                      type="number"
                      min={4}
                      max={120}
                      step={1}
                      value={targetDuration}
                      onChange={(e) => {
                        setTargetDuration(Number(e.target.value));
                        setIsPlanEditableForJob(false);
                      }}
                      disabled={isRunning}
                    />
                    <p className="muted-note">
                      {scheduleEstimate.clips} clips · ~{scheduleEstimate.avgClip}s each
                    </p>
                  </div>
                  <div>
                    <label className="field-label">Max Clip Duration (s)</label>
                    <input
                      type="number"
                      min={2}
                      max={deliveryMode === "omniavatar" ? 4.8 : 5}
                      step={0.1}
                      value={clipDuration}
                      onChange={(e) => {
                        setClipDuration(Number(e.target.value));
                        setIsPlanEditableForJob(false);
                      }}
                      disabled={isRunning}
                    />
                  </div>
                </div>

                <div className="row-2" style={{ marginTop: 12 }}>
                  <div>
                    <label className="field-label">Shot Chaining Mode</label>
                    <select
                      value={chainingMode}
                      onChange={(e) => {
                        setChainingMode(e.target.value);
                        setIsPlanEditableForJob(false);
                      }}
                      disabled={isRunning}
                    >
                      <option value="auto">Auto (Cut on speaker change, chain same speaker)</option>
                      <option value="last_frame">Always Chain Previous Last Frame</option>
                    </select>
                  </div>
                  <div>
                    <label className="field-label">Background Music (optional)</label>
                    <input
                      type="file"
                      accept="audio/*"
                      onChange={(e) => setBgmFile(e.target.files?.[0] || null)}
                      disabled={isRunning}
                    />
                  </div>
                </div>

                <div className="actions-bar">
                  <button
                    type="button"
                    className="btn"
                    onClick={handlePreviewPlan}
                    disabled={isRunning || busyAction === "planning"}
                  >
                    {busyAction === "planning" ? "Planning..." : "Preview Storyboard"}
                  </button>
                  <button
                    type="button"
                    className="btn btn-primary"
                    onClick={handleGenerateVideo}
                    disabled={isRunning || busyAction === "planning"}
                  >
                    {isRunning ? "Generating Video..." : "Generate Lip-Synced Video"}
                  </button>
                </div>
              </section>
            </>
          )}
        </div>

        {/* RIGHT COLUMN: Progress + Video Theater + Editable Storyboard */}
        <div>
          {job && (
            <section className="card">
              <div className="card-header">
                <h2>Pipeline Progress — {job.stage}</h2>
                <span className={`pill ${job.status === "completed" ? "ok" : job.status === "failed" ? "err" : "warn"}`}>
                  {job.progress_percent || 0}%
                </span>
              </div>
              <div>{job.message}</div>
              <div className="progress-track">
                <div className="progress-fill" style={{ width: `${job.progress_percent || 0}%` }} />
              </div>

              {job.quota_exceeded && (
                <div className="alert info" style={{ marginTop: 10 }}>
                  ZeroGPU daily quota reached. Already finished clips are saved in{" "}
                  <code>{job.run_id}</code>.{" "}
                  <button
                    type="button"
                    className="btn btn-ghost"
                    style={{ marginLeft: 8 }}
                    onClick={handleResumeRun}
                  >
                    Resume Remaining Clips
                  </button>
                </div>
              )}

              {job.logs?.length > 0 && (
                <div className="log-box">
                  {job.logs.map((line, i) => (
                    <div key={i}>{line}</div>
                  ))}
                </div>
              )}
            </section>
          )}

          {finalVideoUrl && (
            <section className="card">
              <div className="card-header">
                <h2>Final Lip-Synced Video</h2>
                <div className="scene-badges">
                  {(syncReport?.language === "te" || plan?.language === "te") && (
                    <span className="pill warn">
                      {(plan?.telugu_tts_model || teluguTtsModel).startsWith("openai:")
                        ? "Telugu · OpenAI TTS"
                        : "Telugu · Hugging Face TTS"}
                    </span>
                  )}
                  {syncReport?.video_duration_seconds && (
                    <span className="pill ok">{syncReport.video_duration_seconds}s</span>
                  )}
                  {syncReport?.sync_drift_ms !== undefined && (
                    <span className="pill ok">Drift: {syncReport.sync_drift_ms} ms</span>
                  )}
                  <a className="btn btn-ghost" href={finalVideoUrl} download>
                    Download MP4
                  </a>
                </div>
              </div>
              <div className="video-theater">
                <video key={finalVideoUrl} src={finalVideoUrl} controls playsInline />
              </div>
            </section>
          )}

          {castCards.length > 0 && (
            <section className="card">
              <div className="card-header">
                <h2>{plan?.auto_characters || inputMode === "story_only" ? "AI-Generated Cast" : "Active Character Cast"}</h2>
                <span className="pill">{castCards.length} character{castCards.length === 1 ? "" : "s"}</span>
              </div>
              <div className="cast-strip">
                {castCards.map((c) => (
                  <div className="cast-card" key={c.key}>
                    {c.url && <img src={c.url} alt={c.name} />}
                    <div className="cast-card-meta">
                      <strong>{c.name}</strong>
                      {c.voice && <span className="pill">Voice: {c.voice}</span>}
                      {c.summary && <p className="muted-note">{c.summary}</p>}
                    </div>
                  </div>
                ))}
              </div>
            </section>
          )}

          <section className="card">
            <div className="card-header">
              <h2>3. Sequential Storyboard &amp; Dialogue</h2>
              {plan && (
                <div className="scene-badges">
                  <span className="pill warn">
                    {(plan.language || audioLanguage) === "te" ? "Telugu (తెలుగు)" : "English"}
                  </span>
                  <span className="pill">
                    {plan.scenes?.length || 0} clips · {plan.total_target_seconds}s
                  </span>
                </div>
              )}
            </div>

            {!plan ? (
              <p className="muted-note">
                {inputMode === "story_only" ? (
                  <>
                    Enter your story and video seconds, then click{" "}
                    <strong>Preview AI Characters &amp; Plan</strong> to inspect OpenAI&apos;s generated
                    portraits &amp; lines, or click <strong>Generate Lip-Synced Video</strong> directly.
                  </>
                ) : (
                  <>
                    Click <strong>Preview Storyboard</strong> to inspect and tweak each character&apos;s
                    spoken lines before calling ZeroGPU, or click <strong>Generate Lip-Synced Video</strong> directly.
                  </>
                )}
              </p>
            ) : (
              <div className="scene-list">
                {plan.scenes.map((scene) => {
                  const clipMeta = activeClips.find((c) => c.scene_number === scene.scene_number);
                  const spoken = scene.dialogue ?? scene.narration ?? "";
                  const words = countWords(spoken);
                  const activeLang = plan?.language || audioLanguage;
                  const sceneMaxWords = Math.max(
                    3,
                    Math.round(
                      (Number(scene.duration_seconds) || Number(clipDuration) || 4.8) *
                        (activeLang === "te" ? 1.7 : 2.0)
                    )
                  );
                  const thumbUrl =
                    clipMeta?.last_frame_url ||
                    characterUrls[scene.input_source] ||
                    null;

                  return (
                    <div className="scene-card" key={scene.scene_number}>
                      <div className="scene-top">
                        <div className="scene-badges">
                          <strong>Scene {scene.scene_number}</strong>
                          <span className="pill warn">{scene.speaker || "Character"}</span>
                          <span className="pill">Voice: {scene.voice || "auto"}</span>
                          <span className="pill">
                            {scene.input_source === "previous_last_frame"
                              ? "↳ Chained from Last Frame"
                              : `Cut to: ${scene.input_source}`}
                          </span>
                          {clipMeta?.lip_synced && <span className="pill ok">Lip-Synced</span>}
                        </div>
                        <span className={`word-count ${words > sceneMaxWords ? "over" : ""}`}>
                          {words} / {sceneMaxWords} words ({scene.duration_seconds}s)
                        </span>
                      </div>

                      <div className="scene-body">
                        <div className="char-fields">
                          <div>
                            <label className="field-label">Character Dialogue (Delivered Audio)</label>
                            <input
                              type="text"
                              value={spoken}
                              disabled={isRunning}
                              onChange={(e) =>
                                updateSceneField(scene.scene_number, "dialogue", e.target.value)
                              }
                            />
                          </div>
                          <div>
                            <label className="field-label">Motion &amp; Expression Prompt</label>
                            <textarea
                              rows={2}
                              value={scene.motion_prompt || ""}
                              disabled={isRunning}
                              onChange={(e) =>
                                updateSceneField(scene.scene_number, "motion_prompt", e.target.value)
                              }
                            />
                          </div>
                        </div>

                        <div className="scene-media">
                          {thumbUrl && <img src={thumbUrl} alt={`Scene ${scene.scene_number}`} />}
                          {clipMeta?.clip_url && (
                            <a
                              className="btn btn-ghost"
                              href={clipMeta.clip_url}
                              target="_blank"
                              rel="noreferrer"
                            >
                              Play Clip
                            </a>
                          )}
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </section>
        </div>
      </div>
    </div>
  );
}
