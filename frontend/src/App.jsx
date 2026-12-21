import React, { useEffect, useMemo, useRef, useState } from "react";

const DEFAULT_VOICES = [
  "auto",
  "echo",
  "onyx",
  "coral",
  "fable",
  "sage",
  "ash",
  "nova",
  "verse",
  "alloy",
  "shimmer",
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

export default function App() {
  const [characters, setCharacters] = useState(() => [createEmptyCharacter()]);
  const [storyText, setStoryText] = useState("");
  const [deliveryMode, setDeliveryMode] = useState("omniavatar");
  const [chainingMode, setChainingMode] = useState("auto");
  const [targetDuration, setTargetDuration] = useState(30);
  const [clipDuration, setClipDuration] = useState(4.8);
  const [bgmFile, setBgmFile] = useState(null);

  const [apiHealthy, setApiHealthy] = useState(null);
  const [voices, setVoices] = useState(DEFAULT_VOICES);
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

  const maxClipWords = useMemo(
    () => Math.max(4, Math.round(Number(clipDuration || 4.8) * 2.0)),
    [clipDuration]
  );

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
      throw new Error("Please enter the initial story before generating.");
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
    fd.append("story_text", storyText.trim());
    fd.append("target_duration_seconds", String(targetDuration));
    fd.append("clip_duration_seconds", String(clipDuration));
    fd.append("delivery_mode", deliveryMode);
    fd.append("chaining_mode", chainingMode);
    fd.append("aspect_ratio", "9:16");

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
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.detail || "Failed to generate storyboard plan.");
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
      if (!usePlannedRun) {
        validateInputs(true);
      } else if (!hasAllFiles && !runId) {
        validateInputs(true);
      }
      setBusyAction("generating");

      const resp = await fetch("/api/jobs/generate", {
        method: "POST",
        body: buildFormData({ usePlannedRun }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.detail || "Failed to start video generation.");
      }
      setFinalVideoUrl(null);
      setSyncReport(null);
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
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.detail || "Failed to resume run.");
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

  return (
    <div className="studio-shell">
      <header className="topbar">
        <div className="brand">
          <h1>Lip-Sync Character Video Studio</h1>
          <p>
            Upload character images + names + story → OpenAI dialogue &amp; voice casting →
            sequential lip-synced ~30s video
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

      {errorMsg && <div className="alert">{errorMsg}</div>}

      <div className="layout">
        {/* LEFT COLUMN: Characters + Story + Controls */}
        <div>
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
                  min={5}
                  max={60}
                  step={5}
                  value={targetDuration}
                  onChange={(e) => {
                    setTargetDuration(Number(e.target.value));
                    setIsPlanEditableForJob(false);
                  }}
                  disabled={isRunning}
                />
              </div>
              <div>
                <label className="field-label">Clip Duration (s)</label>
                <input
                  type="number"
                  min={2}
                  max={deliveryMode === "omniavatar" ? 4.8 : 8}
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

          <section className="card">
            <div className="card-header">
              <h2>3. Sequential Storyboard &amp; Dialogue</h2>
              {plan && (
                <span className="pill">
                  {plan.scenes?.length || 0} clips · ~{plan.total_target_seconds}s
                </span>
              )}
            </div>

            {!plan ? (
              <p className="muted-note">
                Click <strong>Preview Storyboard</strong> to inspect and tweak each character&apos;s
                spoken lines before calling ZeroGPU, or click <strong>Generate Lip-Synced Video</strong> directly.
              </p>
            ) : (
              <div className="scene-list">
                {plan.scenes.map((scene) => {
                  const clipMeta = activeClips.find((c) => c.scene_number === scene.scene_number);
                  const spoken = scene.dialogue ?? scene.narration ?? "";
                  const words = countWords(spoken);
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
                        <span className={`word-count ${words > maxClipWords ? "over" : ""}`}>
                          {words} / {maxClipWords} words ({scene.duration_seconds}s)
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
