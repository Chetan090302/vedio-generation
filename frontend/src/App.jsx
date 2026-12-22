import React, { useEffect, useRef, useState } from "react";

export default function App() {
  const [characters, setCharacters] = useState([]);
  const [storyText, setStoryText] = useState("");
  const [apiReady, setApiReady] = useState(null);
  const [hfTokenCount, setHfTokenCount] = useState(0);

  const [recentRuns, setRecentRuns] = useState([]);
  const [selectedRunId, setSelectedRunId] = useState("");

  const [runId, setRunId] = useState(null);
  const [plan, setPlan] = useState(null);
  const [scenes, setScenes] = useState([]);
  const [job, setJob] = useState(null);
  const [finalVideoUrl, setFinalVideoUrl] = useState(null);
  const [characterUrls, setCharacterUrls] = useState({});

  const [errorMsg, setErrorMsg] = useState("");
  const [isGenerating, setIsGenerating] = useState(false);
  const pollRef = useRef(null);
  const activeJobIdRef = useRef(null);

  useEffect(() => {
    fetch("/api/health")
      .then(async (r) => {
        setApiReady(r.ok);
        if (r.ok) {
          const data = await r.json().catch(() => ({}));
          setHfTokenCount(Number(data?.hf_token_count || 0));
        }
      })
      .catch(() => setApiReady(false));

    fetch("/api/characters")
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (data?.characters?.length) {
          setCharacters(data.characters);
          const urlMap = {};
          for (const ch of data.characters) urlMap[ch.image_file] = ch.image_url;
          setCharacterUrls(urlMap);
        }
      })
      .catch(() => {});

    refreshRuns();
    return () => {
      if (pollRef.current) clearInterval(pollRef.current);
    };
  }, []);

  async function refreshRuns() {
    try {
      const resp = await fetch("/api/runs", { cache: "no-store" });
      if (!resp.ok) return;
      const data = await resp.json();
      setRecentRuns(data.runs || []);
    } catch {
      // ignore offline probe
    }
  }

  function stopPolling() {
    activeJobIdRef.current = null;
    if (pollRef.current) {
      clearInterval(pollRef.current);
      pollRef.current = null;
    }
  }

  function startPolling(jobId) {
    stopPolling();
    activeJobIdRef.current = jobId;
    const pollOnce = async () => {
      try {
        const resp = await fetch(`/api/jobs/${jobId}`);
        if (!resp.ok || activeJobIdRef.current !== jobId) return;
        const data = await resp.json();
        if (activeJobIdRef.current !== jobId) return;
        setJob(data);
        if (data.plan) setPlan(data.plan);
        if (data.scenes?.length) setScenes(data.scenes);
        if (data.final_video_url) setFinalVideoUrl(data.final_video_url);
        if (data.character_urls && Object.keys(data.character_urls).length) {
          setCharacterUrls(data.character_urls);
        }
        if (data.status === "completed" || data.status === "failed") {
          stopPolling();
          setIsGenerating(false);
          refreshRuns();
        }
      } catch {
        // transient poll error
      }
    };
    pollOnce();
    pollRef.current = setInterval(pollOnce, 2500);
  }

  async function handleGenerate() {
    setErrorMsg("");
    if (!storyText.trim()) {
      setErrorMsg("Please enter an initial story first.");
      return;
    }
    try {
      setIsGenerating(true);
      setFinalVideoUrl(null);
      setPlan(null);
      setScenes([]);
      setSelectedRunId("");

      const fd = new FormData();
      fd.append("story_text", storyText.trim());
      const resp = await fetch("/api/generate", { method: "POST", body: fd });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        throw new Error(data?.detail || "Failed to start video generation.");
      }
      setRunId(data.run_id);
      setJob(data);
      startPolling(data.job_id);
    } catch (err) {
      setIsGenerating(false);
      setErrorMsg(err.message || String(err));
    }
  }

  async function handleResume() {
    if (!runId) return;
    setErrorMsg("");
    setIsGenerating(true);
    try {
      const resp = await fetch(`/api/runs/${runId}/resume`, { method: "POST" });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) throw new Error(data?.detail || "Failed to resume run.");
      setJob(data);
      startPolling(data.job_id);
    } catch (err) {
      setIsGenerating(false);
      setErrorMsg(err.message || String(err));
    }
  }

  async function loadRun(targetId) {
    setSelectedRunId(targetId);
    setErrorMsg("");
    stopPolling();
    if (!targetId) {
      setRunId(null);
      setPlan(null);
      setScenes([]);
      setFinalVideoUrl(null);
      setStoryText("");
      setJob(null);
      setIsGenerating(false);
      return;
    }
    try {
      const resp = await fetch(`/api/runs/${targetId}`, { cache: "no-store" });
      if (!resp.ok) throw new Error("Run not found.");
      const data = await resp.json();
      setRunId(data.run_id);
      setPlan(data.plan);
      setScenes(data.scenes || []);
      setFinalVideoUrl(data.final_video_url || null);
      if (data.character_urls) setCharacterUrls(data.character_urls);
      if (data.plan?.initial_story) setStoryText(data.plan.initial_story);
      setJob(null);
    } catch (err) {
      setErrorMsg(err.message || String(err));
    }
  }

  return (
    <div className="studio-shell">
      <header className="topbar">
        <div className="brand">
          <h1>Story Builder</h1>
        </div>

        <div className="topbar-right">
          {recentRuns.length > 0 && (
            <select
              aria-label="Load previous video run"
              value={selectedRunId}
              onChange={(e) => loadRun(e.target.value)}
              style={{ width: "220px" }}
            >
              <option value="">Previous videos...</option>
              {recentRuns.map((r) => (
                <option key={r.run_id} value={r.run_id}>
                  {r.title} ({r.run_id})
                </option>
              ))}
            </select>
          )}
          <span className={`pill ${apiReady === true ? "ok" : apiReady === false ? "err" : ""}`}>
            {apiReady === true
              ? `Ready · ${hfTokenCount} HF token${hfTokenCount === 1 ? "" : "s"}`
              : apiReady === false
              ? "Backend Offline"
              : "Connecting..."}
          </span>
        </div>
      </header>

      {errorMsg && <div className="alert">{errorMsg}</div>}

      <div className="layout">
        {/* LEFT: Only Characters (Name + Photo) and Story Input */}
        <div>
          <section className="card">
            <div className="card-header">
              <h2>Characters</h2>
              <span className="pill ok">Static Cast</span>
            </div>
            <div className="cast-strip">
              {characters.map((ch) => (
                <div className="cast-card" key={ch.id}>
                  <img src={ch.image_url} alt={ch.name} />
                  <div className="cast-card-meta">
                    <strong>{ch.name}</strong>
                  </div>
                </div>
              ))}
            </div>
          </section>

          <section className="card">
            <div className="card-header">
              <h2>Initial Story</h2>
              <span className="pill">6 × 10s = 60s</span>
            </div>

            <textarea
              rows={8}
              placeholder="Write your starting story with Tenali Ramakrishna and Sri Krishnadevaraya. OpenAI will expand it with rich cinematic detail, split it into 6 consecutive 10-second scenes, and generate the full 60-second video..."
              value={storyText}
              onChange={(e) => setStoryText(e.target.value)}
              disabled={isGenerating}
            />

            <div className="actions-bar">
              <button
                type="button"
                className="btn btn-primary"
                onClick={handleGenerate}
                disabled={isGenerating}
                style={{ width: "100%" }}
              >
                {isGenerating ? "Generating 60s Video..." : "Generate 60s Video"}
              </button>
            </div>
          </section>
        </div>

        {/* RIGHT: Progress, Final Video, Verbose Story & 6 × 10s Scenes */}
        <div>
          {job && (
            <section className="card">
              <div className="card-header">
                <h2>Progress — {job.stage}</h2>
                <span
                  className={`pill ${
                    job.status === "completed"
                      ? "ok"
                      : job.status === "failed"
                      ? "err"
                      : "warn"
                  }`}
                >
                  {job.progress_percent || 0}%
                </span>
              </div>
              <div>{job.message}</div>
              <div className="progress-track">
                <div className="progress-fill" style={{ width: `${job.progress_percent || 0}%` }} />
              </div>

              {job.quota_exceeded && (
                <div className="alert info" style={{ marginTop: 10 }}>
                  Hugging Face ZeroGPU quota reached. Saved scenes can be resumed.
                  <button
                    type="button"
                    className="btn btn-ghost"
                    style={{ marginLeft: 8 }}
                    onClick={handleResume}
                  >
                    Resume Remaining Scenes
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
                <h2>Final 60-Second Video</h2>
                <div className="scene-badges">
                  <span className="pill ok">60s</span>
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

          {plan?.scenes?.length > 0 && (
            <section className="card">
              <div className="card-header">
                <h2>6 × 10-Second Scenes</h2>
                <span className="pill">{plan.scenes.length} scenes · 60s</span>
              </div>
              <div className="scene-list">
                {plan.scenes.map((sc) => {
                  const meta = scenes.find((x) => x.scene_number === sc.scene_number);
                  const charsInFrame = sc.characters_in_frame?.length
                    ? sc.characters_in_frame
                    : [sc.character].filter(Boolean);
                  const isTwoShot = sc.framing === "two_shot" || charsInFrame.length >= 2;
                  const thumb = meta?.last_frame_url || characterUrls[sc.image_file] || null;
                  return (
                    <div className="scene-card" key={sc.scene_number}>
                      <div className="scene-top">
                        <div className="scene-badges">
                          <strong>Scene {sc.scene_number}</strong>
                          <span className="pill warn">{charsInFrame.join(" + ")}</span>
                          {isTwoShot && <span className="pill ok">Two-Shot</span>}
                          <span className="pill">10s</span>
                          {sc.camera && <span className="pill">{sc.camera}</span>}
                          <span className="pill">
                            {sc.input_source === "previous_last_frame"
                              ? "↳ Chained"
                              : isTwoShot
                              ? "Composite Frame"
                              : `Cut: ${sc.image_file}`}
                          </span>
                        </div>
                      </div>
                      <div className="scene-body">
                        <div className="char-fields">
                          {sc.summary && (
                            <p style={{ margin: "0 0 6px", fontWeight: 600 }}>{sc.summary}</p>
                          )}
                          <p className="muted-note" style={{ margin: 0 }}>
                            {sc.first_half_prompt || sc.motion_prompt}
                          </p>
                        </div>
                        <div className="scene-media">
                          {thumb && <img src={thumb} alt={charsInFrame.join(" & ")} />}
                          {meta?.clip_url && (
                            <>
                              <a
                                className="btn btn-ghost"
                                href={meta.clip_url}
                                target="_blank"
                                rel="noreferrer"
                              >
                                Play 10s
                              </a>
                              <a
                                className="btn btn-ghost"
                                href={meta.clip_url}
                                download={`scene_${String(sc.scene_number).padStart(2, "0")}.mp4`}
                              >
                                Download
                              </a>
                            </>
                          )}
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            </section>
          )}
        </div>
      </div>
    </div>
  );
}
