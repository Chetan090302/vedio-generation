import React, { useEffect, useRef, useState } from "react";

export default function App() {
  const [characters, setCharacters] = useState([]);
  const [apiReady, setApiReady] = useState(null);
  const [hfTokenCount, setHfTokenCount] = useState(0);
  const [ttsProvider, setTtsProvider] = useState("sarvam");

  const [recentRuns, setRecentRuns] = useState([]);
  const [selectedRunId, setSelectedRunId] = useState("");

  const [runId, setRunId] = useState(null);
  const [plan, setPlan] = useState(null);
  const [scenes, setScenes] = useState([]);
  const [audioClips, setAudioClips] = useState([]);
  const [combinedAudioUrl, setCombinedAudioUrl] = useState(null);
  const [job, setJob] = useState(null);
  const [finalVideoUrl, setFinalVideoUrl] = useState(null);
  const [silentVideoUrl, setSilentVideoUrl] = useState(null);
  const [youtubeUrl, setYoutubeUrl] = useState(null);
  const [characterUrls, setCharacterUrls] = useState({});

  const [errorMsg, setErrorMsg] = useState("");
  const [isGenerating, setIsGenerating] = useState(false);
  const [videoOnly, setVideoOnly] = useState(true);
  const [audioOnly, setAudioOnly] = useState(false);
  const [storyText, setStoryText] = useState("");
  const pollRef = useRef(null);
  const activeJobIdRef = useRef(null);

  useEffect(() => {
    fetch("/api/health")
      .then(async (r) => {
        setApiReady(r.ok);
        if (r.ok) {
          const data = await r.json().catch(() => ({}));
          setHfTokenCount(Number(data?.hf_token_count || 0));
          if (data?.tts_provider) setTtsProvider(String(data.tts_provider));
        }
      })
      .catch(() => setApiReady(false));

    fetch("/api/characters", { cache: "no-store" })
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
        if (data.audio_clips?.length) setAudioClips(data.audio_clips);
        if (data.combined_audio_url) setCombinedAudioUrl(data.combined_audio_url);
        if (data.final_video_url) setFinalVideoUrl(data.final_video_url);
        if (data.silent_video_url) setSilentVideoUrl(data.silent_video_url);
        if (data.youtube_url) setYoutubeUrl(data.youtube_url);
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
    try {
      setIsGenerating(true);
      setFinalVideoUrl(null);
      setSilentVideoUrl(null);
      setYoutubeUrl(null);
      setPlan(null);
      setScenes([]);
      setAudioClips([]);
      setCombinedAudioUrl(null);
      setSelectedRunId("");

      const fd = new FormData();
      fd.append("story_text", storyText);
      fd.append("video_only", videoOnly && !audioOnly ? "true" : "false");
      fd.append("audio_only", audioOnly ? "true" : "false");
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
      setAudioClips([]);
      setCombinedAudioUrl(null);
      setFinalVideoUrl(null);
      setSilentVideoUrl(null);
      setYoutubeUrl(null);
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
      setAudioClips(data.audio_clips || []);
      setCombinedAudioUrl(data.combined_audio_url || null);
      setFinalVideoUrl(data.final_video_url || null);
      setSilentVideoUrl(data.silent_video_url || null);
      setYoutubeUrl(data.youtube_url || null);
      if (data.character_urls) setCharacterUrls(data.character_urls);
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
        {/* LEFT: Characters and random-story generation */}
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
              <h2>3D Story Studio</h2>
              <span className="pill">{videoOnly ? "6 scenes · 5s clips · 3D only" : "6 scenes · narration-timed"}</span>
            </div>

            <p className="muted-note">
              {videoOnly
                ? "Enter any story idea (or leave blank for a random story) to generate a 3D animated video with 5-second continuous clips and zero lip movement."
                : "Enter any story idea (or leave blank for a random story) to generate a 3D animated video with Telugu narration."}
            </p>

            <textarea
              rows={4}
              value={storyText}
              onChange={(e) => setStoryText(e.target.value)}
              disabled={isGenerating}
              placeholder="Describe your 3D animated story idea and characters (optional)..."
              style={{ width: "100%", marginBottom: "12px", resize: "vertical" }}
            />

            <label style={{ display: "flex", alignItems: "center", gap: "8px", marginBottom: "8px", cursor: "pointer", fontSize: "0.9rem" }}>
              <input
                type="checkbox"
                checked={videoOnly}
                onChange={(e) => {
                  const next = e.target.checked;
                  setVideoOnly(next);
                  if (next) setAudioOnly(false);
                }}
                disabled={isGenerating}
              />
              <span>3D Video Only (No narration / no upload)</span>
            </label>

            <label style={{ display: "flex", alignItems: "center", gap: "8px", marginBottom: "12px", cursor: "pointer", fontSize: "0.9rem" }}>
              <input
                type="checkbox"
                checked={audioOnly}
                onChange={(e) => {
                  const next = e.target.checked;
                  setAudioOnly(next);
                  if (next) setVideoOnly(false);
                }}
                disabled={isGenerating}
              />
              <span>Audio Only (No video / no upload)</span>
            </label>

            <div className="actions-bar">
              <button
                type="button"
                className="btn btn-primary"
                onClick={handleGenerate}
                disabled={isGenerating}
                style={{ width: "100%" }}
              >
                {isGenerating
                  ? audioOnly
                    ? "Generating Audio..."
                    : "Generating 3D Video..."
                  : audioOnly
                  ? "Generate Audio Only"
                  : videoOnly
                  ? "Generate 3D Video"
                  : "Generate Narrated Video"}
              </button>
            </div>
          </section>
        </div>

        {/* RIGHT: Progress, Final Videos, Story & Scenes */}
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
                <h2>Final Narrated Video</h2>
                <div className="scene-badges">
                  <span className="pill ok">
                    {plan?.total_duration_seconds
                      ? `${Math.round(plan.total_duration_seconds)}s`
                      : "MP4"}
                  </span>
                  {youtubeUrl && (
                    <a className="btn btn-ghost" href={youtubeUrl} target="_blank" rel="noreferrer">
                      View on YouTube
                    </a>
                  )}
                  <a className="btn btn-ghost" href={finalVideoUrl} download>
                    Download Narrated MP4
                  </a>
                  {audioClips.length > 0 && (
            <section className="card">
              <div className="card-header">
                <h2>Generated Audio Tracks</h2>
                <span className="pill ok">
                  {plan?.tts_provider || ttsProvider} · {audioClips.length} clips
                </span>
              </div>
              {combinedAudioUrl && (
                <div className="scene-card" style={{ marginBottom: 12 }}>
                  <div className="scene-top">
                    <div className="scene-badges">
                      <strong>Full Combined Story Audio</strong>
                      {plan?.total_duration_seconds && (
                        <span className="pill ok">
                          {Number(plan.total_duration_seconds).toFixed(1)}s
                        </span>
                      )}
                    </div>
                    <a
                      className="btn btn-ghost"
                      href={combinedAudioUrl}
                      download="combined_story_audio.mp3"
                    >
                      Download Full MP3
                    </a>
                  </div>
                  <audio controls src={combinedAudioUrl} style={{ width: "100%" }} />
                </div>
              )}
              <div className="scene-list">
                {audioClips.map((clip) => (
                  <div className="scene-card" key={clip.scene_number}>
                    <div className="scene-top">
                      <div className="scene-badges">
                        <strong>Scene {clip.scene_number}</strong>
                        <span className="pill warn">{clip.emotion || "normal"}</span>
                      </div>
                      <a
                        className="btn btn-ghost"
                        href={clip.audio_url}
                        download={`telugu_scene_${String(clip.scene_number).padStart(2, "0")}.wav`}
                      >
                        Download WAV
                      </a>
                    </div>
                    {clip.telugu_text && (
                      <p className="muted-note" style={{ margin: "0 0 8px" }}>
                        {clip.telugu_text}
                      </p>
                    )}
                    <audio controls src={clip.audio_url} style={{ width: "100%" }} />
                  </div>
                ))}
              </div>
            </section>
          )}

          {silentVideoUrl && (
                    <a className="btn btn-ghost" href={silentVideoUrl} download>
                      Download Silent Video
                    </a>
                  )}
                </div>
              </div>
              <div className="video-theater">
                <video key={finalVideoUrl} src={finalVideoUrl} controls playsInline />
              </div>
            </section>
          )}

          {audioClips.length > 0 && (
            <section className="card">
              <div className="card-header">
                <h2>Generated Audio Tracks</h2>
                <span className="pill ok">
                  {plan?.tts_provider || ttsProvider} · {audioClips.length} clips
                </span>
              </div>
              {combinedAudioUrl && (
                <div className="scene-card" style={{ marginBottom: 12 }}>
                  <div className="scene-top">
                    <div className="scene-badges">
                      <strong>Full Combined Story Audio</strong>
                      {plan?.total_duration_seconds && (
                        <span className="pill ok">
                          {Number(plan.total_duration_seconds).toFixed(1)}s
                        </span>
                      )}
                    </div>
                    <a
                      className="btn btn-ghost"
                      href={combinedAudioUrl}
                      download="combined_story_audio.mp3"
                    >
                      Download Full MP3
                    </a>
                  </div>
                  <audio controls src={combinedAudioUrl} style={{ width: "100%" }} />
                </div>
              )}
              <div className="scene-list">
                {audioClips.map((clip) => (
                  <div className="scene-card" key={clip.scene_number}>
                    <div className="scene-top">
                      <div className="scene-badges">
                        <strong>Scene {clip.scene_number}</strong>
                        <span className="pill warn">{clip.emotion || "normal"}</span>
                      </div>
                      <a
                        className="btn btn-ghost"
                        href={clip.audio_url}
                        download={`telugu_scene_${String(clip.scene_number).padStart(2, "0")}.wav`}
                      >
                        Download WAV
                      </a>
                    </div>
                    {clip.telugu_text && (
                      <p className="muted-note" style={{ margin: "0 0 8px" }}>
                        {clip.telugu_text}
                      </p>
                    )}
                    <audio controls src={clip.audio_url} style={{ width: "100%" }} />
                  </div>
                ))}
              </div>
            </section>
          )}

          {silentVideoUrl && (
            <section className="card">
              <div className="card-header">
                <h2>Silent Video for Alternate Audio</h2>
                <a className="btn btn-ghost" href={silentVideoUrl} download>
                  Download Silent MP4
                </a>
              </div>
              <p className="muted-note">
                Complete stitched video without narration, for testing other audio tracks.
              </p>
              <div className="video-theater">
                <video key={silentVideoUrl} src={silentVideoUrl} controls playsInline />
              </div>
            </section>
          )}

          {plan?.scenes?.length > 0 && (
            <section className="card">
              <div className="card-header">
                <h2>Generated Scenes</h2>
                <span className="pill">
                  {plan.scenes.length} scenes
                  {plan.total_duration_seconds
                    ? ` · ${Math.round(plan.total_duration_seconds)}s`
                    : ""}
                </span>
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
                          <span className="pill">
                            {Number(sc.duration_seconds || 10).toFixed(1)}s
                          </span>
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
                          <p style={{ margin: 0, lineHeight: 1.55, color: "var(--muted)" }}>
                            {meta?.scene_summary || sc.summary || sc.first_half_prompt}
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
                                Play clip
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
                          {meta?.cumulative_url && (
                            <>
                              <a
                                className="btn btn-ghost"
                                href={meta.cumulative_url}
                                target="_blank"
                                rel="noreferrer"
                              >
                                Play 1–{sc.scene_number}
                              </a>
                              <a
                                className="btn btn-ghost"
                                href={meta.cumulative_url}
                                download={`scenes_01_to_${String(sc.scene_number).padStart(2, "0")}.mp4`}
                              >
                                Download 1–{sc.scene_number}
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
