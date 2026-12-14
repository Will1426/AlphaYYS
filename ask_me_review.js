/* Read the local source movie on demand. Manual stepping always decodes the numbered source frame. */
const reviewClip = (() => {
  const el = id => document.getElementById(id);
  const panel = el("motionPanel"), movie = el("movie"), slider = el("scrub");
  let row = null, current = 0, furthest = null, earliest = null, generation = 0, timer = 0, monitor = 0;

  function stop() {
    generation++;
    clearTimeout(timer);
    cancelAnimationFrame(monitor);
    movie.pause();
  }
  function clear() {
    stop();
    row = null;
    furthest = earliest = null;
    panel.open = false;
    movie.hidden = true;
    el("still").hidden = true;
    if (movie.hasAttribute("src")) {
      movie.removeAttribute("src");
      movie.load();
    }
  }
  function mark(n, viewed) {
    current = n;
    slider.value = n;
    const m = row.motion;
    const prior = m.turn_start != null && n < m.turn_start;
    const past = m.turn_end_exclusive !== null && n >= m.turn_end_exclusive;
    el("motionLabel").textContent = "#" + n + " · " + (n / m.fps).toFixed(2) + " 秒　" +
      (prior ? "前手上下文" : past ? "已跨过行动条切换，仅作后续上下文" : m.turn_end_exclusive === null ? "行动条边界待确认" : "本手区间");
    el("motionLabel").classList.toggle("pastTurn", past || prior);
    if (viewed) { furthest = Math.max(furthest ?? n, n); earliest = Math.min(earliest ?? n, n); }
  }
  function load(q) {
    row = q;
    const m = q.motion;
    slider.min = m.scrub_first ?? m.first;
    slider.max = m.last;
    const cue = el("jumpCast");
    cue.hidden = !["目标", "技能"].includes(q.field_type) || m.release_frame == null || m.settlement >= m.release_frame;
    if (!cue.hidden) cue.textContent = "三帧均早于面板收起 · 跳到原帧 #" + m.release_frame;
    mark(m.highlight, false);
  }
  function still(n, ticket, done) {
    const image = new Image();
    image.id = "still";
    image.alt = "原片第 " + n + " 帧";
    image.onload = () => {
      if (ticket !== generation || !row) return;
      el("still").replaceWith(image);
      movie.hidden = true;
      mark(n, true);
      if (done) done();
    };
    image.onerror = () => {
      if (ticket === generation) el("motionLabel").textContent = "该原帧无法解码，请尝试相邻帧。";
    };
    image.src = "/frame/" + row.id + "/native?n=" + n;
  }
  function step(n) {
    if (!row) return;
    stop();
    still(Math.max(row.motion.scrub_first ?? row.motion.first, Math.min(row.motion.last, n)), generation);
  }
  function playFrames(n, limit, ticket) {
    if (ticket !== generation || !row) return;
    still(n, ticket, () => {
      if (n >= limit) return;
      // For an unsupported video codec, limit fallback decoding to eight images per second.
      const perSecond = row.motion.fps * Number(el("rate").value);
      const stride = Math.max(1, Math.ceil(perSecond / 8));
      timer = setTimeout(() => playFrames(Math.min(limit,n+stride), limit, ticket), 1000 * stride / perSecond);
    });
  }
  async function play(tail) {
    if (!row) return;
    stop();
    const ticket = generation, m = row.motion;
    const begin = tail ? m.settlement : m.first;
    const limit = tail ? m.last : Math.min(m.last, (m.turn_end_exclusive ?? (m.last+1))-1);
    const url = "/video/" + row.id;
    if (movie.getAttribute("src") !== url) {
      // preload="none" keeps the 495-card queue idle until a reviewer elects to play.
      movie.preload = "metadata";
      movie.src = url;
      movie.load();
    }
    try {
      if (movie.readyState < HTMLMediaElement.HAVE_METADATA) {
        await new Promise((resolve,reject) => {
          function finish() {
            clearTimeout(deadline);
            movie.removeEventListener("loadedmetadata",ready);
            movie.removeEventListener("error",failed);
          }
          function ready() { finish(); resolve(); }
          function failed() { finish(); reject(Error("metadata")); }
          const deadline = setTimeout(failed,4000);
          movie.addEventListener("loadedmetadata",ready);
          movie.addEventListener("error",failed);
          if (movie.error) failed();
        });
      }
      if (ticket !== generation) return;
      movie.currentTime = (begin+.15)/m.fps;
      movie.playbackRate = Number(el("rate").value);
      await movie.play();
      if (ticket !== generation) return;
      el("still").hidden = true;
      movie.hidden = false;
      function tick() {
        if (ticket !== generation) return;
        const n = Math.floor(movie.currentTime*m.fps);
        if (n >= limit || movie.ended) {
          stop();
          still(limit, generation);
          return;
        }
        if (n >= begin) mark(n,true);
        monitor = requestAnimationFrame(tick);
      }
      tick();
    } catch {
      if (ticket === generation) playFrames(begin, limit, ticket);
    }
  }
  el("jumpCast").onclick = () => {
    if (!row || row.motion.release_frame == null) return;
    panel.open = true;
    mark(row.motion.release_frame, false);
    step(row.motion.release_frame);
  };
  el("playTurn").onclick = () => play(false);
  el("playTail").onclick = () => play(true);
  el("pauseClip").onclick = stop;
  el("stepBack").onclick = () => step(current-1);
  el("stepNext").onclick = () => step(current+1);
  el("rate").onchange = () => { movie.playbackRate=Number(el("rate").value); };
  slider.oninput = () => step(Number(slider.value));
  panel.ontoggle = () => {
    if (!row) return;
    if (!panel.open) stop();
    else if (movie.hidden && el("still").hidden) step(current);
  };
  return {load, clear, lastSeen:()=>furthest, firstSeen:()=>earliest};
})();
