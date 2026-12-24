/* Uspace project page. Needs static/js/vendor/gsap.min.js + ScrollTrigger.min.js (vendored, works from file://)
   and static/js/cloud.js. Sections:
     CONFIG   links + BibTeX from window.USPACE_CONFIG (top of index.html), copy button
     CHROME   navigation bar (dark over the stage, light over the body, current section) and reveal-on-scroll;
              runs without GSAP
     STREAM   one GSAP timeline in "stream seconds" drives frames, depth sweeps, dialogue, reel and the WebGL
              cloud. It loops by itself while on screen; the reel (frame strip + bar) is the scrubber and the
              button pauses; reduced motion = final state, no autoplay.
              Debug: ?t=4.5 freezes the stage at 4.5 s, ?static=1 final state, ?flow=1 no one-screen layout.
     CHARTS   bars and latency bars draw once when they enter the viewport (the case studies are static/js/cases.js).
     METHOD   architecture hotspots (hover/focus a caption; nothing is highlighted by itself).
     RECON    method / scene switcher. */
(function () {
  "use strict";
  var doc = document, root = doc.documentElement;
  function $(s, el) { return (el || doc).querySelector(s); }
  function $$(s, el) { return Array.prototype.slice.call((el || doc).querySelectorAll(s)); }

  /* ================================================================ CONFIG */
  var cfg = window.USPACE_CONFIG || {}, links = cfg.links || {};
  $$("[data-link]").forEach(function (a) {
    var url = links[a.getAttribute("data-link")];
    if (url) { a.href = url; a.classList.remove("soon"); a.removeAttribute("aria-disabled"); }
    else { a.classList.add("soon"); a.setAttribute("aria-disabled", "true"); a.removeAttribute("href"); }
  });
  var bib = $("#bibtex-text");
  if (bib && cfg.arxivId) bib.textContent = bib.textContent.replace(/\n  year /, "\n  eprint  = {" + cfg.arxivId + "},\n  archivePrefix = {arXiv},\n  year ");
  var copyBtn = $("#copy-bibtex");
  if (copyBtn && bib) copyBtn.addEventListener("click", function () {
    var text = bib.textContent;
    var copyLabel = $("#copy-label") || copyBtn;
    function done() {
      copyLabel.textContent = "Copied"; copyBtn.classList.add("done");
      setTimeout(function () { copyLabel.textContent = "Copy"; copyBtn.classList.remove("done"); }, 1600);
    }
    function fallback() {
      var ta = doc.createElement("textarea");
      ta.value = text; ta.setAttribute("readonly", ""); ta.style.position = "fixed"; ta.style.opacity = "0";
      doc.body.appendChild(ta); ta.select();
      try { doc.execCommand("copy"); done(); } catch (e) { copyLabel.textContent = "Select and copy"; }
      doc.body.removeChild(ta);
    }
    if (navigator.clipboard && window.isSecureContext) navigator.clipboard.writeText(text).then(done, fallback);
    else fallback();
  });

  /* ================================================================ CHROME (navigation, reveal) */
  (function () {
    var nav = $("#nav");
    if (nav) {
      var darks = $$(".on-dark"), navLinks = $$(".nav-links a"), ticking = false;
      var targets = navLinks.map(function (a) { return doc.getElementById(a.getAttribute("href").slice(1)); });
      var update = function () {
        ticking = false;
        var y = nav.offsetHeight / 2, dark = false, cur = -1, line = window.innerHeight * 0.38;
        darks.forEach(function (d) { var r = d.getBoundingClientRect(); if (r.top <= y && r.bottom > y) dark = true; });
        nav.classList.toggle("on-light", !dark);
        nav.classList.toggle("scrolled", window.scrollY > 6);
        targets.forEach(function (t, i) { if (t && t.getBoundingClientRect().top <= line) cur = i; });
        if (window.innerHeight + window.scrollY >= doc.documentElement.scrollHeight - 4) cur = targets.length - 1; // page end
        navLinks.forEach(function (a, i) {
          var on = i === cur;
          if (on === a.classList.contains("active")) return;
          a.classList.toggle("active", on);
          if (on) a.setAttribute("aria-current", "true"); else a.removeAttribute("aria-current");
        });
      };
      var onScroll = function () { if (!ticking) { ticking = true; requestAnimationFrame(update); } };
      window.addEventListener("scroll", onScroll, { passive: true });
      window.addEventListener("resize", onScroll);
      update();
    }
    var reveals = $$(".reveal");
    if (!("IntersectionObserver" in window) || /[?&]static=1/.test(location.search)) reveals.forEach(function (el) { el.classList.add("in"); });
    else {
      var io = new IntersectionObserver(function (entries) {
        entries.forEach(function (e) { if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); } });
      }, { rootMargin: "0px 0px -8% 0px", threshold: 0.06 });
      reveals.forEach(function (el) { io.observe(el); });
    }
  })();

  var gsap = window.gsap, ST = window.ScrollTrigger;
  if (!gsap || !ST) { root.classList.remove("js", "stream-pending"); return; } // static page without animation
  gsap.registerPlugin(ST);

  var Q = new URLSearchParams(location.search);
  var DEBUG_T = Q.has("t") ? parseFloat(Q.get("t")) : null;
  var STATIC = Q.get("static") === "1";
  var FORCE_FLOW = Q.get("flow") === "1";
  // The stage's stream comes from static/data/stream_<SCENE>.js (window.USPACE_STREAM = frames and dialogue,
  // window.USPACE_CLOUD = points and cameras). Default G = the paper Fig. 1 video from 16 s to 29 s.
  // ?scene=fig1 keeps the 19-29 s clip written in index.html (also the no-JS fallback). Other clips can be packed
  // with tools/prep_fig1_stream.py / tools/prep_demo_stream.py and opened with ?scene=<KEY>.
  var SCENE = /^[A-Za-z0-9]{1,12}$/.test(Q.get("scene") || "") ? Q.get("scene") : "G";
  if (SCENE === "fig1") SCENE = "";
  if (SCENE) doc.getElementById("stage").classList.add("loading"); // hide the fallback markup until the stream is in

  /* ================================================================ STREAM */
  var STREAM_T0 = 19;       // stream time of frame 0 in seconds (paper Fig. 1: t1 = 19 s)
  var T0 = 0.5;              // timeline seconds before frame 0's depth starts
  var NF = 11;               // frames of the stream (one per second)
  var LAST = NF - 1;         // last frame (stream seconds)
  var DUR = T0 + LAST + 1.2; // timeline length
  var HOLD = 2.2;            // seconds the final state stays before the loop starts again
  var stream = $("#stream"), stage = $("#stage"), world = $("#world"), opening = $("#opening");
  var cloud = null, streamT = -1, orbit = 0;

  // load the point cloud (a <script> works from file://, fetch would not)
  (function loadCloud() {
    var s = doc.createElement("script");
    s.src = SCENE ? "static/data/stream_" + SCENE + ".js" : "static/data/stream_cloud.js";
    s.onload = function () {
      if (SCENE) { if (window.USPACE_STREAM) applyScene(window.USPACE_STREAM); root.classList.remove("stream-pending"); stage.classList.remove("loading"); startPage(); }
      try {
        cloud = window.UspaceCloud && window.UspaceCloud.create({
          gl: $("#cloud-gl"), ov: $("#cloud-ov"), bg: $("#cloud-bg"), data: window.USPACE_CLOUD,
          padTop: function () { // phones: the feed overlays the top-left corner of the reconstruction
            var f = $("#feed"), w = world.getBoundingClientRect(), r = f.getBoundingClientRect();
            return r.left < w.right && r.right > w.left + 1 && r.top < w.top + 40 && r.bottom > w.top ? (r.bottom - w.top + 6) / w.height : 0;
          }
        });
      } catch (e) { cloud = null; }
      if (!cloud || !cloud.ok) { cloud = null; world.classList.add("no-gl"); return; }
      world.classList.add("ready");
      cloud.setOrbit(orbit); cloud.setTime(streamT);
    };
    s.onerror = function () { world.classList.add("no-gl"); root.classList.remove("stream-pending"); if (SCENE) { stage.classList.remove("loading"); startPage(); } };
    doc.body.appendChild(s);
  })();

  // rebuild the stage's frames, dialogue and reel for another stream (same markup as index.html writes for Fig. 1)
  function el(tag, cls, text) { var e = doc.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; }
  function applyScene(S) {
    NF = S.n; LAST = NF - 1; DUR = T0 + LAST + 1.2; STREAM_T0 = S.t0;
    stage.style.setProperty("--n", NF);
    var sec = function (k) { return (STREAM_T0 + k) + " s"; }, pad = function (k) { return (k < 10 ? "0" : "") + k; };
    var feed = $("#feed"), tags = $(".feed-tags", feed), strip = $(".strip"), chat = $("#chat"), marks = $(".reel-marks"), ticks = $(".reel-ticks");
    $$(".layer", feed).forEach(function (L) { L.remove(); });
    [strip, chat, marks, ticks].forEach(function (n) { while (n.firstChild) n.removeChild(n.firstChild); });
    function img(src, alt) { var i = el("img"); i.src = src; i.alt = alt || ""; i.width = 560; i.height = 420; return i; }
    for (var k = 0; k < NF; k++) {
      var f = S.img + "f" + pad(k) + ".webp", L = el("div", "layer"), wipe = el("div", "wipe"), inner = el("div", "wipe-in"), mini = el("div", "mini");
      L.setAttribute("data-k", k);
      var rgb = img(f, "Frame at " + sec(k)); rgb.className = "rgb";
      inner.appendChild(img(S.img + "d" + pad(k) + ".webp")); wipe.appendChild(inner); wipe.appendChild(el("i", "edge"));
      mini.appendChild(img(f)); mini.appendChild(el("span", "", "Input frame"));
      L.appendChild(rgb); L.appendChild(wipe); L.appendChild(mini); feed.insertBefore(L, tags);
      var li = el("li"), b = el("button"); b.type = "button"; b.setAttribute("data-k", k); b.setAttribute("aria-label", "Show the stream at " + sec(k));
      b.appendChild(img(f)); li.appendChild(b); strip.appendChild(li);
    }
    var words = ["Dialogue on the stream."];
    S.chat.forEach(function (c, i) {
      var li = el("li", "msg " + (c.type === "standby" ? "silent" : c.type) + (c.type === "a" && c.asked != null ? " late" : "")), p = el("p");
      li.setAttribute("data-at", c.at);
      li.appendChild(el("time", "", c.type === "q" || (c.type === "a" && c.asked != null) ? sec(c.at) : ""));
      var m = el("span"); m.style.setProperty("--k", c.at);
      if (c.type === "standby") {
        li.setAttribute("data-until", c.until);
        var w = el("span", "wait"); w.setAttribute("aria-hidden", "true"); w.appendChild(el("span", "wait-fill"));
        p.appendChild(el("span", "silent-word", "<standby>")); p.appendChild(w);
        m.className = "wait-span"; m.style.setProperty("--k2", c.until);
        words.push("Uspace stays on standby.");
      } else {
        p.textContent = c.text;
        if (c.type === "a" && c.asked != null) p.appendChild(el("small", "", "asked at " + sec(c.asked)));
        m.className = c.type === "q" ? "qm" : "am" + (c.asked != null ? " late" : "");
        words.push(c.type === "q" ? "At " + sec(c.at) + ": \u201c" + c.text + "\u201d" : "Uspace, at " + sec(c.at) + ": \u201c" + c.text + "\u201d");
        if (!S.keepAll && c.type === "q" && S.chat.slice(0, i).some(function (o) { return o.type === "q"; })) li.setAttribute("data-fresh", "1"); // a new turn: earlier ones leave
      }
      li.appendChild(p); chat.appendChild(li); marks.appendChild(m);
    });
    var tk = [];
    for (var t = 0; t < NF; t++) if (t === 0 || ((STREAM_T0 + t) % 5 === 0 && t >= 2 && t <= LAST - 2) || t === LAST) tk.push(t);
    tk.forEach(function (t) { var sp = el("span", "", sec(t)); sp.style.setProperty("--k", t); ticks.appendChild(sp); });
    var sr = $(".feed-col .sr-only"); if (sr) sr.textContent = words.join(" ");
    var sc = $("#scrub"); sc.setAttribute("aria-valuemin", STREAM_T0); sc.setAttribute("aria-valuemax", STREAM_T0 + LAST);
    $("#clock").textContent = sec(LAST);
    if (S.note) $(".stage-foot .note").textContent = S.note;
    var fb = $("#cloud-fallback"); if (fb) fb.remove(); // the static render belongs to the Fig. 1 scene
  }

  function buildStreamTimeline() {
    var tl = gsap.timeline({ paused: true, defaults: { ease: "none" } });
    var layers = $$(".feed .layer"), thumbs = $$(".strip button"), clock = $("#clock"), scrub = $("#scrub"), lastClock = "";
    layers.forEach(function (L, k) {
      var wipe = $(".wipe", L), inner = $(".wipe-in", L), edge = $(".edge", L), mini = $(".mini", L), at = T0 + k;
      gsap.set(L, { autoAlpha: 0 }); tl.set(L, { autoAlpha: 1 }, at); // the stage starts empty
      tl.fromTo(wipe, { xPercent: -100 }, { xPercent: 0, duration: 0.55 }, at + 0.05)
        .fromTo(inner, { xPercent: 100 }, { xPercent: 0, duration: 0.55 }, at + 0.05)
        .fromTo(edge, { autoAlpha: 1 }, { autoAlpha: 0, duration: 0.12 }, at + 0.6)
        .fromTo(mini, { autoAlpha: 0, scale: 1.6, transformOrigin: "100% 0%" }, { autoAlpha: 1, scale: 1, duration: 0.25, ease: "power2.out" }, at + 0.6)
        .fromTo(thumbs[k], { opacity: 0.28 }, { opacity: 1, duration: 0.15 }, at);
    });
    var msgs = $$("#chat .msg");
    msgs.forEach(function (m, i) {
      var at = T0 + parseFloat(m.getAttribute("data-at")) + (m.classList.contains("q") ? 0.05 : 0.65);
      if (m.getAttribute("data-fresh")) msgs.slice(0, i).forEach(function (o) { tl.set(o, { display: "none" }, at - 0.01); });
      tl.fromTo(m, { autoAlpha: 0, y: 10 }, { autoAlpha: 1, y: 0, duration: 0.3, ease: "power2.out" }, at);
    });
    tl.fromTo([clock, ".feed-tags"], { autoAlpha: 0 }, { autoAlpha: 1, duration: 0.2 }, T0);
    $$("#chat .silent").forEach(function (silent) { // the bar fills from the question until the answer
      var a0 = parseFloat(silent.getAttribute("data-at")), a1 = parseFloat(silent.getAttribute("data-until"));
      tl.fromTo($(".wait-fill", silent), { scaleX: 0 }, { scaleX: 1, duration: a1 - a0 }, T0 + a0 + 0.65)
        .fromTo(silent, { "--done": 0 }, { "--done": 1, duration: 0.01 }, T0 + a1 + 0.6);
    });
    tl.fromTo("#playhead-track", { xPercent: 100 * 0.5 / NF }, { xPercent: 100 * (LAST + 0.5) / NF, duration: LAST }, T0)
      .fromTo("#scrub-fill", { scaleX: 0.5 / NF }, { scaleX: (LAST + 0.5) / NF, duration: LAST }, T0)
      .set({}, {}, DUR);
    tl.eventCallback("onUpdate", function () {
      var t = tl.time() - T0;
      streamT = t;
      orbit = -0.35 * (1 - tl.time() / DUR); // swing into the paper's view as the stream plays
      var c = (STREAM_T0 + Math.max(0, Math.min(LAST, Math.floor(t)))) + " s";
      if (c !== lastClock) {
        clock.textContent = c; lastClock = c;
        scrub.setAttribute("aria-valuenow", parseInt(c, 10)); scrub.setAttribute("aria-valuetext", c);
      }
      if (cloud) { cloud.setOrbit(orbit); cloud.setTime(t); }
    });
    return tl;
  }

  var streamTL = null, streamMode = "";

  /* ================================================================ CHARTS, METHOD (enter-once) */
  function onceInView(el, fn, start) {
    ST.create({ trigger: el, start: start || "top 82%", once: true, onEnter: fn });
  }

  var keys = $$("#arch .keys button"), hots = $$("#arch .hot");
  function showHot(h) {
    hots.forEach(function (el) { el.classList.toggle("on", el.getAttribute("data-h") === h); });
    keys.forEach(function (el) { el.classList.toggle("on", el.getAttribute("data-h") === h); });
  }
  keys.forEach(function (k) {
    var h = k.getAttribute("data-h");
    function on() { showHot(h); }
    k.addEventListener("mouseenter", on); k.addEventListener("focus", on); k.addEventListener("click", on);
    k.addEventListener("mouseleave", function () { showHot(null); });
    k.addEventListener("blur", function () { showHot(null); });
  });

  function startPage() {
  var mm = gsap.matchMedia();
  mm.add({
    any: "all", // matchMedia only runs a handler when some condition matches: keep one that always does
    desk: "(min-width: 900px) and (min-height: 620px)",
    tall: "(min-height: 1160px)", // room for the navigation, the title and the stream in one screen
    reduce: "(prefers-reduced-motion: reduce)"
  }, function (ctx) {
    var reduce = ctx.conditions.reduce || STATIC;
    var desk = ctx.conditions.desk && !FORCE_FLOW && DEBUG_T === null && !reduce;

    // ---- stream
    var streamView = null, onScreen = false, userPaused = false, dragging = false;
    streamTL = buildStreamTimeline();
    if (reduce) {
      streamMode = "static"; stream.classList.add("flow", "still");
      streamTL.progress(1);
    } else if (DEBUG_T !== null) {
      streamMode = "debug"; stream.classList.add("flow");
      streamTL.time(T0 + DEBUG_T);
    } else {
      // plays by itself in a loop while the stage is on screen; the reel below is the scrubber
      streamMode = "loop";
      if (desk && ctx.conditions.tall) opening.classList.add("merged"); else stream.classList.add("flow");
      streamTL.repeat(-1).repeatDelay(HOLD).time(0);
      streamView = ST.create({
        trigger: stage, start: "top bottom", end: "bottom top",
        onToggle: function (self) { onScreen = self.isActive; sync(); }
      });
      onScreen = streamView.isActive; sync();
    }
    // ---- stream controls: pause button, and the reel (frame strip + bar) as one scrubber
    var reel = $("#reel"), scrubEl = $("#scrub"), ppBtn = $("#playpause"), ppLabel = $("#playpause-label");
    function sync() {
      if (streamMode !== "loop" || !streamTL) return;
      stream.classList.toggle("away", !onScreen); // stops the REC dot's pulse with the stream
      if (onScreen && !userPaused && !dragging) streamTL.play(); else streamTL.pause();
    }
    function setPaused(p) {
      userPaused = p; ppBtn.setAttribute("aria-pressed", p ? "true" : "false"); ppLabel.textContent = p ? "Play" : "Pause"; sync();
    }
    function seekTo(time) { // timeline seconds
      if (!streamTL) return;
      streamTL.time(Math.max(0, Math.min(DUR, time)));
    }
    function timeAt(clientX) { // the reel's time axis: frame k is centred at (k + 0.5) / NF of its width
      var r = reel.getBoundingClientRect();
      return T0 + Math.max(0, Math.min(LAST, (clientX - r.left) / r.width * NF - 0.5));
    }
    var togglePlay = function () {
      if (!userPaused && streamTL && streamTL.time() >= DUR - 0.01) seekTo(0);
      setPaused(!userPaused);
    };
    var onDown = function (e) {
      if (e.button || streamMode === "static") return;
      dragging = true; reel.classList.add("dragging");
      try { reel.setPointerCapture(e.pointerId); } catch (err) {}
      seekTo(timeAt(e.clientX)); sync();
      e.preventDefault();
    };
    var onMove = function (e) { if (dragging) seekTo(timeAt(e.clientX)); };
    var onUp = function () { if (!dragging) return; dragging = false; reel.classList.remove("dragging"); sync(); };
    var reelClick = function (e) { // keyboard activation of a thumbnail (pointer clicks are handled by the drag)
      var b = e.target.closest("button[data-k]");
      if (b && e.detail === 0) seekTo(T0 + parseInt(b.getAttribute("data-k"), 10) + 0.75);
    };
    var onKey = function (e) {
      var d = e.key === "ArrowRight" || e.key === "ArrowUp" ? 1 : e.key === "ArrowLeft" || e.key === "ArrowDown" ? -1 : 0;
      if (e.key === "Home") seekTo(T0 + 0.75); else if (e.key === "End") seekTo(T0 + LAST + 0.75);
      else if (e.key === " " || e.key === "Enter") togglePlay();
      else if (d) seekTo(T0 + Math.max(0, Math.min(LAST, Math.floor(streamTL.time() - T0) + d)) + 0.75);
      else return;
      e.preventDefault();
    };
    if (streamMode === "static") stream.classList.add("still");
    ppBtn.addEventListener("click", togglePlay);
    reel.addEventListener("pointerdown", onDown); reel.addEventListener("pointermove", onMove);
    reel.addEventListener("pointerup", onUp); reel.addEventListener("pointercancel", onUp);
    $(".strip").addEventListener("click", reelClick);
    scrubEl.addEventListener("keydown", onKey);

    // ---- bars
    $$(".chart, .ata").forEach(function (chart) {
      var fills = $$(".fill", chart);
      if (reduce || !fills.length) return;
      gsap.set(fills, { scaleX: 0 });
      onceInView(chart, function () {
        gsap.to(fills, { scaleX: 1, duration: 0.9, ease: "power3.out", stagger: 0.035 });
      });
    });

    // ---- latency bars
    if (!reduce) {
      var latBars = $$("#lat .b"), latVals = $$("#lat .v");
      gsap.set(latBars, { scaleY: 0, transformOrigin: "50% 100%" });
      gsap.set(latVals, { autoAlpha: 0 });
      onceInView($("#lat"), function () {
        gsap.timeline()
          .to(latBars, { scaleY: 1, duration: 0.7, ease: "power2.out", stagger: 0.04 })
          .to(latVals, { autoAlpha: 1, duration: 0.3, stagger: 0.04 }, 0.45);
      });
    }

    // ---- Geo KV cache: how it grows over the stream. Frame 1 stays as the anchor; each new frame enters on the right,
    //      the previous one moves into the sliding window, and a frame that leaves the window drops its patch tokens
    //      and keeps only its camera token. Restarts after KV_LAST frames; runs only while the figure is on screen.
    var kvKill = null;
    (function () {
      var live = $("#kv-live"), stat = $("#kv-static");
      if (reduce || !live || !stat) return;
      var NS = "http://www.w3.org/2000/svg", Y = 577.25, KV_LAST = 12;
      var X = { cur: 1612.1, win: 1452.1, b: 1292.11, a: 1137.11, anchor: 1004 };
      var count = $("#kv-count"), feed = $("#kv-in"), lab = {};
      $$("#arch .kv-l").forEach(function (el) { lab[el.getAttribute("data-s")] = el; });
      var anchor = null, q = [], t = 0, timer = null, running = false;
      function show(k, on) { gsap.to(lab[k], { autoAlpha: on ? 1 : 0, duration: 0.3, overwrite: true }); }
      function frame() {
        var g = doc.createElementNS(NS, "g"), i, r;
        g.setAttribute("class", "kvf");
        for (i = 0; i < 5; i++) {
          r = doc.createElementNS(NS, "rect");
          r.setAttribute("class", i < 4 ? "tv p" + i : "tq");
          r.setAttribute("x", 30 * i); r.setAttribute("width", 20); r.setAttribute("height", 20); r.setAttribute("rx", 3);
          g.appendChild(r);
        }
        r = doc.createElementNS(NS, "path"); r.setAttribute("class", "tqs"); r.setAttribute("d", "M123,17L137,3");
        g.appendChild(r); live.appendChild(g);
        gsap.fromTo(g, { x: X.cur, y: Y + 30, autoAlpha: 0 }, { y: Y, autoAlpha: 1, duration: 0.5, ease: "power2.out" });
        gsap.fromTo(feed, { autoAlpha: 0.25 }, { autoAlpha: 1, duration: 0.5 });
        return g;
      }
      function move(g, x) { gsap.to(g, { x: x, duration: 0.6, ease: "power2.inOut" }); }
      function reset() {
        gsap.to(live.children, { autoAlpha: 0, duration: 0.4, onComplete: function () {
          while (live.firstChild) live.removeChild(live.firstChild);
          anchor = null; q = []; t = 0;
          ["more", "anchor", "ev", "win"].forEach(function (k) { show(k, false); });
        } });
      }
      function tick() {
        if (!running) return;
        if (t >= KV_LAST) { reset(); timer = gsap.delayedCall(1.2, tick); return; }
        var n = q.length;
        if (t === 1) { anchor = q.pop(); move(anchor, X.anchor); show("anchor", true); n = 0; }
        if (n >= 1) { move(q[n - 1], X.win); show("win", true); }
        if (n >= 2) { move(q[n - 2], X.b); q[n - 2].classList.add("ev"); show("ev", true); }
        if (n >= 3) { move(q[n - 3], X.a); q[n - 3].classList.add("sq"); show("more", true); }
        if (n >= 4) { (function (g) { gsap.to(g, { autoAlpha: 0, duration: 0.4, onComplete: function () { if (g.parentNode) live.removeChild(g); } }); })(q.shift()); }
        q.push(frame()); t += 1;
        count.textContent = "frame " + t;
        timer = gsap.delayedCall(t >= KV_LAST ? 2.4 : 1.3, tick);
      }
      gsap.set(stat, { autoAlpha: 0 });
      ["more", "anchor", "ev", "win"].forEach(function (k) { gsap.set(lab[k], { autoAlpha: 0 }); });
      var st = ST.create({ trigger: "#arch", start: "top 85%", end: "bottom 10%", onToggle: function (self) {
        running = self.isActive;
        if (timer) { timer.kill(); timer = null; }
        if (running) timer = gsap.delayedCall(0.4, tick);
      } });
      kvKill = function () {
        running = false; if (timer) timer.kill(); st.kill();
        gsap.killTweensOf(live.children);
        while (live.firstChild) live.removeChild(live.firstChild);
        count.textContent = "";
        gsap.set([stat, feed, lab.more, lab.anchor, lab.ev, lab.win], { clearProps: "all" });
      };
    })();

    return function () {
      if (kvKill) kvKill();
      stream.classList.remove("flow", "still");
      opening.classList.remove("merged");
      ppBtn.removeEventListener("click", togglePlay);
      reel.removeEventListener("pointerdown", onDown); reel.removeEventListener("pointermove", onMove);
      reel.removeEventListener("pointerup", onUp); reel.removeEventListener("pointercancel", onUp);
      $(".strip").removeEventListener("click", reelClick);
      scrubEl.removeEventListener("keydown", onKey);
      streamTL = null; streamMode = "";
    };
  });

  }
  if (!SCENE) startPage();

  /* ================================================================ RECON switcher (no motion needed) */
  var scene = "scene0727_00", method = "GT";
  var NAMES = { GT: "Ground truth", G2VLM: "G²VLM", GeoVR: "GeoVR", StreamVGGT: "StreamVGGT" };
  var SCENES = { scene0727_00: "a ScanNet bathroom", "office-seq-06": "a 7-Scenes office", pipes: "an ETH3D room with pipes" };
  function updateRecon(changedScene) {
    var other = $("#rv-other"), ours = $("#rv-ours");
    other.src = "static/images/recon/" + scene + "_" + method + ".webp";
    other.alt = (method === "GT" ? "Ground-truth" : NAMES[method]) + " point map of " + SCENES[scene];
    $("#rv-other-cap").textContent = NAMES[method];
    if (changedScene) {
      ours.src = "static/images/recon/" + scene + "_Ours.webp";
      ours.alt = "Uspace point map of " + SCENES[scene];
      $("#rv-strip").src = "static/images/recon/" + scene + "_strip.webp";
    }
    gsap.fromTo(changedScene ? [ours, other] : [other], { opacity: 0.25 }, { opacity: 1, duration: 0.35, overwrite: true });
  }
  function seg(id, attr, set) {
    $("#" + id).addEventListener("click", function (e) {
      var b = e.target.closest("button[" + attr + "]");
      if (!b || b.getAttribute("aria-pressed") === "true") return;
      $$("#" + id + " button").forEach(function (x) { x.setAttribute("aria-pressed", x === b ? "true" : "false"); });
      set(b.getAttribute(attr));
    });
  }
  seg("rec-method", "data-m", function (v) { method = v; updateRecon(false); });
  seg("rec-scene", "data-s", function (v) { scene = v; updateRecon(true); });

  /* ================================================================ layout changes */
  $$("details").forEach(function (d) { d.addEventListener("toggle", function () { ST.refresh(); }); });
  if (doc.fonts && doc.fonts.ready) doc.fonts.ready.then(function () { ST.refresh(); });
  window.addEventListener("load", function () {
    ST.refresh();
    if (Q.has("y")) { window.scrollTo(0, parseFloat(Q.get("y"))); ST.update(); } // debug: start scrolled (screenshots)
  });
})();
