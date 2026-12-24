/* Uspace project page: case-study player (section 02) and reconstruction gallery (section 03).
   Scenes are packed by tools/prep_scene_pack.py into static/data/scene_<KEY>.js (window.USPACE_SCENES[KEY]) and loaded
   on demand with a <script> tag (works from file://). Drawing is static/js/cloud.js, the same renderer as the opening
   stage. The cases themselves (questions, answers, per-frame response probabilities, reference values) are page
   content: a JSON block in index.html (#cases-data, #gallery-data).
     PLAYER   one viewer: growing reconstruction, input frame, clock, play / scrub bar; plays only while on screen
     CASES    tabs + the question / response-probability / answer panel that follows the player's time
     GALLERY  scene tiles + the same player over a whole walk, predicted and true camera path
   Debug: ?case=<id> / ?gscene=<KEY> open that case / gallery scene, ?ct=12.5 freezes the players at stream time 12.5, ?static=1 shows final states. */
(function () {
  "use strict";
  var doc = document, NS = "http://www.w3.org/2000/svg";
  function $(s, el) { return (el || doc).querySelector(s); }
  function $$(s, el) { return Array.prototype.slice.call((el || doc).querySelectorAll(s)); }
  function el(tag, cls, text) { var e = doc.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; }
  function svg(tag, attrs) { var e = doc.createElementNS(NS, tag); for (var k in attrs) e.setAttribute(k, attrs[k]); return e; }
  function clamp(x, a, b) { return Math.max(a, Math.min(b, x)); }
  function pad2(k) { return (k < 10 ? "0" : "") + k; }
  function json(id) { var n = doc.getElementById(id); try { return n ? JSON.parse(n.textContent) : null; } catch (e) { return null; } }
  var Q = new URLSearchParams(location.search);
  var REDUCE = (window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches) || Q.get("static") === "1";
  var FREEZE = Q.has("ct") ? parseFloat(Q.get("ct")) : null;

  /* ================================================================ scene loader */
  var waiting = {};
  function loadScene(key, cb) {
    var have = window.USPACE_SCENES && window.USPACE_SCENES[key];
    if (have) { cb(have); return; }
    if (waiting[key]) { waiting[key].push(cb); return; }
    waiting[key] = [cb];
    var s = doc.createElement("script");
    s.src = "static/data/scene_" + key + ".js";
    s.onload = s.onerror = function () {
      var S = (window.USPACE_SCENES && window.USPACE_SCENES[key]) || null, list = waiting[key];
      delete waiting[key];
      list.forEach(function (f) { f(S); });
    };
    doc.body.appendChild(s);
  }

  /* ================================================================ PLAYER */
  // root: an element holding .viewer (canvases, .pip, .v-clock) and .v-bar (button .v-play, .v-track).
  function Player(root, onTime) {
    var self = this;
    this.root = root; this.onTime = onTime || function () {};
    this.viewer = $(".viewer", root);
    this.gl = $("canvas.gl", root); this.ov = $("canvas.ov", root); this.bg = $("canvas.bg", root);
    this.pip = $(".pip", root); this.pipImg = $(".pip img", root); this.pipCap = $(".pip figcaption", root);
    this.clock = $(".v-clock", root); this.btn = $(".v-play", root); this.btnLabel = $(".v-play span", root);
    this.track = $(".v-track", root); this.fill = $(".v-fill", root); this.knob = $(".v-knob", root); this.marks = $(".v-marks", root);
    this.t0Label = $(".v-t0", root); this.t1Label = $(".v-t1", root);
    this.cloud = null; this.scene = null; this.clip = null; this.t = 0; this.raf = 0; this.last = 0;
    this.visible = false; this.userPaused = false; this.dragging = false; this.hold = 0; this.token = 0;
    this.btn.addEventListener("click", function () {
      if (!self.clip) return;
      if (!self.userPaused && self.t >= self.clip.b + self.tail() - 0.01) self.seek(self.clip.a);
      self.setPaused(!self.userPaused);
    });
    var at = function (e) { var r = self.track.getBoundingClientRect(); return self.clip.a + clamp((e.clientX - r.left) / r.width, 0, 1) * (self.clip.b - self.clip.a); };
    this.track.addEventListener("pointerdown", function (e) {
      if (e.button || !self.clip) return;
      self.dragging = true; self.track.classList.add("dragging");
      try { self.track.setPointerCapture(e.pointerId); } catch (err) { /* ignore */ }
      self.seek(at(e)); e.preventDefault();
    });
    this.track.addEventListener("pointermove", function (e) { if (self.dragging) self.seek(at(e)); });
    var up = function () { if (!self.dragging) return; self.dragging = false; self.track.classList.remove("dragging"); self.sync(); };
    this.track.addEventListener("pointerup", up); this.track.addEventListener("pointercancel", up);
    this.track.addEventListener("keydown", function (e) {
      if (!self.clip) return;
      var d = e.key === "ArrowRight" || e.key === "ArrowUp" ? 1 : e.key === "ArrowLeft" || e.key === "ArrowDown" ? -1 : 0;
      if (e.key === " " || e.key === "Enter") self.btn.click();
      else if (d) self.seek(clamp(Math.round(self.t) + d, self.clip.a, self.clip.b));
      else return;
      e.preventDefault();
    });
    if ("IntersectionObserver" in window) {
      new IntersectionObserver(function (es) { self.visible = es[0].isIntersecting; self.sync(); }, { threshold: 0.15 }).observe(this.viewer);
    } else this.visible = true;
  }
  Player.prototype.tail = function () { return 0.9; }; // stream time after the last frame, so its points finish arriving
  Player.prototype.setPaused = function (p) {
    this.userPaused = p; this.btn.setAttribute("aria-pressed", p ? "true" : "false");
    if (this.btnLabel) this.btnLabel.textContent = p ? "Play" : "Pause";
    this.sync();
  };
  Player.prototype.running = function () { return !!this.clip && this.visible && !this.userPaused && !this.dragging && !REDUCE && FREEZE === null; };
  // start or stop the frame loop; a (re)start takes a fresh time base, so a pause never shows up as a jump
  Player.prototype.sync = function () {
    var self = this, run = this.running();
    if (run && !this.raf) { this.last = 0; this.raf = requestAnimationFrame(function (now) { self.tick(now); }); }
    if (!run && this.raf) { cancelAnimationFrame(this.raf); this.raf = 0; }
  };
  Player.prototype.tick = function (now) {
    this.raf = 0;
    var c = this.clip; if (!c) return;
    var dt = this.last ? Math.min(0.1, (now - this.last) / 1000) : 0; this.last = now;
    var end = c.b + this.tail();
    if (this.t >= end) { this.hold += dt; if (this.hold >= (c.hold == null ? 2.4 : c.hold)) { this.hold = 0; this.render(c.a); } }
    else this.render(Math.min(end, this.t + dt * (c.speed || 2)));
    var self = this;
    if (this.running()) this.raf = requestAnimationFrame(function (n) { self.tick(n); });
  };
  Player.prototype.seek = function (t) { this.hold = 0; this.render(t); };
  Player.prototype.render = function (t) {
    var c = this.clip, S = this.scene; if (!c || !S) return;
    this.t = t;
    var k = clamp(Math.floor(t), 0, S.n - 1), span = Math.max(1e-6, c.b - c.a), f = clamp((t - c.a) / span, 0, 1);
    if (this.cloud) {
      this.cloud.setOrbit((c.orbit == null ? -0.3 : c.orbit) * (1 - clamp((t - c.a) / (span + this.tail()), 0, 1)));
      this.cloud.setTime(t);
    }
    var sec = (c.sec || function (x) { return x; })(k * S.spf);
    var label = (Math.round(sec * 10) / 10) + " s";
    if (this.clock.textContent !== label) this.clock.textContent = label;
    // input frame: the one of this stream second if it is packed, else the latest packed one before it
    var fr = -1, list = S.frames;
    for (var i = 0; i < list.length && list[i] <= k; i++) fr = list[i];
    if (fr < 0) fr = list[0];
    if (fr !== this.shown) {
      this.shown = fr; this.pipImg.src = S.img + "f" + pad2(fr) + ".webp";
      if (this.pipCap) this.pipCap.textContent = list.length < S.n ? "Input frame at " + (c.sec ? c.sec(fr * S.spf) : fr * S.spf) + " s" : "Input frame";
      var nx = list[list.indexOf(fr) + 1]; if (nx != null) { var im = new Image(); im.src = S.img + "f" + pad2(nx) + ".webp"; }
    }
    this.fill.style.transform = "scaleX(" + f.toFixed(4) + ")";
    this.knob.style.left = (f * 100).toFixed(2) + "%";
    this.track.setAttribute("aria-valuenow", Math.round(sec)); this.track.setAttribute("aria-valuetext", label);
    this.onTime(t, k);
  };
  // clip: {a, b (frames), speed (frames per second), keys, draw, marks: [{t, type: "q"|"a"|"w", to}], sec(x) -> seconds shown}
  Player.prototype.open = function (key, clip, done) {
    var self = this, token = ++this.token;
    this.root.classList.add("loading");
    if (this.raf) { cancelAnimationFrame(this.raf); this.raf = 0; }
    loadScene(key, function (S) {
      if (token !== self.token) return; // another case was picked meanwhile
      if (self.cloud) { self.cloud.destroy(); self.cloud = null; }
      self.root.classList.remove("loading");
      if (!S) { self.root.classList.add("failed"); if (done) done(null); return; }
      if (clip.b == null) clip.b = S.n - 1; // the whole walk
      self.scene = S; self.clip = clip; self.shown = -2; self.hold = 0;
      self.pip.classList.toggle("portrait", !!S.portrait);
      var sec = clip.sec || function (x) { return x; };
      try {
        self.cloud = window.UspaceCloud && window.UspaceCloud.create({
          gl: self.gl, ov: self.ov, bg: self.bg, data: S.cloud, keys: clip.keys || [], t0: 0, fitTo: clip.fit == null ? clip.b : clip.fit, margin: clip.margin == null ? 0.1 : clip.margin,
          gt: clip.gt ? S.gt : null, draw: clip.draw || null, path: 2.6,
          label: function (k) { return (Math.round(sec(k * S.spf) * 10) / 10) + " s"; },
          padTop: function () { return 0; }
        });
      } catch (e) { self.cloud = null; }
      self.viewer.classList.toggle("no-gl", !self.cloud || !self.cloud.ok);
      if (self.cloud && !self.cloud.ok) self.cloud = null;
      // time axis
      while (self.marks.firstChild) self.marks.removeChild(self.marks.firstChild);
      (clip.marks || []).forEach(function (m) {
        var x = clamp((m.t - clip.a) / Math.max(1e-6, clip.b - clip.a), 0, 1) * 100, n = el("i", "m-" + m.type);
        n.style.left = x + "%";
        if (m.to != null) n.style.width = (clamp((m.to - clip.a) / Math.max(1e-6, clip.b - clip.a), 0, 1) * 100 - x) + "%";
        self.marks.appendChild(n);
      });
      self.t0Label.textContent = sec(clip.a * S.spf) + " s"; self.t1Label.textContent = sec(clip.b * S.spf) + " s";
      self.track.setAttribute("aria-valuemin", sec(clip.a * S.spf)); self.track.setAttribute("aria-valuemax", sec(clip.b * S.spf));
      self.render(FREEZE !== null ? FREEZE : REDUCE ? clip.b + self.tail() : clip.a);
      self.root.classList.toggle("still", REDUCE || FREEZE !== null);
      self.sync();
      if (done) done(S);
    });
  };

  /* ================================================================ CASES */
  var CASES = json("cases-data"), box = $("#cases");
  if (CASES && CASES.length && box) (function () {
    box.hidden = false;
    var tabs = $(".case-tabs", box), panel = $(".case-panel", box), cur = null, blocks = [];
    var player = new Player($(".case-stage", box), function (t) { blocks.forEach(function (b) { b.update(t); }); });

    // one question: bubble, response-probability chart (when the model waited), answers
    function qaBlock(qa, c) {
      var wrap = el("div", "qa"), waited = qa.probs && qa.probs.length > 1;
      var q = el("p", "qa-q"); q.appendChild(el("span", "qa-when", "Asked at " + qa.tq + " s")); q.appendChild(doc.createTextNode(qa.q));
      wrap.appendChild(q);
      var line = null, dots = [], W = 420, H = 118, L = 34, R = 14, T = 12, B = 26, x0, x1, X, Y;
      if (waited) {
        x0 = qa.tq; x1 = Math.max(qa.ta, qa.base && qa.base.t != null ? qa.base.t : 0);
        X = function (t) { return L + (t - x0) / Math.max(1, x1 - x0) * (W - L - R); }; Y = function (p) { return T + (1 - p) * (H - T - B); };
        var fig = el("figure", "qa-chart"), s = svg("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": "Probability of responding, per second, from the question to the answer" });
        s.appendChild(svg("line", { "class": "ax", x1: L, y1: Y(0), x2: W - R, y2: Y(0) }));
        s.appendChild(svg("line", { "class": "ax", x1: L, y1: Y(1), x2: L, y2: Y(0) }));
        [[0, "0"], [1, "1"]].forEach(function (v) { var tx = svg("text", { x: L - 8, y: Y(v[0]) + 4, "text-anchor": "end" }); tx.textContent = v[1]; s.appendChild(tx); });
        var yl = svg("text", { "class": "yl", x: -(T + (H - T - B) / 2), y: 10, transform: "rotate(-90)", "text-anchor": "middle" }); yl.textContent = "p(respond)"; s.appendChild(yl);
        [[qa.tq, "asked"], [qa.ta, "answered"]].forEach(function (v, i) {
          var tx = svg("text", { x: X(v[0]), y: H - 6, "text-anchor": i ? "end" : "start" }); tx.textContent = v[0] + " s"; s.appendChild(tx);
        });
        if (qa.base && qa.base.t != null && qa.base.t !== qa.ta) {
          var g = svg("g", { "class": "base-mark" });
          g.appendChild(svg("line", { x1: X(qa.base.t), y1: Y(0), x2: X(qa.base.t), y2: Y(0.62), "stroke-dasharray": "3 3" }));
          g.appendChild(svg("rect", { x: X(qa.base.t) - 5, y: Y(0) - 5, width: 10, height: 10, transform: "rotate(45 " + X(qa.base.t) + " " + Y(0) + ")" }));
          var bt = svg("text", { x: X(qa.base.t), y: Y(0.62) - 7, "text-anchor": qa.base.t > (x0 + x1) / 2 ? "end" : "start" }); bt.textContent = qa.base.name + ", " + qa.base.t + " s"; g.appendChild(bt);
          s.appendChild(g); wrap.baseMark = g;
        }
        line = svg("path", { "class": "pline", d: "" }); s.appendChild(line);
        qa.probs.forEach(function (p) { var d = svg("circle", { "class": "pdot", cx: X(p[0]), cy: Y(p[1]), r: 3 }); s.appendChild(d); dots.push(d); });
        fig.appendChild(s); wrap.appendChild(fig);
      }
      var rows = el("div", "qa-rows");
      function row(cls, who, when, text, ok, why) {
        var r = el("p", "qa-a " + cls), h = el("span", "who"); h.appendChild(doc.createTextNode(who)); if (when != null) h.appendChild(el("i", "", when + " s"));
        r.appendChild(h); r.appendChild(el("span", "say", text));
        if (ok != null) r.appendChild(el("span", "verdict " + (ok ? "ok" : "no"), ok ? "✓" : "✗" + (why ? " " + why : "")));
        rows.appendChild(r); return r;
      }
      var ours = row("ours", "Uspace", qa.ta, qa.ours, qa.ok == null ? null : !!qa.ok);
      var base = qa.base ? row("base", qa.base.name, qa.base.t, qa.base.a, !!qa.base.ok, qa.base.why) : null;
      var ref = qa.gt ? row("ref", qa.gtLabel || "Ground truth", null, qa.gt) : null;
      wrap.appendChild(rows);
      return {
        el: wrap,
        update: function (t) {
          var asked = t >= qa.tq - 0.02, answered = t >= qa.ta + 0.55; // the answer lands with the frame's depth sweep
          wrap.classList.toggle("pending", !asked); wrap.classList.toggle("answered", answered);
          ours.classList.toggle("on", answered); if (ref) ref.classList.toggle("on", answered);
          if (base) base.classList.toggle("on", t >= (qa.base.t == null ? qa.ta : qa.base.t) + 0.55);
          if (wrap.baseMark) wrap.baseMark.classList.toggle("on", t >= qa.base.t);
          if (line) {
            var d = "", last = null;
            qa.probs.forEach(function (p, i) {
              var on = t >= p[0]; dots[i].classList.toggle("on", on);
              if (on) { d += (d ? " L" : "M") + X(p[0]).toFixed(1) + "," + Y(p[1]).toFixed(1); last = p; }
              else if (last && t > last[0]) { var s2 = (t - last[0]) / (p[0] - last[0]); d += " L" + X(last[0] + (p[0] - last[0]) * s2).toFixed(1) + "," + Y(last[1] + (p[1] - last[1]) * s2).toFixed(1); last = null; }
            });
            line.setAttribute("d", d);
          }
        }
      };
    }

    // where the answer puts the object: a pin at the stated distance and clock direction from the camera that answered,
    // and a hollow one at the reference distance and bearing
    function pinDraw(c, S) {
      var m = c.mark, cam = S.cloud.cams[m.at].c2w, floor = S.floor == null ? 0 : S.floor;
      var C = [cam[3], cam[7], cam[11]], f = [cam[2], 0, cam[10]], r = [cam[0], 0, cam[8]];
      var nf = Math.hypot(f[0], f[2]) || 1, nr = Math.hypot(r[0], r[2]) || 1; f = [f[0] / nf, 0, f[2] / nf]; r = [r[0] / nr, 0, r[2] / nr];
      function spot(d, deg) { var a = deg * Math.PI / 180; return [C[0] + d * (Math.cos(a) * f[0] + Math.sin(a) * r[0]), floor, C[2] + d * (Math.cos(a) * f[2] + Math.sin(a) * r[2])]; }
      var P = spot(m.d, m.clock * 30), G = m.refd != null ? spot(m.refd, m.refaz) : null, base = [C[0], floor, C[2]];
      return function (ctx, api) {
        if (api.t < m.at + 0.55) return;
        var k = clamp((api.t - m.at - 0.55) / 0.5, 0, 1);
        function ring(p, rad, solid, col) {
          ctx.beginPath();
          for (var i = 0; i <= 28; i++) { var a = i / 28 * Math.PI * 2, q = api.project([p[0] + Math.cos(a) * rad, p[1], p[2] + Math.sin(a) * rad]); if (!q) return; if (i) ctx.lineTo(q[0], q[1]); else ctx.moveTo(q[0], q[1]); }
          ctx.closePath(); ctx.lineWidth = 2; ctx.strokeStyle = col;
          if (solid) { ctx.globalAlpha = 0.28 * k; ctx.fillStyle = col; ctx.fill(); }
          ctx.globalAlpha = k; ctx.stroke(); ctx.globalAlpha = 1;
        }
        function chip(p, text, fill, ink) {
          var q = api.project([p[0], p[1] + 1.05, p[2]]), b = api.project(p); if (!q || !b) return;
          ctx.globalAlpha = k; ctx.beginPath(); ctx.moveTo(b[0], b[1]); ctx.lineTo(q[0], q[1]); ctx.lineWidth = 2; ctx.strokeStyle = fill; ctx.stroke();
          ctx.font = "700 12px Manrope, 'Helvetica Neue', system-ui, sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
          var w = ctx.measureText(text).width + 14, x = q[0] - w / 2, y = q[1] - 22;
          ctx.beginPath(); ctx.moveTo(x + 7, y); ctx.arcTo(x + w, y, x + w, y + 22, 7); ctx.arcTo(x + w, y + 22, x, y + 22, 7); ctx.arcTo(x, y + 22, x, y, 7); ctx.arcTo(x, y, x + w, y, 7); ctx.closePath();
          ctx.fillStyle = fill; ctx.fill(); ctx.fillStyle = ink; ctx.fillText(text, q[0], y + 11.5); ctx.globalAlpha = 1;
        }
        var a = api.project(base), b = api.project(P);
        if (a && b) { ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.setLineDash([4, 5]); ctx.lineWidth = 1.6; ctx.globalAlpha = 0.85 * k; ctx.strokeStyle = api.colors.ours; ctx.stroke(); ctx.setLineDash([]); ctx.globalAlpha = 1; }
        if (G) ring(G, 0.2, false, "#ffffff");
        ring(P, 0.2, true, api.colors.ours); chip(P, m.text, api.colors.ours, "#0b1424");
      };
    }

    function show(c) {
      if (cur === c) return;
      cur = c;
      $$("button", tabs).forEach(function (b) { b.setAttribute("aria-selected", b.getAttribute("data-case") === c.id ? "true" : "false"); });
      while (panel.firstChild) panel.removeChild(panel.firstChild);
      var head = el("p", "case-src"); head.appendChild(el("b", "", c.tab)); head.appendChild(doc.createTextNode(c.src)); panel.appendChild(head);
      blocks = c.qa.map(function (qa) { var b = qaBlock(qa, c); panel.appendChild(b.el); return b; });
      if (c.note) panel.appendChild(el("p", "case-note", c.note));
      var marks = [], keys = [];
      c.qa.forEach(function (qa) {
        marks.push({ t: qa.tq, type: "q" });
        if (qa.ta > qa.tq) marks.push({ t: qa.tq, to: qa.ta, type: "w" });
        marks.push({ t: qa.ta, type: "a" });
        if (keys.indexOf(qa.tq) < 0) keys.push(qa.tq); if (keys.indexOf(qa.ta) < 0) keys.push(qa.ta);
      });
      var clip = { a: c.a, b: c.b, speed: c.speed || 2, keys: keys, marks: marks, orbit: c.orbit, fit: c.fit, margin: c.margin }, pin = null;
      if (c.mark) clip.draw = function (ctx, api) { if (!pin && player.scene) pin = pinDraw(c, player.scene); if (pin) pin(ctx, api); };
      player.open(c.scene, clip);
    }

    CASES.forEach(function (c, i) {
      var b = el("button"); b.type = "button"; b.setAttribute("role", "tab"); b.setAttribute("data-case", c.id); b.setAttribute("aria-selected", "false");
      b.appendChild(el("span", "ct-k", pad2(i + 1))); b.appendChild(el("span", "ct-t", c.tab)); b.appendChild(el("span", "ct-s", c.title));
      b.addEventListener("click", function () { show(c); });
      tabs.appendChild(b);
    });
    // open the first case when the block comes near the viewport (its scene is 1-3 MB)
    var first = CASES.filter(function (c) { return c.id === Q.get("case"); })[0] || CASES[0];
    if ("IntersectionObserver" in window) {
      var io = new IntersectionObserver(function (es) { if (es[0].isIntersecting) { io.disconnect(); show(first); } }, { rootMargin: "600px 0px" });
      io.observe(box);
    } else show(first);
  })();

  /* ================================================================ GALLERY */
  var SCENES = json("gallery-data"), gbox = $("#gallery-box");
  if (SCENES && SCENES.length && gbox) (function () {
    gbox.hidden = false;
    var list = $(".gal-list", gbox), cur = null, player = new Player($(".case-stage", gbox));
    function show(g) {
      if (cur === g) return;
      cur = g;
      $$("button", list).forEach(function (b) { b.setAttribute("aria-pressed", b.getAttribute("data-scene") === g.scene ? "true" : "false"); });
      player.open(g.scene, { a: 0, b: null, speed: g.speed || 7, gt: true, orbit: g.orbit == null ? -0.55 : g.orbit, margin: 0.08, hold: 3.2 });
    }
    SCENES.forEach(function (g) {
      var b = el("button"), im = el("img"), t = el("span", "gl-t");
      b.type = "button"; b.setAttribute("data-scene", g.scene); b.setAttribute("aria-pressed", "false");
      im.src = "static/images/scenes/" + g.scene + "/f" + pad2(g.thumb || 0) + ".webp"; im.alt = ""; im.loading = "lazy";
      t.appendChild(el("i", "", g.src)); t.appendChild(el("b", "", g.name)); t.appendChild(el("em", "", g.facts));
      b.appendChild(im); b.appendChild(t);
      b.addEventListener("click", function () { show(g); });
      list.appendChild(b);
    });
    var first = SCENES.filter(function (g) { return g.scene === Q.get("gscene"); })[0] || SCENES[0];
    if ("IntersectionObserver" in window) {
      var io = new IntersectionObserver(function (es) { if (es[0].isIntersecting) { io.disconnect(); show(first); } }, { rootMargin: "600px 0px" });
      io.observe(gbox);
    } else show(first);
  })();

  window.UspacePlayer = { Player: Player, loadScene: loadScene, el: el, $: $, $$: $$, json: json, pad2: pad2 };
})();
