/* Uspace project page: streaming point cloud for the stage section.
   WebGL draws the reconstruction (points of frame k appear at stream time k, released left to right in step with
   that frame's depth sweep, flashing orange before settling to their colour); a 2D canvas on top draws the
   predicted camera path and the current camera frustum from the model's poses. Data: static/data/stream_cloud.js.
   No dependencies. API: UspaceCloud.create({gl, ov, bg, data, ...}) -> {setTime(t), setOrbit(rad), resize(), destroy(), ok}.
   Optional per-instance settings (used by static/js/cases.js, which runs several clouds on one page):
     keys      frames that get a small frustum and a time chip (default data.keys)
     t0        stream time of frame 0 for those chips (default data.t0);  label(k) -> chip text
     fitTo     frame the view on the points and cameras up to this frame only
     gt        true camera centres, one per frame: drawn as a thin dashed path up to the current time
     draw      function (ctx, api) called after the overlay, api = {t, project, cams, pos, w, h, colors}
     margin    free border around the framed cloud, as a fraction of the view (default 0.03)
     path      width of the camera path in px (default 4) */
(function () {
  "use strict";

  // ---- tiny linear algebra (column-major 4x4) ----
  function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
  function add(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
  function scale(a, s) { return [a[0] * s, a[1] * s, a[2] * s]; }
  function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
  function norm(a) { var l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; }
  function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
  function lookAt(eye, target) {
    var f = norm(sub(target, eye)), r = norm(cross(f, [0, 1, 0])), u = cross(r, f);
    return [r[0], u[0], -f[0], 0, r[1], u[1], -f[1], 0, r[2], u[2], -f[2], 0, -dot(r, eye), -dot(u, eye), dot(f, eye), 1];
  }
  function perspective(tanHalf, aspect, n, f) {
    var y = 1 / tanHalf, x = y / aspect;
    return [x, 0, 0, 0, 0, y, 0, 0, 0, 0, (f + n) / (n - f), -1, 0, 0, 2 * f * n / (n - f), 0];
  }
  function mul(a, b) {
    var o = new Array(16);
    for (var c = 0; c < 4; c++) for (var r = 0; r < 4; r++) {
      o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
    }
    return o;
  }
  function catmull(p0, p1, p2, p3, s) {
    var s2 = s * s, s3 = s2 * s, o = [0, 0, 0];
    for (var i = 0; i < 3; i++) {
      o[i] = 0.5 * (2 * p1[i] + (-p0[i] + p2[i]) * s + (2 * p0[i] - 5 * p1[i] + 4 * p2[i] - p3[i]) * s2 + (-p0[i] + 3 * p1[i] - 3 * p2[i] + p3[i]) * s3);
    }
    return o;
  }
  function smooth(x) { x = Math.min(1, Math.max(0, x)); return x * x * (3 - 2 * x); }

  var VS = [
    "precision highp float;",
    "attribute vec3 aPos; attribute vec3 aCol; attribute float aMeta;",
    "uniform mat4 uMVP; uniform vec3 uMin; uniform vec3 uRange;",
    "uniform float uT; uniform float uSize; uniform vec3 uGlow; uniform float uC;",
    "varying vec3 vCol;",
    "void main() {",
    "  float fr = floor(aMeta / uC + 0.001);",
    "  float cl = aMeta - fr * uC;",
    // released while the depth sweep crosses this point's image column (sweep: k+0.05 .. k+0.60)
    "  float t0 = fr + 0.05 + 0.55 * (cl + 0.5) / uC;",
    "  float age = uT - t0;",
    "  if (age < 0.0) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); gl_PointSize = 0.0; return; }",
    "  vec4 c = uMVP * vec4(uMin + aPos * uRange, 1.0);",
    "  gl_Position = c;",
    "  float k = clamp(age / 0.25, 0.0, 1.0);",
    "  float glow = 1.0 - clamp(age / 1.1, 0.0, 1.0);",
    "  vCol = mix(aCol, uGlow, glow * glow * 0.9);",
    "  gl_PointSize = clamp(uSize / c.w, 1.0, 14.0) * (0.35 + 0.65 * k) * (1.0 + 0.5 * glow);",
    "}"
  ].join("\n");
  var FS = [
    "precision mediump float;",
    "varying vec3 vCol;",
    "void main() {",
    "  vec2 d = gl_PointCoord - 0.5;",
    "  if (dot(d, d) > 0.25) discard;",
    "  gl_FragColor = vec4(vCol, 1.0);",
    "}"
  ].join("\n");

  function shader(gl, type, src) {
    var s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  }
  function hexToRgb(h) {
    h = (h || "").trim().replace("#", "");
    if (h.length === 3) h = h.replace(/(.)/g, "$1$1");
    var n = parseInt(h, 16);
    return isNaN(n) ? [1, 0.41, 0] : [(n >> 16 & 255) / 255, (n >> 8 & 255) / 255, (n & 255) / 255];
  }

  function create(o) {
    var data = o.data, glc = o.gl, ov = o.ov, bgc = o.bg || null, padTop = o.padTop || function () { return 0; };
    var gl = glc.getContext("webgl", { antialias: false, alpha: true, premultipliedAlpha: true }) ||
             glc.getContext("experimental-webgl");
    if (!gl || !data) return { ok: false };

    var prog = gl.createProgram();
    gl.attachShader(prog, shader(gl, gl.VERTEX_SHADER, VS));
    gl.attachShader(prog, shader(gl, gl.FRAGMENT_SHADER, FS));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) return { ok: false };
    gl.useProgram(prog);

    var bin = atob(data.b64), bytes = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    var buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, bytes, gl.STATIC_DRAW);
    var S = data.stride;
    var aPos = gl.getAttribLocation(prog, "aPos"), aCol = gl.getAttribLocation(prog, "aCol"), aMeta = gl.getAttribLocation(prog, "aMeta");
    gl.enableVertexAttribArray(aPos); gl.vertexAttribPointer(aPos, 3, gl.UNSIGNED_SHORT, true, S, 0);
    gl.enableVertexAttribArray(aCol); gl.vertexAttribPointer(aCol, 3, gl.UNSIGNED_BYTE, true, S, 6);
    gl.enableVertexAttribArray(aMeta); gl.vertexAttribPointer(aMeta, 1, gl.UNSIGNED_BYTE, false, S, 9);
    var U = {};
    ["uMVP", "uMin", "uRange", "uT", "uSize", "uGlow", "uC"].forEach(function (n) { U[n] = gl.getUniformLocation(prog, n); });
    gl.uniform1f(U.uC, data.cols || 16); // image-column bins per frame in the meta byte
    gl.uniform3fv(U.uMin, data.min); gl.uniform3fv(U.uRange, data.range);
    gl.enable(gl.DEPTH_TEST);
    gl.clearColor(0, 0, 0, 0);

    // cameras: centre C and rotation R (camera -> world, OpenCV axes) per frame
    var cams = data.cams.map(function (c) {
      var m = c.c2w;
      return { C: [m[3], m[7], m[11]], R: [[m[0], m[1], m[2]], [m[4], m[5], m[6]], [m[8], m[9], m[10]]], fx: c.fx, fy: c.fy, W: c.W, H: c.H };
    });
    var N = cams.length;
    var view = data.view, target = view.target, off = sub(view.eye, target);
    var R0 = Math.hypot(off[0], off[1], off[2]), AZ0 = Math.atan2(off[0], off[2]), EL0 = Math.asin(off[1] / R0);
    var tanBase = Math.tan(view.fov * Math.PI / 360);

    var st = { t: -1, orbit: 0, dragAz: 0, dragEl: 0, w: 0, h: 0, dpr: 1, mvp: null, fitS: 0 };

    // framing: a robust sample of the final cloud (points are stored shuffled) plus the camera centres
    var fitPts = (function () {
      var n = Math.min(4000, data.n), P = [], dv = new DataView(bytes.buffer), ax = [[], [], []];
      for (var i = 0; i < n; i++) {
        var p = [0, 1, 2].map(function (a) { return data.min[a] + dv.getUint16(i * S + a * 2, true) / 65535 * data.range[a]; });
        P.push(p); ax[0].push(p[0]); ax[1].push(p[1]); ax[2].push(p[2]);
      }
      var upTo = o.fitTo == null ? 1e9 : o.fitTo, cols = data.cols || 16, tail = o.fitTo == null ? 0.025 : 0.012;
      if (o.fitTo != null) { // a window of the stream: frame the points and cameras up to that frame only
        var sub = P.filter(function (p, i) { return Math.floor(bytes[i * S + 9] / cols) <= upTo; });
        if (sub.length >= 60) { P = sub; ax = [[], [], []]; P.forEach(function (p) { ax[0].push(p[0]); ax[1].push(p[1]); ax[2].push(p[2]); }); }
      }
      var m = P.length;
      var lo = ax.map(function (v) { v.sort(function (a, b) { return a - b; }); return v[Math.floor(m * tail)]; });
      var hi = ax.map(function (v) { return v[Math.floor(m * (1 - tail))]; });
      return P.filter(function (p) { return p[0] >= lo[0] && p[0] <= hi[0] && p[1] >= lo[1] && p[1] <= hi[1] && p[2] >= lo[2] && p[2] <= hi[2]; })
        .concat(cams.filter(function (c, k) { return k <= upTo; }).map(function (c) { return c.C; }));
    })();
    var colors = { glow: [0.56, 0.70, 0.92], ours: "#8fb3ea", chip: "#ffffff", chipInk: "#15202b" };
    function readColors() {
      var cs = getComputedStyle(glc); // the stage redefines the colour tokens on .opening
      var ours = cs.getPropertyValue("--ours").trim() || "#8fb3ea";
      colors.ours = ours; colors.glow = hexToRgb(ours);
      colors.chip = cs.getPropertyValue("--plate").trim() || "#ffffff";
      colors.chipInk = "#15202b";
      colors.ink = cs.getPropertyValue("--ink").trim() || "#15202b";
      colors.paper = cs.getPropertyValue("--paper").trim() || "#f3f5f7";
    }
    readColors();
    var mq = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;
    var onScheme = function () { readColors(); request(); };
    if (mq) { if (mq.addEventListener) mq.addEventListener("change", onScheme); else if (mq.addListener) mq.addListener(onScheme); }

    function resize() {
      var r = glc.getBoundingClientRect();
      st.dpr = Math.min(window.devicePixelRatio || 1, 2);
      st.w = Math.max(1, Math.round(r.width)); st.h = Math.max(1, Math.round(r.height)); st.fitS = 0;
      st.pad = Math.min(0.6, Math.max(0, padTop() || 0)); // fraction of the height kept free at the top
      glc.width = ov.width = Math.round(st.w * st.dpr);
      glc.height = ov.height = Math.round(st.h * st.dpr);
      if (bgc) { bgc.width = glc.width; bgc.height = glc.height; }
      request();
    }

    function viewProj(az, el) {
      var eye = [target[0] + R0 * Math.cos(el) * Math.sin(az), target[1] + R0 * Math.sin(el), target[2] + R0 * Math.cos(el) * Math.cos(az)];
      return mul(perspective(tanBase, st.w / st.h, 0.05, 60), lookAt(eye, target));
    }
    function bounds(m) { // NDC bounding box of the framing sample
      var b = [1e9, 1e9, -1e9, -1e9];
      for (var i = 0; i < fitPts.length; i++) {
        var p = fitPts[i], w = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15];
        if (w <= 0.01) continue;
        var x = (m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12]) / w, y = (m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13]) / w;
        if (x < b[0]) b[0] = x; if (y < b[1]) b[1] = y; if (x > b[2]) b[2] = x; if (y > b[3]) b[3] = y;
      }
      return b;
    }
    function camera() {
      var el = Math.min(1.45, Math.max(0.12, EL0 + st.dragEl)), M = o.margin == null ? 0.03 : o.margin, pt = st.pad || 0;
      if (!st.fitS) { // one scale for the whole orbit range, so the view never "breathes"
        st.fitS = 1e9;
        [-0.35, -0.17, 0].forEach(function (o) {
          var b = bounds(viewProj(AZ0 + o, EL0));
          st.fitS = Math.min(st.fitS, (2 - 2 * M) / (b[2] - b[0]), (2 - 2 * M - 2 * pt) / (b[3] - b[1]));
        });
      }
      var pv = viewProj(AZ0 + st.orbit + st.dragAz, el), b = bounds(pv), s = st.fitS;
      var cx = (b[0] + b[2]) / 2, cy = (b[1] + b[3]) / 2;
      st.mvp = mul([s, 0, 0, 0, 0, s, 0, 0, 0, 0, 1, 0, -s * cx, -s * cy - pt, 0, 1], pv);
      st.focal = 0.5 * st.h * st.dpr / tanBase * s;
    }
    function project(p) {
      var m = st.mvp;
      var x = m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12];
      var y = m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13];
      var w = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15];
      if (w <= 0.01) return null;
      return [(x / w * 0.5 + 0.5) * st.w, (0.5 - y / w * 0.5) * st.h];
    }
    function C(i) { return cams[Math.max(0, Math.min(N - 1, i))].C; }
    function segPoint(i, s) { return catmull(C(i - 1), C(i), C(i + 1), C(i + 2), s); }

    // camera position at stream time t: frame k's camera arrives at k and glides in over 0.35 s
    function camAt(t) {
      var k = Math.min(N - 1, Math.floor(t));
      if (k <= 0) return { k: 0, s: 1, p: C(0) };
      var s = smooth((t - k) / 0.35);
      return { k: k, s: s, p: segPoint(k - 1, s) };
    }

    var ctx = ov.getContext("2d");

    // ---- backdrop (canvas under the points): a translucent 0.5 m floor grid, visible from the empty start on and
    // dimmed as the reconstruction fills in; the points occlude it.
    var bctx = bgc ? bgc.getContext("2d") : null;
    var grid = (function () {
      var ys = fitPts.map(function (p) { return p[1]; }).sort(function (a, b) { return a - b; });
      var xs = fitPts.map(function (p) { return p[0]; }), zs = fitPts.map(function (p) { return p[2]; });
      var G = 0.5, lo = function (v) { return Math.floor(Math.min.apply(null, v) / G) * G; }, hi = function (v) { return Math.ceil(Math.max.apply(null, v) / G) * G; };
      return { y: ys[Math.floor(ys.length * 0.01)], x0: lo(xs), x1: hi(xs), z0: lo(zs), z1: hi(zs), G: G };
    })();
    function line3(c, a, b) {
      var p = project(a), q = project(b);
      if (!p || !q) return null;
      c.moveTo(p[0], p[1]); c.lineTo(q[0], q[1]);
      return q;
    }
    function drawBackdrop(t) {
      if (!bctx) return;
      bctx.setTransform(st.dpr, 0, 0, st.dpr, 0, 0);
      bctx.clearRect(0, 0, st.w, st.h);
      var ink = hexToRgb(colors.ink || "#e9edf3").map(function (v) { return Math.round(v * 255); }).join(",");
      var fade = t < 0 ? 1 : 1 - 0.45 * Math.min(1, t / 6);
      var g = grid, y = g.y, x, z;
      bctx.lineWidth = 1;
      bctx.beginPath();
      for (x = g.x0; x <= g.x1 + 1e-6; x += g.G) line3(bctx, [x, y, g.z0], [x, y, g.z1]);
      for (z = g.z0; z <= g.z1 + 1e-6; z += g.G) line3(bctx, [g.x0, y, z], [g.x1, y, z]);
      bctx.strokeStyle = "rgba(" + ink + "," + (0.13 * fade).toFixed(3) + ")"; bctx.stroke();
    }
    var KEY = data.keys || [0, 3, 5, 10]; // moments of the dialogue (paper Fig. 1: t1..t4)
    var TIME0 = data.t0 == null ? 19 : data.t0; // stream time of frame 0 (paper Fig. 1: 19 s)
    if (o.keys) KEY = o.keys;
    if (o.t0 != null) TIME0 = o.t0;
    var chipLabel = o.label || function (k) { return (TIME0 + k) + " s"; };
    var GT = o.gt && o.gt.length ? o.gt : null;

    function frustum(cam, centre, d, fill, stroke, lw) {
      var corners = [[0, 0], [cam.W, 0], [cam.W, cam.H], [0, cam.H]].map(function (q) {
        var v = [(q[0] - cam.W / 2) / cam.fx * d, (q[1] - cam.H / 2) / cam.fy * d, d];
        var w = [dot(cam.R[0], v), dot(cam.R[1], v), dot(cam.R[2], v)];
        return project(add(centre, w));
      });
      var c = project(centre);
      if (!c || corners.some(function (p) { return !p; })) return;
      ctx.beginPath();
      corners.forEach(function (p, i) { if (i) ctx.lineTo(p[0], p[1]); else ctx.moveTo(p[0], p[1]); });
      ctx.closePath();
      ctx.fillStyle = fill; ctx.fill();
      corners.forEach(function (p) { ctx.moveTo(c[0], c[1]); ctx.lineTo(p[0], p[1]); });
      ctx.strokeStyle = stroke; ctx.lineWidth = lw; ctx.lineJoin = "round"; ctx.stroke();
    }

    function drawOverlay(t) {
      ctx.setTransform(st.dpr, 0, 0, st.dpr, 0, 0);
      ctx.clearRect(0, 0, st.w, st.h);
      if (t < 0) return;
      var now = camAt(t);
      // path through the cameras seen so far
      var pts = [project(C(0))];
      for (var i = 0; i < now.k; i++) {
        var last = i === now.k - 1, steps = 14;
        for (var j = 1; j <= steps; j++) {
          var s = j / steps;
          if (last && s > now.s) { pts.push(project(segPoint(i, now.s))); break; }
          pts.push(project(segPoint(i, s)));
        }
      }
      pts = pts.filter(Boolean);
      ctx.lineCap = "round"; ctx.lineJoin = "round";
      if (GT) { // the true camera path, under the predicted one
        var g = [], gk = Math.min(GT.length - 1, now.k);
        for (var q = 0; q <= gk; q++) g.push(project(GT[q]));
        if (now.k > 0 && now.k < GT.length && now.s < 1) { g.pop(); var a0 = GT[now.k - 1], a1 = GT[now.k]; g.push(project([a0[0] + (a1[0] - a0[0]) * now.s, a0[1] + (a1[1] - a0[1]) * now.s, a0[2] + (a1[2] - a0[2]) * now.s])); }
        g = g.filter(Boolean);
        if (g.length > 1) {
          ctx.beginPath(); g.forEach(function (p, i) { if (i) ctx.lineTo(p[0], p[1]); else ctx.moveTo(p[0], p[1]); });
          ctx.setLineDash([5, 5]); ctx.globalAlpha = 0.9; ctx.strokeStyle = colors.ink || "#e9edf3"; ctx.lineWidth = 1.6; ctx.stroke(); ctx.setLineDash([]); ctx.globalAlpha = 1;
        }
      }
      if (pts.length > 1) {
        ctx.beginPath();
        pts.forEach(function (p, i) { if (i) ctx.lineTo(p[0], p[1]); else ctx.moveTo(p[0], p[1]); });
        var pw = o.path || 4;
        ctx.globalAlpha = 0.22; ctx.strokeStyle = colors.ours; ctx.lineWidth = pw * 3; ctx.stroke();
        ctx.globalAlpha = 1; ctx.lineWidth = pw; ctx.stroke();
      }
      // dialogue moments already passed: small frustum + time chip
      ctx.font = "700 12px Manrope, 'Helvetica Neue', system-ui, sans-serif";
      ctx.textAlign = "center"; ctx.textBaseline = "middle";
      var placed = [];
      KEY.forEach(function (k) {
        if (t < k + 0.35 || k === now.k) return;
        frustum(cams[k], C(k), 0.16, "rgba(255,255,255,0.55)", colors.ours, 1.5);
        var p = project(C(k)); if (!p) return;
        var label = chipLabel(k), w = ctx.measureText(label).width + 12;
        var cx = p[0] - w / 2, cy = p[1] - 30, tries = 0; // cameras that stand close together: stack their chips
        while (tries++ < 5 && placed.some(function (r) { return cx < r[0] + r[2] + 3 && cx + w + 3 > r[0] && cy < r[1] + 21 && cy + 21 > r[1]; })) cy -= 22;
        placed.push([cx, cy, w]);
        ctx.fillStyle = colors.chip; ctx.strokeStyle = colors.ours; ctx.lineWidth = 1.5;
        roundRect(cx, cy, w, 19, 6); ctx.fill(); ctx.stroke();
        ctx.fillStyle = colors.chipInk; ctx.fillText(label, p[0], cy + 9.5);
      });
      // current camera
      frustum(cams[now.k], now.p, 0.3, "rgba(255,255,255,0.6)", colors.ours, 2.5);
      var c = project(now.p);
      if (c) {
        ctx.beginPath(); ctx.arc(c[0], c[1], 6, 0, Math.PI * 2);
        ctx.fillStyle = "#fff"; ctx.fill(); ctx.lineWidth = 3; ctx.strokeStyle = colors.ours; ctx.stroke();
      }
      if (o.draw) o.draw(ctx, { t: t, project: project, cams: cams, pos: now.p, k: now.k, w: st.w, h: st.h, colors: colors });
    }
    function roundRect(x, y, w, h, r) {
      ctx.beginPath();
      ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
      ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
    }

    function render() {
      raf = 0;
      if (!st.w) return;
      camera();
      drawBackdrop(st.t);
      gl.viewport(0, 0, glc.width, glc.height);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      if (st.t >= 0) {
        gl.useProgram(prog); gl.bindBuffer(gl.ARRAY_BUFFER, buf);
        gl.uniformMatrix4fv(U.uMVP, false, new Float32Array(st.mvp));
        gl.uniform1f(U.uT, st.t);
        gl.uniform1f(U.uSize, data.voxel * 1.35 * st.focal);
        gl.uniform3fv(U.uGlow, colors.glow);
        gl.drawArrays(gl.POINTS, 0, data.n);
      }
      drawOverlay(st.t);
    }
    var raf = 0, dead = false;
    function request() { if (!raf && !dead) raf = requestAnimationFrame(render); }

    // drag to rotate (horizontal drags on touch, both axes with a mouse); vertical touch drags keep scrolling
    var drag = null;
    function down(e) {
      drag = { x: e.clientX, y: e.clientY, az: st.dragAz, el: st.dragEl, mouse: e.pointerType === "mouse" };
      try { ov.setPointerCapture(e.pointerId); } catch (err) { /* ignore */ }
    }
    function move(e) {
      if (!drag) return;
      st.dragAz = drag.az - (e.clientX - drag.x) * 0.006;
      if (drag.mouse) st.dragEl = drag.el + (e.clientY - drag.y) * 0.004;
      request();
    }
    function end() { drag = null; }
    ov.addEventListener("pointerdown", down);
    ov.addEventListener("pointermove", move);
    ov.addEventListener("pointerup", end);
    ov.addEventListener("pointercancel", end);

    var ro = window.ResizeObserver ? new ResizeObserver(resize) : null;
    if (ro) ro.observe(glc); else window.addEventListener("resize", resize);
    resize();

    // a canvas keeps its WebGL context: a later create() on the same canvases starts from clean state
    function destroy() {
      dead = true; if (raf) cancelAnimationFrame(raf); raf = 0;
      ov.removeEventListener("pointerdown", down); ov.removeEventListener("pointermove", move);
      ov.removeEventListener("pointerup", end); ov.removeEventListener("pointercancel", end);
      if (ro) ro.disconnect(); else window.removeEventListener("resize", resize);
      if (mq) { if (mq.removeEventListener) mq.removeEventListener("change", onScheme); else if (mq.removeListener) mq.removeListener(onScheme); }
      try { gl.deleteBuffer(buf); gl.deleteProgram(prog); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); } catch (e) { /* context lost */ }
      ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.clearRect(0, 0, ov.width, ov.height);
      if (bctx) { bctx.setTransform(1, 0, 0, 1, 0, 0); bctx.clearRect(0, 0, bgc.width, bgc.height); }
    }

    return {
      ok: true,
      setTime: function (t) { if (t !== st.t) { st.t = t; request(); } },
      setOrbit: function (a) { if (a !== st.orbit) { st.orbit = a; request(); } },
      resize: resize,
      renderNow: render,
      recolor: onScheme,
      destroy: destroy
    };
  }

  window.UspaceCloud = { create: create };
})();
