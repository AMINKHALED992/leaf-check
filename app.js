/* Leaf check: guava / fig / mango, with leaf detection, calibration and a not-sure path.
 * Pure JavaScript, no libraries. Pipeline: cap the photo at 512px, letterbox to 96x96,
 * find the leaf with a 12x12 presence grid, crop it with a margin, letterbox the crop to
 * 96x96, classify into 18 classes (17 conditions + no_leaf), temperature-scale, and only
 * answer when the model is confident enough.
 */
(function (root) {
  'use strict';

  var LETTERBOX_FILL = 120;

  function b64ToFloat32(b64) {
    var bin = atob(b64), n = bin.length, bytes = new Uint8Array(n);
    for (var i = 0; i < n; i++) bytes[i] = bin.charCodeAt(i);
    return new Float32Array(bytes.buffer, 0, n >> 2);
  }

  /* Fold batch-norm into the preceding conv so the runtime is conv+bias+relu. */
  function foldConv(l) {
    var W = b64ToFloat32(l.w), out = l.out, inC = W.length / (out * l.k * l.k);
    var B = l.b ? b64ToFloat32(l.b) : new Float32Array(out);
    var bn = l.bn;
    if (bn) {
      var mean = b64ToFloat32(bn.mean), varr = b64ToFloat32(bn.var);
      var gamma = b64ToFloat32(bn.gamma), beta = b64ToFloat32(bn.beta), eps = bn.eps || 1e-5;
      var per = inC * l.k * l.k;
      for (var o = 0; o < out; o++) {
        var sc = gamma[o] / Math.sqrt(varr[o] + eps);
        for (var j = 0; j < per; j++) W[o * per + j] *= sc;
        B[o] = (B[o] - mean[o]) * sc + beta[o];
      }
    }
    return { W: W, B: B, inC: inC, out: out, k: l.k, stride: l.s, pad: l.p };
  }

  function createModel(json) {
    var cls = json.classifier, det = json.detector;
    return {
      json: json,
      size: json.image_size,
      grid: json.grid,
      classes: json.classes,
      mean: json.normalisation.mean,
      std: json.normalisation.std,
      tempSpecies: cls.temperature_species || 1,
      tempCond: cls.temperature_cond || 1,
      species: json.species || ['fig', 'guava', 'mango', 'no_leaf'],
      speciesIdx: (function () {
        var out = [[], [], []];
        (json.species_of || []).forEach(function (sp, i) { if (sp < 3) out[sp].push(i); });
        return out;
      })(),
      threshold: json.threshold || 0,
      noLeaf: json.no_leaf_index,
      clsConv: cls.conv.map(foldConv),
      spW: b64ToFloat32(cls.fc_species_w),
      spB: b64ToFloat32(cls.fc_species_b),
      cdW: b64ToFloat32(cls.fc_cond_w),
      cdB: b64ToFloat32(cls.fc_cond_b),
      detConv: det.conv.map(foldConv),
      detW: b64ToFloat32(det.head.w),
      detB: b64ToFloat32(det.head.b)
    };
  }

  function resizeRGBA(src, sw, sh, dw, dh) {
    var out = new Float32Array(dw * dh * 4);
    var xs = new Float64Array(dw), ys = new Float64Array(dh);
    for (var x = 0; x < dw; x++) { var sx = (x + 0.5) * sw / dw - 0.5; xs[x] = sx < 0 ? 0 : (sx > sw - 1 ? sw - 1 : sx); }
    for (var y = 0; y < dh; y++) { var sy = (y + 0.5) * sh / dh - 0.5; ys[y] = sy < 0 ? 0 : (sy > sh - 1 ? sh - 1 : sy); }
    for (var yy = 0; yy < dh; yy++) {
      var sy0 = Math.floor(ys[yy]), sy1 = Math.min(sy0 + 1, sh - 1), wy = ys[yy] - sy0;
      for (var xx = 0; xx < dw; xx++) {
        var sx0 = Math.floor(xs[xx]), sx1 = Math.min(sx0 + 1, sw - 1), wx = xs[xx] - sx0;
        var i00 = (sy0 * sw + sx0) * 4, i01 = (sy0 * sw + sx1) * 4;
        var i10 = (sy1 * sw + sx0) * 4, i11 = (sy1 * sw + sx1) * 4;
        var w00 = (1 - wy) * (1 - wx), w01 = (1 - wy) * wx, w10 = wy * (1 - wx), w11 = wy * wx;
        var o = (yy * dw + xx) * 4;
        for (var c = 0; c < 4; c++) {
          out[o + c] = src[i00 + c] * w00 + src[i01 + c] * w01 + src[i10 + c] * w10 + src[i11 + c] * w11;
        }
      }
    }
    return out;
  }

  /* Letterbox an RGBA image into size x size, then normalise to NCHW float. */
  function letterbox(model, rgba, w, h) {
    var S = model.size, s = Math.min(S / w, S / h);
    var nw = Math.max(1, Math.round(w * s)), nh = Math.max(1, Math.round(h * s));
    var ox = Math.floor((S - nw) / 2), oy = Math.floor((S - nh) / 2);
    var small = resizeRGBA(rgba, w, h, nw, nh);
    var plane = S * S, out = new Float32Array(3 * plane);
    for (var y = 0; y < S; y++) {
      for (var x = 0; x < S; x++) {
        var i = y * S + x, r = LETTERBOX_FILL, g = LETTERBOX_FILL, b = LETTERBOX_FILL;
        var sx = x - ox, sy = y - oy;
        if (sx >= 0 && sx < nw && sy >= 0 && sy < nh) {
          var j = (sy * nw + sx) * 4; r = small[j]; g = small[j + 1]; b = small[j + 2];
        }
        out[i] = (r / 255 - model.mean[0]) / model.std[0];
        out[plane + i] = (g / 255 - model.mean[1]) / model.std[1];
        out[2 * plane + i] = (b / 255 - model.mean[2]) / model.std[2];
      }
    }
    return { data: out, geo: { s: s, nw: nw, nh: nh, ox: ox, oy: oy } };
  }

  function conv2d(inp, inC, inH, inW, L, relu) {
    var K = L.k, S = L.stride, P = L.pad, outC = L.out;
    var outH = Math.floor((inH + 2 * P - K) / S) + 1;
    var outW = Math.floor((inW + 2 * P - K) / S) + 1;
    var out = new Float32Array(outC * outH * outW), W = L.W, B = L.B;
    for (var o = 0; o < outC; o++) {
      var wBase = o * inC * K * K, ob = B[o], oPlane = o * outH * outW;
      for (var y = 0; y < outH; y++) {
        for (var x = 0; x < outW; x++) {
          var sum = ob;
          for (var i = 0; i < inC; i++) {
            var iPlane = i * inH * inW, wOff = wBase + i * K * K;
            for (var ky = 0; ky < K; ky++) {
              var iy = y * S + ky - P;
              if (iy < 0 || iy >= inH) continue;
              var rowOff = iPlane + iy * inW;
              for (var kx = 0; kx < K; kx++) {
                var ix = x * S + kx - P;
                if (ix < 0 || ix >= inW) continue;
                sum += inp[rowOff + ix] * W[wOff + ky * K + kx];
              }
            }
          }
          out[oPlane + y * outW + x] = (relu && sum < 0) ? 0 : sum;
        }
      }
    }
    return { data: out, c: outC, h: outH, w: outW };
  }

  function gap(x) {
    var plane = x.h * x.w, pooled = new Float32Array(x.c);
    for (var c = 0; c < x.c; c++) {
      var s = 0;
      for (var j = 0; j < plane; j++) s += x.data[c * plane + j];
      pooled[c] = s / plane;
    }
    return pooled;
  }

  function detMask(model, px) {
    var S = model.size, x = { data: px, c: 3, h: S, w: S };
    for (var i = 0; i < model.detConv.length; i++) x = conv2d(x.data, x.c, x.h, x.w, model.detConv[i], true);
    var G = model.grid, out = new Float32Array(G * G), head = model.detW;
    for (var gy = 0; gy < G; gy++) {
      for (var gx = 0; gx < G; gx++) {
        var sum = model.detB[0];
        for (var c = 0; c < x.c; c++) sum += x.data[c * G * G + gy * G + gx] * head[c];
        out[gy * G + gx] = 1 / (1 + Math.exp(-sum));
      }
    }
    return out;
  }

  /* Bounding box of the strongest connected leaf region: a stray cell in a corner
     cannot stretch the crop the way a plain min/max over every hot cell would. */
  function bboxGrid(mask, grid, size, thr, margin) {
    var seen = new Uint8Array(grid * grid), best = null, bestScore = -1;
    for (var sy = 0; sy < grid; sy++) for (var sx = 0; sx < grid; sx++) {
      var start = sy * grid + sx;
      if (seen[start] || mask[start] <= thr) continue;
      var stack = [start], cells = [], score = 0;
      seen[start] = 1;
      while (stack.length) {
        var cur = stack.pop(), cy = (cur / grid) | 0, cx = cur % grid;
        cells.push(cur); score += mask[cur];
        var nb = [[cy-1,cx],[cy+1,cx],[cy,cx-1],[cy,cx+1]];
        for (var n = 0; n < 4; n++) {
          var ny = nb[n][0], nx = nb[n][1];
          if (ny < 0 || ny >= grid || nx < 0 || nx >= grid) continue;
          var j = ny * grid + nx;
          if (!seen[j] && mask[j] > thr) { seen[j] = 1; stack.push(j); }
        }
      }
      if (score > bestScore) { bestScore = score; best = cells; }
    }
    if (!best) return null;
    var r0 = grid, c0 = grid, r1 = -1, c1 = -1;
    for (var i = 0; i < best.length; i++) {
      var y = (best[i] / grid) | 0, x = best[i] % grid;
      if (y < r0) r0 = y; if (y > r1) r1 = y;
      if (x < c0) c0 = x; if (x > c1) c1 = x;
    }
    var cell = size / grid;
    var x0 = c0 * cell, y0 = r0 * cell, x1 = (c1 + 1) * cell, y1 = (r1 + 1) * cell;
    var mx = (x1 - x0) * margin, my = (y1 - y0) * margin;
    return [Math.max(0, x0 - mx), Math.max(0, y0 - my), Math.min(size, x1 + mx), Math.min(size, y1 + my)];
  }

  function softmaxWithT(logits, T) {
    var max = -Infinity, i, n = logits.length;
    for (i = 0; i < n; i++) if (logits[i] / T > max) max = logits[i] / T;
    var exps = new Float32Array(n), sum = 0;
    for (i = 0; i < n; i++) { exps[i] = Math.exp(logits[i] / T - max); sum += exps[i]; }
    for (i = 0; i < n; i++) exps[i] /= sum;
    return exps;
  }

  function features(model, px) {
    var S = model.size, x = { data: px, c: 3, h: S, w: S };
    for (var i = 0; i < model.clsConv.length; i++) x = conv2d(x.data, x.c, x.h, x.w, model.clsConv[i], true);
    return gap(x);
  }

  function linear(w, b, v) {
    var out = new Float32Array(b.length);
    for (var o = 0; o < b.length; o++) {
      var acc = b[o];
      for (var k = 0; k < v.length; k++) acc += v[k] * w[o * v.length + k];
      out[o] = acc;
    }
    return out;
  }

  /* Species first, then the condition scored only inside that species. */
  function classify(model, px) {
    var v = features(model, px);
    var ps = softmaxWithT(linear(model.spW, model.spB, v), model.tempSpecies);
    var pc = softmaxWithT(linear(model.cdW, model.cdB, v), model.tempCond);
    var joint = new Float32Array(17), s, k, idx, sum;
    for (s = 0; s < 3; s++) {
      idx = model.speciesIdx[s];
      sum = 0;
      for (k = 0; k < idx.length; k++) sum += pc[idx[k]];
      for (k = 0; k < idx.length; k++) joint[idx[k]] = ps[s] * pc[idx[k]] / (sum || 1);
    }
    return { joint: joint, speciesProb: ps };
  }

  /* Full pipeline on an RGBA buffer. Returns the decision plus what it looked at. */
  function predictRGBA(model, rgba, w, h) {
    var lb = letterbox(model, rgba, w, h);
    var mask = detMask(model, lb.data);
    var bb = bboxGrid(mask, model.grid, model.size, 0.5, 0.20);
    var res = { mask: mask, bbox96: bb, geo: lb.geo, size: model.size };
    if (!bb) { res.kind = 'no_leaf'; return res; }
    var g = lb.geo;
    var x0 = Math.max(0, Math.round((bb[0] - g.ox) / g.s)), y0 = Math.max(0, Math.round((bb[1] - g.oy) / g.s));
    var x1 = Math.min(w, Math.round((bb[2] - g.ox) / g.s)), y1 = Math.min(h, Math.round((bb[3] - g.oy) / g.s));
    if (x1 - x0 < 8 || y1 - y0 < 8) { res.kind = 'no_leaf'; return res; }
    res.cropRect = [x0, y0, x1, y1];
    var crop = new Uint8ClampedArray((x1 - x0) * (y1 - y0) * 4);
    for (var y = y0; y < y1; y++) {
      var src = (y * w + x0) * 4;
      crop.set(rgba.subarray(src, src + (x1 - x0) * 4), (y - y0) * (x1 - x0) * 4);
    }
    var cw = x1 - x0, ch = y1 - y0;
    res.cropW = cw; res.cropH = ch; res.cropRGBA = crop;
    var clb = letterbox(model, crop, cw, ch);
    res.cropPx = clb.data;
    var heads = classify(model, clb.data);
    var probs = heads.joint, ps = heads.speciesProb;
    var order = Array.prototype.slice.call(probs).map(function (p, i) { return { index: i, prob: p, label: model.classes[i] }; })
      .sort(function (a, b) { return b.prob - a.prob; });
    var spBest = 0;
    for (var si = 1; si < 4; si++) if (ps[si] > ps[spBest]) spBest = si;
    res.probs = probs; res.top3 = order.slice(0, 3); res.top = order[0];
    res.speciesIndex = spBest; res.speciesProb = ps[spBest]; res.noLeafProb = ps[3];
    res.species = order[0].label.split('_')[0];
    res.condition = order[0].label.split('_').slice(1).join('_');
    res.confidence = order[0].prob;
    if (spBest === 3) res.kind = 'no_leaf';
    else res.kind = order[0].prob < model.threshold ? 'unsure' : 'answer';
    return res;
  }

  var api = { createModel: createModel, letterbox: letterbox, resizeRGBA: resizeRGBA,
              detMask: detMask, bboxGrid: bboxGrid, classify: classify, features: features,
              softmaxWithT: softmaxWithT, predictRGBA: predictRGBA };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  root.LeafNet = api;

  /* ---------------- UI (browser only) ---------------- */
  if (typeof document === 'undefined') return;

  var AR = {
    guava: 'جوافة', fig: 'تين', mango: 'مانجو',
    anthracnose: 'الأنثراكنوز', caterpillar_damage: 'ضرر اليرقات', healthy: 'سليمة',
    red_rust: 'الصدأ الأحمر', spiraling_whitefly: 'الذبابة البيضاء الحلزونية',
    bacterial_canker: 'التقرح البكتيري', cutting_weevil: 'سوس القطع', die_back: 'الموت الرجعي',
    gall_midge: 'ذبابة الأورام', powdery_mildew: 'البياض الدقيقي', sooty_mould: 'العفن الأسود',
    mosaic: 'الفسيفساء', cercospora_leaf_spot: 'تبقع سيركوسبورا', no_leaf: 'لا توجد ورقة'
  };
  function pretty(s) { return String(s).replace(/_/g, ' ').replace(/\b\w/g, function (c) { return c.toUpperCase(); }); }

  var model = null, statusEl, resultEl, canvas, ctx, previewWrap, work, wctx, cropCanvas, cctx;

  function setStatus(msg, isError) {
    if (!statusEl) return;
    statusEl.textContent = msg;
    statusEl.className = 'status' + (isError ? ' error' : '');
  }

  function loadModel() {
    return fetch('model.json').then(function (r) { return r.json(); }).then(function (json) {
      model = createModel(json);
      setStatus('Model ready: ' + model.classes.length + ' classes, ' + json.param_count + ' weights, ' +
                Math.round(json.file_kb || JSON.stringify(json).length / 1024) + ' KB.', false);
    });
  }

  var MAX_SIDE = 512;

  function readImage(file) {
    return new Promise(function (resolve, reject) {
      var img = new Image(), url = URL.createObjectURL(file);
      img.onload = function () {
        var sc = Math.min(1, MAX_SIDE / Math.max(img.width, img.height));
        work.width = Math.max(1, Math.round(img.width * sc));
        work.height = Math.max(1, Math.round(img.height * sc));
        wctx.fillStyle = '#ffffff';
        wctx.fillRect(0, 0, work.width, work.height);
        wctx.drawImage(img, 0, 0, work.width, work.height);
        canvas.width = work.width; canvas.height = work.height;
        ctx.drawImage(work, 0, 0);
        URL.revokeObjectURL(url);
        resolve();
      };
      img.onerror = function () { reject(new Error('Could not read that image.')); };
      img.src = url;
    });
  }

  function handleFile(file) {
    if (!file) return;
    if (!model) { setStatus('Model is still loading, try again in a moment.', true); return; }
    previewWrap.classList.add('has-image');
    setStatus('Reading ' + file.name + ' ...');
    readImage(file).then(function () {
      var t0 = performance.now();
      var data = wctx.getImageData(0, 0, work.width, work.height);
      var res = predictRGBA(model, data.data, work.width, work.height);
      var ms = Math.round(performance.now() - t0);
      render(res);
      setStatus('Done in ' + ms + ' ms on this device.');
    }).catch(function (e) { setStatus(e.message, true); });
  }

  function drawBox(res) {
    ctx.drawImage(work, 0, 0);
    if (!res.bbox96) return;
    var g = res.geo;
    var x0 = (res.bbox96[0] - g.ox) / g.s, y0 = (res.bbox96[1] - g.oy) / g.s;
    var x1 = (res.bbox96[2] - g.ox) / g.s, y1 = (res.bbox96[3] - g.oy) / g.s;
    ctx.save();
    ctx.strokeStyle = res.kind === 'answer' ? '#1f6b45' : '#a33a2b';
    ctx.lineWidth = Math.max(2, Math.round(canvas.width / 120));
    ctx.setLineDash([8, 6]);
    ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
    ctx.restore();
  }

  function showCrop(res) {
    if (!res.cropRGBA) { cropCanvas.classList.add('hidden'); return; }
    cropCanvas.classList.remove('hidden');
    var img = new ImageData(new Uint8ClampedArray(res.cropRGBA), res.cropW, res.cropH);
    var tmp = document.createElement('canvas');
    tmp.width = res.cropW; tmp.height = res.cropH;
    tmp.getContext('2d').putImageData(img, 0, 0);
    var side = Math.max(res.cropW, res.cropH);
    cropCanvas.width = 96; cropCanvas.height = 96;
    cctx.fillStyle = '#787878'; cctx.fillRect(0, 0, 96, 96);
    var sc = 96 / side;
    cctx.drawImage(tmp, (96 - res.cropW * sc) / 2, (96 - res.cropH * sc) / 2, res.cropW * sc, res.cropH * sc);
  }

  function render(res) {
    drawBox(res);
    showCrop(res);
    var top = document.getElementById('top');
    var bars = document.getElementById('bars');
    bars.innerHTML = '';
    var speciesEl = document.getElementById('species'), speciesAr = document.getElementById('species-ar');
    var condEl = document.getElementById('condition'), condAr = document.getElementById('condition-ar');
    var confEl = document.getElementById('confidence'), note = document.getElementById('note');
    note.textContent = '';

    if (res.kind === 'no_leaf') {
      top.className = 'card bad';
      speciesEl.textContent = 'No leaf found';
      speciesAr.textContent = 'لم أجد ورقة في الصورة';
      condEl.textContent = 'Not sure';
      condAr.textContent = 'مش متأكد';
      confEl.textContent = '-';
      note.textContent = 'The page looks for a leaf-shaped area and found none. Get closer, fill more of the frame with one leaf, and avoid deep shadow.';
    } else if (res.kind === 'unsure') {
      top.className = 'card bad';
      var offList = res.top && res.top.label === 'no_leaf';
      speciesEl.textContent = 'Not sure';
      speciesAr.textContent = 'مش متأكد';
      condEl.textContent = 'Best guess: ' + pretty(res.species) + ' / ' + pretty(res.condition);
      condAr.textContent = AR[res.condition] || res.condition;
      confEl.textContent = (res.confidence * 100).toFixed(1) + '%';
      note.textContent = offList
        ? 'A leaf was found, but it does not look like a guava, fig or mango leaf to this model. Its three datasets only cover those trees, so a leaf from another tree will usually land here.'
        : 'The leaf was found, but the model is not confident enough to name it. A closer, sharper photo of one leaf in daylight gives it a better chance.';
    } else {
      var healthy = res.condition === 'healthy';
      top.className = 'card ' + (healthy ? 'ok' : 'bad');
      speciesEl.textContent = pretty(res.species) + ' leaf';
      speciesAr.textContent = 'ورقة ' + (AR[res.species] || res.species);
      condEl.textContent = pretty(res.condition);
      condAr.textContent = AR[res.condition] || res.condition;
      confEl.textContent = (res.confidence * 100).toFixed(1) + '%';
    }

    res.top3.forEach(function (item, i) {
      var parts = item.label.split('_');
      var row = document.createElement('div');
      row.className = 'bar-row';
      var name = document.createElement('div');
      name.className = 'bar-name';
      name.innerHTML = '<span>' + pretty(parts[0]) + ' · ' + pretty(parts.slice(1).join('_')) + '</span>' +
        '<span class="pct">' + (item.prob * 100).toFixed(1) + '%</span>';
      var track = document.createElement('div');
      track.className = 'bar-track';
      var fill = document.createElement('div');
      fill.className = 'bar-fill' + (i === 0 ? ' first' : '');
      fill.style.width = Math.max(1.5, item.prob * 100) + '%';
      track.appendChild(fill); row.appendChild(name); row.appendChild(track); bars.appendChild(row);
    });
    resultEl.classList.remove('hidden');
  }

  function init() {
    statusEl = document.getElementById('status');
    resultEl = document.getElementById('result');
    canvas = document.getElementById('preview');
    ctx = canvas.getContext('2d', { willReadFrequently: true });
    previewWrap = document.getElementById('preview-wrap');
    cropCanvas = document.getElementById('crop');
    cctx = cropCanvas.getContext('2d');
    work = document.createElement('canvas');
    wctx = work.getContext('2d', { willReadFrequently: true });
    var cam = document.getElementById('camera'), gal = document.getElementById('gallery');
    cam.addEventListener('change', function (e) { handleFile(e.target.files[0]); });
    gal.addEventListener('change', function (e) { handleFile(e.target.files[0]); });
    ['dragenter', 'dragover'].forEach(function (ev) {
      document.body.addEventListener(ev, function (e) { e.preventDefault(); document.body.classList.add('dragging'); });
    });
    ['dragleave', 'drop'].forEach(function (ev) {
      document.body.addEventListener(ev, function (e) { e.preventDefault(); document.body.classList.remove('dragging'); });
    });
    document.body.addEventListener('drop', function (e) {
      if (e.dataTransfer.files && e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]);
    });
    loadModel().catch(function (e) { setStatus('Could not load model.json: ' + e.message, true); });
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})(typeof globalThis !== 'undefined' ? globalThis : this);
