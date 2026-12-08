/* Leaf disease classifier: guava / fig / mango.
 * Pure JavaScript inference, no libraries. The preprocessing here is the same
 * pipeline the model was trained with: centre-square crop, bilinear resize to
 * 64x64, RGB, x/255, then (x - mean) / std per channel.
 */
(function (root) {
  'use strict';

  function b64ToFloat32(b64) {
    var bin = atob(b64), n = bin.length, bytes = new Uint8Array(n);
    for (var i = 0; i < n; i++) bytes[i] = bin.charCodeAt(i);
    return new Float32Array(bytes.buffer, 0, n >> 2);
  }

  function createModel(json) {
    var layers = json.layers.map(function (l) {
      if (l.w) return { type: l.type, in: l.in, out: l.out, k: l.k, stride: l.stride, pad: l.pad,
                        W: b64ToFloat32(l.w), B: b64ToFloat32(l.b) };
      return { type: l.type };
    });
    return {
      json: json,
      layers: layers,
      size: json.input.size,
      classes: json.classes,
      mean: json.normalisation.mean,
      std: json.normalisation.std,
      scale: json.preprocess.scale
    };
  }

  /* rgba: Uint8ClampedArray/Uint8Array length w*h*4. Returns Float32Array NCHW. */
  function preprocessRGBA(model, rgba, w, h) {
    var S = model.size;
    var side = Math.min(w, h);
    var ox = Math.floor((w - side) / 2);
    var oy = Math.floor((h - side) / 2);
    var step = side / S;
    var out = new Float32Array(3 * S * S);
    for (var y = 0; y < S; y++) {
      var sy = (y + 0.5) * step - 0.5;
      if (sy < 0) sy = 0; if (sy > side - 1) sy = side - 1;
      var y0 = Math.floor(sy), y1 = Math.min(y0 + 1, side - 1), wy = sy - y0;
      for (var x = 0; x < S; x++) {
        var sx = (x + 0.5) * step - 0.5;
        if (sx < 0) sx = 0; if (sx > side - 1) sx = side - 1;
        var x0 = Math.floor(sx), x1 = Math.min(x0 + 1, side - 1), wx = sx - x0;
        var i00 = ((oy + y0) * w + (ox + x0)) * 4;
        var i01 = ((oy + y0) * w + (ox + x1)) * 4;
        var i10 = ((oy + y1) * w + (ox + x0)) * 4;
        var i11 = ((oy + y1) * w + (ox + x1)) * 4;
        var w00 = (1 - wy) * (1 - wx), w01 = (1 - wy) * wx, w10 = wy * (1 - wx), w11 = wy * wx;
        for (var c = 0; c < 3; c++) {
          var p00 = rgba[i00 + c], p01 = rgba[i01 + c], p10 = rgba[i10 + c], p11 = rgba[i11 + c];
          /* composite over white when the pixel is not opaque */
          var a00 = rgba[i00 + 3], a01 = rgba[i01 + 3], a10 = rgba[i10 + 3], a11 = rgba[i11 + 3];
          if (a00 !== 255) p00 = p00 * a00 / 255 + 255 - a00;
          if (a01 !== 255) p01 = p01 * a01 / 255 + 255 - a01;
          if (a10 !== 255) p10 = p10 * a10 / 255 + 255 - a10;
          if (a11 !== 255) p11 = p11 * a11 / 255 + 255 - a11;
          var v = (p00 * w00 + p01 * w01 + p10 * w10 + p11 * w11) / 255;
          out[c * S * S + y * S + x] = (v - model.mean[c]) / model.std[c];
        }
      }
    }
    return out;
  }

  function conv2d(inp, inC, inH, inW, layer) {
    var K = layer.k, S = layer.stride, P = layer.pad, outC = layer.out;
    var outH = Math.floor((inH + 2 * P - K) / S) + 1;
    var outW = Math.floor((inW + 2 * P - K) / S) + 1;
    var out = new Float32Array(outC * outH * outW);
    var W = layer.W, B = layer.B;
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
          out[oPlane + y * outW + x] = sum;
        }
      }
    }
    return { data: out, c: outC, h: outH, w: outW };
  }

  function forward(model, input) {
    var S = model.size;
    var x = { data: input, c: 3, h: S, w: S };
    for (var li = 0; li < model.layers.length; li++) {
      var l = model.layers[li];
      if (l.type === 'conv') {
        x = conv2d(x.data, x.c, x.h, x.w, l);
      } else if (l.type === 'relu') {
        for (var i = 0; i < x.data.length; i++) if (x.data[i] < 0) x.data[i] = 0;
      } else if (l.type === 'gap') {
        var plane = x.h * x.w, pooled = new Float32Array(x.c);
        for (var c = 0; c < x.c; c++) {
          var s = 0;
          for (var j = 0; j < plane; j++) s += x.data[c * plane + j];
          pooled[c] = s / plane;
        }
        x = { data: pooled, c: x.c, h: 1, w: 1 };
      } else if (l.type === 'dense') {
        var logits = new Float32Array(l.out);
        for (var o = 0; o < l.out; o++) {
          var acc = l.B[o];
          for (var k = 0; k < l.in; k++) acc += x.data[k] * l.W[o * l.in + k];
          logits[o] = acc;
        }
        x = { data: logits, c: l.out, h: 1, w: 1 };
      }
    }
    return x.data;
  }

  function softmax(logits) {
    var max = -Infinity, i;
    for (i = 0; i < logits.length; i++) if (logits[i] > max) max = logits[i];
    var exps = new Float32Array(logits.length), sum = 0;
    for (i = 0; i < logits.length; i++) { exps[i] = Math.exp(logits[i] - max); sum += exps[i]; }
    for (i = 0; i < logits.length; i++) exps[i] /= sum;
    return exps;
  }

  function predict(model, rgba, w, h) {
    var input = preprocessRGBA(model, rgba, w, h);
    var probs = softmax(forward(model, input));
    var order = Array.prototype.slice.call(probs)
      .map(function (p, i) { return { index: i, prob: p, label: model.classes[i] }; })
      .sort(function (a, b) { return b.prob - a.prob; });
    var top = order[0];
    var parts = top.label.split('_');
    return {
      probs: probs,
      top3: order.slice(0, 3),
      species: parts[0],
      condition: parts.slice(1).join('_'),
      confidence: top.prob
    };
  }

  var api = { createModel: createModel, preprocessRGBA: preprocessRGBA, forward: forward, softmax: softmax, predict: predict };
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
    mosaic: 'الفسيفساء', cercospora_leaf_spot: 'تبقع سيركوسبورا'
  };
  function pretty(s) { return s.replace(/_/g, ' ').replace(/\b\w/g, function (c) { return c.toUpperCase(); }); }

  var model = null, modelError = null;
  var statusEl, resultEl, canvas, ctx, previewWrap;

  function setStatus(msg, isError) {
    if (!statusEl) return;
    statusEl.textContent = msg;
    statusEl.className = 'status' + (isError ? ' error' : '');
  }

  function loadModel() {
    return fetch('model.json').then(function (r) { return r.json(); }).then(function (json) {
      model = createModel(json);
      setStatus('Model ready: ' + model.classes.length + ' classes, ' + json.param_count + ' weights.', false);
      document.body.classList.add('ready');
    });
  }

  function draw(file) {
    return new Promise(function (resolve, reject) {
      var img = new Image();
      var url = URL.createObjectURL(file);
      img.onload = function () {
        var maxSide = 520;
        var scale = Math.min(1, maxSide / Math.max(img.width, img.height));
        canvas.width = Math.round(img.width * scale);
        canvas.height = Math.round(img.height * scale);
        ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
        URL.revokeObjectURL(url);
        resolve(img);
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
    draw(file).then(function () {
      var t0 = performance.now();
      var data = ctx.getImageData(0, 0, canvas.width, canvas.height);
      var res = predict(model, data.data, canvas.width, canvas.height);
      var ms = Math.round(performance.now() - t0);
      render(res, ms);
      setStatus('Done in ' + ms + ' ms on this device.');
    }).catch(function (e) { setStatus(e.message, true); });
  }

  function render(res, ms) {
    var species = res.species, cond = res.condition;
    var healthy = cond === 'healthy';
    var top = document.getElementById('top');
    top.className = 'card ' + (healthy ? 'ok' : 'bad');
    document.getElementById('species').textContent = pretty(species) + ' leaf';
    document.getElementById('species-ar').textContent = 'ورقة ' + (AR[species] || species);
    document.getElementById('condition').textContent = pretty(cond);
    document.getElementById('condition-ar').textContent = AR[cond] || cond;
    document.getElementById('confidence').textContent = (res.confidence * 100).toFixed(1) + '%';
    var bars = document.getElementById('bars');
    bars.innerHTML = '';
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
      track.appendChild(fill);
      row.appendChild(name); row.appendChild(track);
      bars.appendChild(row);
    });
    resultEl.classList.remove('hidden');
  }

  function init() {
    statusEl = document.getElementById('status');
    resultEl = document.getElementById('result');
    canvas = document.getElementById('preview');
    ctx = canvas.getContext('2d', { willReadFrequently: true });
    previewWrap = document.getElementById('preview-wrap');
    var cam = document.getElementById('camera');
    var gal = document.getElementById('gallery');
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
    loadModel().catch(function (e) {
      modelError = e; setStatus('Could not load model.json: ' + e.message, true);
    });
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})(typeof globalThis !== 'undefined' ? globalThis : this);
