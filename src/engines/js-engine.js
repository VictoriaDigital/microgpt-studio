/**
 * Pure JavaScript microGPT engine.
 * Direct port of Karpathy's 243-line microGPT with autograd.
 */

// ─── Autograd Engine ─────────────────────────────────────────────
class Value {
  constructor(data, children = [], localGrads = []) {
    this.data = data;
    this.grad = 0;
    this._children = children;
    this._localGrads = localGrads;
  }

  add(other) {
    other = other instanceof Value ? other : new Value(other);
    return new Value(this.data + other.data, [this, other], [1, 1]);
  }

  mul(other) {
    other = other instanceof Value ? other : new Value(other);
    return new Value(this.data * other.data, [this, other], [other.data, this.data]);
  }

  pow(n) {
    return new Value(this.data ** n, [this], [n * this.data ** (n - 1)]);
  }

  log() {
    return new Value(Math.log(this.data), [this], [1 / this.data]);
  }

  exp() {
    const e = Math.exp(this.data);
    return new Value(e, [this], [e]);
  }

  relu() {
    return new Value(Math.max(0, this.data), [this], [this.data > 0 ? 1 : 0]);
  }

  neg() { return this.mul(-1); }
  sub(other) { return this.add(other instanceof Value ? other.neg() : new Value(-other)); }
  div(other) {
    other = other instanceof Value ? other : new Value(other);
    return this.mul(other.pow(-1));
  }

  backward() {
    const topo = [];
    const visited = new Set();
    const buildTopo = (v) => {
      if (visited.has(v)) return;
      visited.add(v);
      for (const child of v._children) buildTopo(child);
      topo.push(v);
    };
    buildTopo(this);
    this.grad = 1;
    for (let i = topo.length - 1; i >= 0; i--) {
      const v = topo[i];
      for (let j = 0; j < v._children.length; j++) {
        v._children[j].grad += v._localGrads[j] * v.grad;
      }
    }
  }
}

// ─── Helper functions ────────────────────────────────────────────
function linear(x, w) {
  return w.map(row => {
    let sum = new Value(0);
    for (let i = 0; i < x.length; i++) sum = sum.add(row[i].mul(x[i]));
    return sum;
  });
}

function softmax(logits) {
  const maxVal = Math.max(...logits.map(v => v.data));
  const exps = logits.map(v => v.sub(maxVal).exp());
  let total = new Value(0);
  for (const e of exps) total = total.add(e);
  return exps.map(e => e.div(total));
}

function rmsnorm(x) {
  let ms = new Value(0);
  for (const xi of x) ms = ms.add(xi.mul(xi));
  ms = ms.div(x.length);
  const scale = ms.add(1e-5).pow(-0.5);
  return x.map(xi => xi.mul(scale));
}

// ─── Seeded RNG ──────────────────────────────────────────────────
function mulberry32(seed) {
  return function() {
    seed |= 0; seed = seed + 0x6D2B79F5 | 0;
    let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
}

function gaussRandom(rng) {
  let u, v, s;
  do { u = rng() * 2 - 1; v = rng() * 2 - 1; s = u * u + v * v; } while (s >= 1 || s === 0);
  return u * Math.sqrt(-2 * Math.log(s) / s);
}

function weightedChoice(weights, rng) {
  const total = weights.reduce((a, b) => a + b, 0);
  let r = rng() * total;
  for (let i = 0; i < weights.length; i++) {
    r -= weights[i];
    if (r <= 0) return i;
  }
  return weights.length - 1;
}

// ─── Model ───────────────────────────────────────────────────────
export class MicroGPT {
  constructor(config = {}) {
    this.nEmbd = config.nEmbd || 16;
    this.nHead = config.nHead || 4;
    this.nLayer = config.nLayer || 1;
    this.blockSize = config.blockSize || 16;
    this.headDim = this.nEmbd / this.nHead;
    this.lr = config.lr || 0.01;
    this.beta1 = config.beta1 || 0.85;
    this.beta2 = config.beta2 || 0.99;
    this.epsAdam = 1e-8;

    this.docs = [];
    this.uchars = [];
    this.BOS = 0;
    this.vocabSize = 0;
    this.params = [];
    this.stateDict = {};
    this.m = [];
    this.v = [];
    this.step = 0;
    this.totalSteps = 0;
  }

  loadDataset(text) {
    this.docs = text.trim().split('\n').filter(l => l.trim()).map(l => l.trim());
    // Shuffle with seed
    const rng = mulberry32(42);
    for (let i = this.docs.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [this.docs[i], this.docs[j]] = [this.docs[j], this.docs[i]];
    }
    this.uchars = [...new Set(this.docs.join(''))].sort();
    this.BOS = this.uchars.length;
    this.vocabSize = this.uchars.length + 1;
    return { numDocs: this.docs.length, vocabSize: this.vocabSize };
  }

  initParams() {
    const rng = mulberry32(42);
    const matrix = (nout, nin, std = 0.08) => {
      const m = [];
      for (let i = 0; i < nout; i++) {
        const row = [];
        for (let j = 0; j < nin; j++) row.push(new Value(gaussRandom(rng) * std));
        m.push(row);
      }
      return m;
    };

    const sd = {};
    sd.wte = matrix(this.vocabSize, this.nEmbd);
    sd.wpe = matrix(this.blockSize, this.nEmbd);
    sd.lm_head = matrix(this.vocabSize, this.nEmbd);

    for (let i = 0; i < this.nLayer; i++) {
      sd[`layer${i}.attn_wq`] = matrix(this.nEmbd, this.nEmbd);
      sd[`layer${i}.attn_wk`] = matrix(this.nEmbd, this.nEmbd);
      sd[`layer${i}.attn_wv`] = matrix(this.nEmbd, this.nEmbd);
      sd[`layer${i}.attn_wo`] = matrix(this.nEmbd, this.nEmbd);
      sd[`layer${i}.mlp_fc1`] = matrix(4 * this.nEmbd, this.nEmbd);
      sd[`layer${i}.mlp_fc2`] = matrix(this.nEmbd, 4 * this.nEmbd);
    }

    this.stateDict = sd;
    this.params = [];
    for (const mat of Object.values(sd)) {
      for (const row of mat) {
        for (const p of row) this.params.push(p);
      }
    }

    this.m = new Float64Array(this.params.length);
    this.v = new Float64Array(this.params.length);
    this.step = 0;

    return { numParams: this.params.length };
  }

  forward(tokenId, posId, keys, values) {
    const sd = this.stateDict;
    const tokEmb = sd.wte[tokenId];
    const posEmb = sd.wpe[posId];
    let x = tokEmb.map((t, i) => t.add(posEmb[i]));
    x = rmsnorm(x);

    for (let li = 0; li < this.nLayer; li++) {
      // Attention
      let xRes = x;
      x = rmsnorm(x);
      const q = linear(x, sd[`layer${li}.attn_wq`]);
      const k = linear(x, sd[`layer${li}.attn_wk`]);
      const v_ = linear(x, sd[`layer${li}.attn_wv`]);
      keys[li].push(k);
      values[li].push(v_);

      const xAttn = [];
      for (let h = 0; h < this.nHead; h++) {
        const hs = h * this.headDim;
        const qH = q.slice(hs, hs + this.headDim);
        const kH = keys[li].map(ki => ki.slice(hs, hs + this.headDim));
        const vH = values[li].map(vi => vi.slice(hs, hs + this.headDim));

        const attnLogits = kH.map(kT => {
          let dot = new Value(0);
          for (let j = 0; j < this.headDim; j++) dot = dot.add(qH[j].mul(kT[j]));
          return dot.div(Math.sqrt(this.headDim));
        });

        const attnWeights = softmax(attnLogits);

        for (let j = 0; j < this.headDim; j++) {
          let out = new Value(0);
          for (let t = 0; t < vH.length; t++) out = out.add(attnWeights[t].mul(vH[t][j]));
          xAttn.push(out);
        }
      }

      x = linear(xAttn, sd[`layer${li}.attn_wo`]);
      x = x.map((a, i) => a.add(xRes[i]));

      // MLP
      xRes = x;
      x = rmsnorm(x);
      x = linear(x, sd[`layer${li}.mlp_fc1`]);
      x = x.map(xi => xi.relu());
      x = linear(x, sd[`layer${li}.mlp_fc2`]);
      x = x.map((a, i) => a.add(xRes[i]));
    }

    return linear(x, sd.lm_head);
  }

  trainStep(totalSteps) {
    this.totalSteps = totalSteps;
    const doc = this.docs[this.step % this.docs.length];
    const tokens = [this.BOS, ...doc.split('').map(ch => this.uchars.indexOf(ch)), this.BOS];
    const n = Math.min(this.blockSize, tokens.length - 1);

    const keys = Array.from({ length: this.nLayer }, () => []);
    const vals = Array.from({ length: this.nLayer }, () => []);
    const losses = [];

    for (let pos = 0; pos < n; pos++) {
      const logits = this.forward(tokens[pos], pos, keys, vals);
      const probs = softmax(logits);
      losses.push(probs[tokens[pos + 1]].log().neg());
    }

    let loss = new Value(0);
    for (const l of losses) loss = loss.add(l);
    loss = loss.div(n);

    // Backward
    loss.backward();

    // Adam update
    const lrT = this.lr * (1 - this.step / totalSteps);
    for (let i = 0; i < this.params.length; i++) {
      const p = this.params[i];
      this.m[i] = this.beta1 * this.m[i] + (1 - this.beta1) * p.grad;
      this.v[i] = this.beta2 * this.v[i] + (1 - this.beta2) * p.grad ** 2;
      const mHat = this.m[i] / (1 - this.beta1 ** (this.step + 1));
      const vHat = this.v[i] / (1 - this.beta2 ** (this.step + 1));
      p.data -= lrT * mHat / (Math.sqrt(vHat) + this.epsAdam);
      p.grad = 0;
    }

    this.step++;
    return { step: this.step, loss: loss.data, doc };
  }

  generate(temperature = 0.5, rng = null) {
    if (!rng) rng = Math.random;
    const keys = Array.from({ length: this.nLayer }, () => []);
    const vals = Array.from({ length: this.nLayer }, () => []);
    let tokenId = this.BOS;
    const sample = [];

    for (let pos = 0; pos < this.blockSize; pos++) {
      const logits = this.forward(tokenId, pos, keys, vals);
      const scaled = logits.map(l => new Value(l.data / temperature));
      const probs = softmax(scaled);
      tokenId = weightedChoice(probs.map(p => p.data), rng);
      if (tokenId === this.BOS) break;
      sample.push(this.uchars[tokenId]);
    }

    return sample.join('');
  }

  generateBatch(n = 10, temperature = 0.5) {
    const results = [];
    const rng = mulberry32(Date.now() ^ (Math.random() * 0xFFFFFFFF >>> 0));
    for (let i = 0; i < n; i++) {
      results.push(this.generate(temperature, rng));
    }
    return results;
  }

  getInfo() {
    return {
      engine: 'JavaScript',
      numParams: this.params.length,
      numDocs: this.docs.length,
      vocabSize: this.vocabSize,
      step: this.step,
      config: {
        nEmbd: this.nEmbd,
        nHead: this.nHead,
        nLayer: this.nLayer,
        blockSize: this.blockSize,
      },
    };
  }
}
