// This file is loaded as text and displayed in the Code tab
export const CODE = `
// ═══════════════════════════════════════════════════════════════════
// PART 1: AUTOGRAD ENGINE — Automatic Differentiation
// Every number is wrapped in a Value that remembers how it was
// computed, so we can automatically calculate gradients (∂loss/∂weight)
// ═══════════════════════════════════════════════════════════════════

class Value {
  constructor(data, children = [], localGrads = []) {
    this.data = data;             // The actual number
    this.grad = 0;                // Gradient (filled during backward pass)
    this._children = children;    // What Values produced this one
    this._localGrads = localGrads; // Chain rule coefficients
  }

  // Each math op returns a new Value that remembers its parents
  // and the local gradient (derivative of this op w.r.t. each input)

  add(other) {   // d(a+b)/da = 1, d(a+b)/db = 1
    other = other instanceof Value ? other : new Value(other);
    return new Value(this.data + other.data, [this, other], [1, 1]);
  }

  mul(other) {   // d(a*b)/da = b, d(a*b)/db = a
    other = other instanceof Value ? other : new Value(other);
    return new Value(this.data * other.data, [this, other], [other.data, this.data]);
  }

  pow(n) {       // d(x^n)/dx = n * x^(n-1)
    return new Value(this.data ** n, [this], [n * this.data ** (n - 1)]);
  }

  log() {        // d(ln(x))/dx = 1/x
    return new Value(Math.log(this.data), [this], [1 / this.data]);
  }

  exp() {        // d(e^x)/dx = e^x
    const e = Math.exp(this.data);
    return new Value(e, [this], [e]);
  }

  relu() {       // d(relu)/dx = 1 if x > 0, else 0
    return new Value(Math.max(0, this.data), [this], [this.data > 0 ? 1 : 0]);
  }

  // Backpropagation: walk the computation graph in reverse,
  // accumulating gradients via the chain rule
  backward() {
    const topo = [];
    const visited = new Set();
    const build = (v) => {             // Topological sort
      if (visited.has(v)) return;
      visited.add(v);
      for (const c of v._children) build(c);
      topo.push(v);
    };
    build(this);
    this.grad = 1;                     // ∂loss/∂loss = 1
    for (let i = topo.length - 1; i >= 0; i--) {
      const v = topo[i];
      for (let j = 0; j < v._children.length; j++)
        v._children[j].grad += v._localGrads[j] * v.grad;  // Chain rule!
    }
  }
}


// ═══════════════════════════════════════════════════════════════════
// PART 2: NEURAL NETWORK BUILDING BLOCKS
// These functions operate on arrays of Value objects,
// so every operation is automatically differentiable
// ═══════════════════════════════════════════════════════════════════

// Linear layer: y = W · x (matrix-vector multiply)
// This is the fundamental operation — it's just dot products!
function linear(x, w) {
  return w.map(row => {
    let sum = new Value(0);
    for (let i = 0; i < x.length; i++) sum = sum.add(row[i].mul(x[i]));
    return sum;
  });
}

// Softmax: converts raw scores into probabilities (0-1, sum to 1)
// softmax(x_i) = e^(x_i) / Σ e^(x_j)
function softmax(logits) {
  const maxVal = Math.max(...logits.map(v => v.data));  // Stability trick
  const exps = logits.map(v => v.sub(maxVal).exp());
  let total = new Value(0);
  for (const e of exps) total = total.add(e);
  return exps.map(e => e.div(total));
}

// RMSNorm: stabilizes activations by scaling to unit variance
// Used in modern GPTs (LLaMA, etc.) instead of LayerNorm
function rmsnorm(x) {
  let ms = new Value(0);
  for (const xi of x) ms = ms.add(xi.mul(xi));
  ms = ms.div(x.length);
  const scale = ms.add(1e-5).pow(-0.5);
  return x.map(xi => xi.mul(scale));
}


// ═══════════════════════════════════════════════════════════════════
// PART 3: THE GPT MODEL
// Token + position embeddings → Attention → MLP → Output
// Same architecture as GPT-2/3/4, just tiny dimensions
// ═══════════════════════════════════════════════════════════════════

class MicroGPT {
  constructor() {
    this.nEmbd = 16;          // Embedding dimension (GPT-3: 12,288)
    this.nHead = 4;           // Attention heads     (GPT-3: 96)
    this.nLayer = 1;          // Transformer blocks  (GPT-3: 96)
    this.blockSize = 16;      // Context window      (GPT-3: 2,048)
    this.headDim = 4;         // = nEmbd / nHead
  }

  // Initialize ~5,120 random parameters (GPT-3: 175 billion)
  initParams() {
    const rng = mulberry32(42);
    const matrix = (rows, cols) =>
      Array.from({length: rows}, () =>
        Array.from({length: cols}, () => new Value(gaussRandom(rng) * 0.08))
      );

    this.wte = matrix(vocabSize, 16);       // Token embeddings
    this.wpe = matrix(16, 16);              // Position embeddings
    this.attn_wq = matrix(16, 16);          // Query projection
    this.attn_wk = matrix(16, 16);          // Key projection
    this.attn_wv = matrix(16, 16);          // Value projection
    this.attn_wo = matrix(16, 16);          // Output projection
    this.mlp_fc1 = matrix(64, 16);          // MLP expand  (16 → 64)
    this.mlp_fc2 = matrix(16, 64);          // MLP compress (64 → 16)
    this.lm_head = matrix(vocabSize, 16);   // Final output
  }

  // ─── FORWARD PASS ─── Run one token through the full model
  forward(tokenId, posId, keys, values) {

    // Step 1: Look up token + position embeddings, add them
    let x = this.wte[tokenId].map((t, i) => t.add(this.wpe[posId][i]));
    x = rmsnorm(x);                            // Normalize

    // Step 2: SELF-ATTENTION — "what should I pay attention to?"
    let xRes = x;                               // Save for residual
    x = rmsnorm(x);
    const q = linear(x, this.attn_wq);         // Query: "what am I looking for?"
    const k = linear(x, this.attn_wk);         // Key:   "what do I contain?"
    const v = linear(x, this.attn_wv);         // Value: "what info do I provide?"
    keys.push(k); values.push(v);              // Cache for future positions

    const xAttn = [];
    for (let h = 0; h < 4; h++) {              // 4 attention heads
      const hs = h * 4;                        // Head start index
      const qH = q.slice(hs, hs + 4);         // This head's query

      // Score: how relevant is each past position?
      // attention = softmax(Q · K^T / √d)
      const scores = keys.map(ki => {
        let dot = new Value(0);
        for (let j = 0; j < 4; j++)
          dot = dot.add(qH[j].mul(ki.slice(hs, hs + 4)[j]));
        return dot.div(Math.sqrt(4));           // Scale by √head_dim
      });
      const attn = softmax(scores);            // → probabilities

      // Weighted sum of values (the actual "attention")
      for (let j = 0; j < 4; j++) {
        let out = new Value(0);
        for (let t = 0; t < values.length; t++)
          out = out.add(attn[t].mul(values[t].slice(hs, hs + 4)[j]));
        xAttn.push(out);
      }
    }
    x = linear(xAttn, this.attn_wo);           // Project back
    x = x.map((a, i) => a.add(xRes[i]));       // Residual connection!

    // Step 3: MLP — process the gathered information
    xRes = x;                                   // Save for residual
    x = rmsnorm(x);
    x = linear(x, this.mlp_fc1);               // Expand:  16 → 64
    x = x.map(xi => xi.relu());                 // Activation (kill negatives)
    x = linear(x, this.mlp_fc2);               // Compress: 64 → 16
    x = x.map((a, i) => a.add(xRes[i]));       // Residual connection!

    // Step 4: Predict next character
    return linear(x, this.lm_head);            // → logits over vocab
  }

  // ─── TRAINING STEP ─── Forward + backward + Adam optimizer
  trainStep(doc) {
    const tokens = [BOS, ...doc.split('').map(charToId)];
    const keys = [], vals = [];
    const losses = [];

    // Forward: predict each next character
    for (let pos = 0; pos < tokens.length - 1; pos++) {
      const logits = this.forward(tokens[pos], pos, keys, vals);
      const probs = softmax(logits);
      losses.push(probs[tokens[pos + 1]].log().neg());  // Cross-entropy loss
    }

    // Average loss across all positions
    let loss = new Value(0);
    for (const l of losses) loss = loss.add(l);
    loss = loss.div(losses.length);

    // Backward: compute all gradients automatically!
    loss.backward();  // This one line computes ∂loss/∂weight for ALL 5,120 weights

    // Adam optimizer: update each weight using its gradient
    for (const p of params) {
      m = β1 * m + (1 - β1) * p.grad;          // Momentum (smoothed gradient)
      v = β2 * v + (1 - β2) * p.grad ** 2;     // Velocity (smoothed grad²)
      p.data -= lr * mHat / (sqrt(vHat) + eps); // Take a step!
      p.grad = 0;                                // Reset for next step
    }
  }

  // ─── GENERATE ─── Sample characters one at a time
  generate(temperature = 0.5) {
    let tokenId = BOS;
    const output = [];

    for (let pos = 0; pos < 16; pos++) {
      const logits = this.forward(tokenId, pos, [], []);
      const scaled = logits.map(l => l / temperature);  // Temperature = randomness
      const probs = softmax(scaled);
      tokenId = weightedChoice(probs);          // Sample from distribution
      if (tokenId === BOS) break;               // End-of-sequence
      output.push(idToChar(tokenId));
    }
    return output.join('');
  }
}

// That's it. ~300 lines. Same algorithm as GPT-4.
// The only difference? Scale. This has 5,120 parameters.
// GPT-4 has ~1,800,000,000,000. Same math, more neurons.
`;
