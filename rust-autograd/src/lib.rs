use wasm_bindgen::prelude::*;
use std::collections::HashSet;

// ─── Autograd Engine ─────────────────────────────────────────────
// Tape-based reverse-mode autodiff for scalar values.
// Each operation records itself on a global tape for backward pass.

#[derive(Clone, Copy, Debug)]
enum Op {
    None,
    Add(usize, usize),
    Mul(usize, usize),
    Pow(usize, f64),
    Log(usize),
    Exp(usize),
    ReLU(usize),
}

struct TapeEntry {
    data: f64,
    grad: f64,
    op: Op,
}

struct Tape {
    entries: Vec<TapeEntry>,
}

impl Tape {
    fn new() -> Self {
        Tape { entries: Vec::with_capacity(100_000) }
    }

    fn alloc(&mut self, data: f64, op: Op) -> usize {
        let id = self.entries.len();
        self.entries.push(TapeEntry { data, grad: 0.0, op });
        id
    }

    fn clear(&mut self) {
        self.entries.clear();
    }

    fn add(&mut self, a: usize, b: usize) -> usize {
        let data = self.entries[a].data + self.entries[b].data;
        self.alloc(data, Op::Add(a, b))
    }

    fn mul(&mut self, a: usize, b: usize) -> usize {
        let data = self.entries[a].data * self.entries[b].data;
        self.alloc(data, Op::Mul(a, b))
    }

    fn pow_scalar(&mut self, a: usize, n: f64) -> usize {
        let data = self.entries[a].data.powf(n);
        self.alloc(data, Op::Pow(a, n))
    }

    fn log(&mut self, a: usize) -> usize {
        let data = self.entries[a].data.ln();
        self.alloc(data, Op::Log(a))
    }

    fn exp(&mut self, a: usize) -> usize {
        let data = self.entries[a].data.exp();
        self.alloc(data, Op::Exp(a))
    }

    fn relu(&mut self, a: usize) -> usize {
        let data = if self.entries[a].data > 0.0 { self.entries[a].data } else { 0.0 };
        self.alloc(data, Op::ReLU(a))
    }

    fn backward(&mut self, root: usize) {
        self.entries[root].grad = 1.0;
        for i in (0..=root).rev() {
            let grad = self.entries[i].grad;
            if grad == 0.0 { continue; }
            match self.entries[i].op {
                Op::None => {}
                Op::Add(a, b) => {
                    self.entries[a].grad += grad;
                    self.entries[b].grad += grad;
                }
                Op::Mul(a, b) => {
                    let a_data = self.entries[a].data;
                    let b_data = self.entries[b].data;
                    self.entries[a].grad += grad * b_data;
                    self.entries[b].grad += grad * a_data;
                }
                Op::Pow(a, n) => {
                    let a_data = self.entries[a].data;
                    self.entries[a].grad += grad * n * a_data.powf(n - 1.0);
                }
                Op::Log(a) => {
                    let a_data = self.entries[a].data;
                    self.entries[a].grad += grad / a_data;
                }
                Op::Exp(a) => {
                    let this_data = self.entries[i].data;
                    self.entries[a].grad += grad * this_data;
                }
                Op::ReLU(a) => {
                    let a_data = self.entries[a].data;
                    self.entries[a].grad += if a_data > 0.0 { grad } else { 0.0 };
                }
            }
        }
    }

    fn data(&self, id: usize) -> f64 { self.entries[id].data }
    fn grad(&self, id: usize) -> f64 { self.entries[id].grad }
}

// ─── Seeded RNG ──────────────────────────────────────────────────
struct Rng { state: u32 }

impl Rng {
    fn new(seed: u32) -> Self { Rng { state: seed } }

    fn next_f64(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x6D2B79F5);
        let mut t = self.state.wrapping_mul(self.state ^ (self.state >> 15)) | 1;
        t = (t.wrapping_add(t.wrapping_mul(t ^ (t >> 7)) ^ t)) ^ t;
        ((t ^ (t >> 14)) >> 0) as f64 / 4294967296.0
    }

    fn gauss(&mut self) -> f64 {
        loop {
            let u = self.next_f64() * 2.0 - 1.0;
            let v = self.next_f64() * 2.0 - 1.0;
            let s = u * u + v * v;
            if s < 1.0 && s != 0.0 {
                return u * (-2.0 * s.ln() / s).sqrt();
            }
        }
    }

    fn weighted_choice(&mut self, weights: &[f64]) -> usize {
        let total: f64 = weights.iter().sum();
        let mut r = self.next_f64() * total;
        for (i, &w) in weights.iter().enumerate() {
            r -= w;
            if r <= 0.0 { return i; }
        }
        weights.len() - 1
    }
}

// ─── MicroGPT Model ─────────────────────────────────────────────
#[wasm_bindgen]
pub struct WasmMicroGPT {
    // Config
    n_embd: usize,
    n_head: usize,
    n_layer: usize,
    block_size: usize,
    head_dim: usize,
    vocab_size: usize,
    bos: usize,

    // Data
    docs: Vec<Vec<usize>>,  // tokenized docs
    uchars: Vec<char>,
    num_docs: usize,

    // Parameters (flat f64 array, indexed by param_offsets)
    param_data: Vec<f64>,
    param_grad: Vec<f64>,
    num_params: usize,

    // Matrix layout: (key, row_start, rows, cols)
    matrices: Vec<(String, usize, usize, usize)>,

    // Adam state
    m: Vec<f64>,
    v: Vec<f64>,
    step: usize,
    lr: f64,
    beta1: f64,
    beta2: f64,
}

#[wasm_bindgen]
impl WasmMicroGPT {
    #[wasm_bindgen(constructor)]
    pub fn new() -> WasmMicroGPT {
        WasmMicroGPT {
            n_embd: 16, n_head: 4, n_layer: 1, block_size: 16,
            head_dim: 4, vocab_size: 0, bos: 0,
            docs: vec![], uchars: vec![], num_docs: 0,
            param_data: vec![], param_grad: vec![], num_params: 0,
            matrices: vec![], m: vec![], v: vec![],
            step: 0, lr: 0.01, beta1: 0.85, beta2: 0.99,
        }
    }

    pub fn load_dataset(&mut self, text: &str) -> String {
        let lines: Vec<&str> = text.trim().split('\n')
            .filter(|l| !l.trim().is_empty())
            .collect();

        // Build char vocab
        let mut charset: HashSet<char> = HashSet::new();
        for line in &lines {
            for ch in line.trim().chars() { charset.insert(ch); }
        }
        self.uchars = charset.into_iter().collect();
        self.uchars.sort();
        self.bos = self.uchars.len();
        self.vocab_size = self.uchars.len() + 1;

        // Tokenize + shuffle with seed
        let mut rng = Rng::new(42);
        let mut docs: Vec<Vec<usize>> = lines.iter().map(|line| {
            line.trim().chars().map(|ch| {
                self.uchars.iter().position(|&c| c == ch).unwrap()
            }).collect()
        }).collect();

        // Fisher-Yates shuffle
        for i in (1..docs.len()).rev() {
            let j = (rng.next_f64() * (i + 1) as f64) as usize;
            docs.swap(i, j);
        }

        self.docs = docs;
        self.num_docs = self.docs.len();

        format!("{{\"numDocs\":{},\"vocabSize\":{}}}", self.num_docs, self.vocab_size)
    }

    pub fn init_params(&mut self) -> String {
        let mut rng = Rng::new(42);
        let mut data = Vec::new();
        let mut matrices = Vec::new();

        let mut add_matrix = |name: &str, rows: usize, cols: usize, data: &mut Vec<f64>, matrices: &mut Vec<(String, usize, usize, usize)>, rng: &mut Rng| {
            let start = data.len();
            for _ in 0..rows * cols {
                data.push(rng.gauss() * 0.08);
            }
            matrices.push((name.to_string(), start, rows, cols));
        };

        add_matrix("wte", self.vocab_size, self.n_embd, &mut data, &mut matrices, &mut rng);
        add_matrix("wpe", self.block_size, self.n_embd, &mut data, &mut matrices, &mut rng);
        add_matrix("lm_head", self.vocab_size, self.n_embd, &mut data, &mut matrices, &mut rng);

        for i in 0..self.n_layer {
            add_matrix(&format!("layer{}.attn_wq", i), self.n_embd, self.n_embd, &mut data, &mut matrices, &mut rng);
            add_matrix(&format!("layer{}.attn_wk", i), self.n_embd, self.n_embd, &mut data, &mut matrices, &mut rng);
            add_matrix(&format!("layer{}.attn_wv", i), self.n_embd, self.n_embd, &mut data, &mut matrices, &mut rng);
            add_matrix(&format!("layer{}.attn_wo", i), self.n_embd, self.n_embd, &mut data, &mut matrices, &mut rng);
            add_matrix(&format!("layer{}.mlp_fc1", i), 4 * self.n_embd, self.n_embd, &mut data, &mut matrices, &mut rng);
            add_matrix(&format!("layer{}.mlp_fc2", i), self.n_embd, 4 * self.n_embd, &mut data, &mut matrices, &mut rng);
        }

        self.num_params = data.len();
        self.param_grad = vec![0.0; self.num_params];
        self.m = vec![0.0; self.num_params];
        self.v = vec![0.0; self.num_params];
        self.param_data = data;
        self.matrices = matrices;
        self.step = 0;

        format!("{{\"numParams\":{}}}", self.num_params)
    }

    fn get_matrix_offset(&self, name: &str) -> (usize, usize, usize) {
        for (n, start, rows, cols) in &self.matrices {
            if n == name { return (*start, *rows, *cols); }
        }
        panic!("Matrix not found: {}", name);
    }

    fn get_row(&self, name: &str, row: usize) -> Vec<f64> {
        let (start, _rows, cols) = self.get_matrix_offset(name);
        let offset = start + row * cols;
        self.param_data[offset..offset + cols].to_vec()
    }

    // Forward + backward + Adam in one step (tape-based)
    pub fn train_step(&mut self, total_steps: usize) -> String {
        let doc = &self.docs[self.step % self.num_docs].clone();
        let mut tokens = vec![self.bos];
        tokens.extend(doc.iter());
        tokens.push(self.bos);
        let n = std::cmp::min(self.block_size, tokens.len() - 1);

        let mut tape = Tape::new();

        // Allocate params on tape
        let param_ids: Vec<usize> = self.param_data.iter()
            .map(|&d| tape.alloc(d, Op::None))
            .collect();

        // Helper to get param tape IDs for a matrix row
        let get_row_ids = |name: &str, row: usize, matrices: &Vec<(String, usize, usize, usize)>| -> Vec<usize> {
            for (n, start, _rows, cols) in matrices {
                if n == name {
                    let offset = start + row * cols;
                    return (offset..offset + cols).map(|i| param_ids[i]).collect();
                }
            }
            panic!("Matrix not found: {}", name);
        };

        // KV cache
        let mut all_keys: Vec<Vec<Vec<usize>>> = vec![vec![]; self.n_layer];
        let mut all_vals: Vec<Vec<Vec<usize>>> = vec![vec![]; self.n_layer];

        let mut losses = Vec::new();

        for pos in 0..n {
            let token_id = tokens[pos];
            let target_id = tokens[pos + 1];

            // Embedding
            let tok_emb: Vec<usize> = get_row_ids("wte", token_id, &self.matrices);
            let pos_emb: Vec<usize> = get_row_ids("wpe", pos, &self.matrices);
            let mut x: Vec<usize> = tok_emb.iter().zip(pos_emb.iter())
                .map(|(&t, &p)| tape.add(t, p))
                .collect();

            // RMSNorm
            x = self.rmsnorm(&mut tape, &x);

            for li in 0..self.n_layer {
                // Attention
                let x_res = x.clone();
                x = self.rmsnorm(&mut tape, &x);

                let q = self.linear(&mut tape, &x, &format!("layer{}.attn_wq", li), &param_ids);
                let k = self.linear(&mut tape, &x, &format!("layer{}.attn_wk", li), &param_ids);
                let v = self.linear(&mut tape, &x, &format!("layer{}.attn_wv", li), &param_ids);

                all_keys[li].push(k);
                all_vals[li].push(v);

                let mut x_attn = Vec::new();
                for h in 0..self.n_head {
                    let hs = h * self.head_dim;
                    let q_h: Vec<usize> = q[hs..hs + self.head_dim].to_vec();

                    let mut attn_logits = Vec::new();
                    for t in 0..all_keys[li].len() {
                        let k_h: Vec<usize> = all_keys[li][t][hs..hs + self.head_dim].to_vec();
                        let mut dot = tape.alloc(0.0, Op::None);
                        for j in 0..self.head_dim {
                            let prod = tape.mul(q_h[j], k_h[j]);
                            dot = tape.add(dot, prod);
                        }
                        let scale = tape.alloc(1.0 / (self.head_dim as f64).sqrt(), Op::None);
                        dot = tape.mul(dot, scale);
                        attn_logits.push(dot);
                    }

                    let attn_weights = self.softmax(&mut tape, &attn_logits);

                    for j in 0..self.head_dim {
                        let mut out = tape.alloc(0.0, Op::None);
                        for t in 0..all_vals[li].len() {
                            let v_tj = all_vals[li][t][hs + j];
                            let weighted = tape.mul(attn_weights[t], v_tj);
                            out = tape.add(out, weighted);
                        }
                        x_attn.push(out);
                    }
                }

                x = self.linear(&mut tape, &x_attn, &format!("layer{}.attn_wo", li), &param_ids);
                x = x.iter().zip(x_res.iter()).map(|(&a, &b)| tape.add(a, b)).collect();

                // MLP
                let x_res = x.clone();
                x = self.rmsnorm(&mut tape, &x);
                x = self.linear(&mut tape, &x, &format!("layer{}.mlp_fc1", li), &param_ids);
                x = x.iter().map(|&xi| tape.relu(xi)).collect();
                x = self.linear(&mut tape, &x, &format!("layer{}.mlp_fc2", li), &param_ids);
                x = x.iter().zip(x_res.iter()).map(|(&a, &b)| tape.add(a, b)).collect();
            }

            // Output logits
            let logits = self.linear(&mut tape, &x, "lm_head", &param_ids);
            let probs = self.softmax(&mut tape, &logits);
            let neg_log = tape.log(probs[target_id]);
            let neg = tape.alloc(-1.0, Op::None);
            let loss_t = tape.mul(neg, neg_log);
            losses.push(loss_t);
        }

        // Average loss
        let mut loss = losses[0];
        for i in 1..losses.len() {
            loss = tape.add(loss, losses[i]);
        }
        let inv_n = tape.alloc(1.0 / n as f64, Op::None);
        loss = tape.mul(loss, inv_n);

        let loss_val = tape.data(loss);

        // Backward
        tape.backward(loss);

        // Extract gradients for params and do Adam update
        let lr_t = self.lr * (1.0 - self.step as f64 / total_steps as f64);
        for i in 0..self.num_params {
            let g = tape.grad(param_ids[i]);
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * g;
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * g * g;
            let m_hat = self.m[i] / (1.0 - self.beta1.powi((self.step + 1) as i32));
            let v_hat = self.v[i] / (1.0 - self.beta2.powi((self.step + 1) as i32));
            self.param_data[i] -= lr_t * m_hat / (v_hat.sqrt() + 1e-8);
        }

        self.step += 1;
        format!("{{\"step\":{},\"loss\":{}}}", self.step, loss_val)
    }

    pub fn generate(&self, temperature: f64, seed: u32) -> String {
        let mut rng = Rng::new(seed);
        let mut sample = Vec::new();
        let mut token_id = self.bos;

        // Simple inference without tape (just forward data)
        let mut all_keys: Vec<Vec<Vec<f64>>> = vec![vec![]; self.n_layer];
        let mut all_vals: Vec<Vec<Vec<f64>>> = vec![vec![]; self.n_layer];

        for pos in 0..self.block_size {
            let tok_emb = self.get_row("wte", token_id);
            let pos_emb = self.get_row("wpe", pos);
            let mut x: Vec<f64> = tok_emb.iter().zip(pos_emb.iter())
                .map(|(t, p)| t + p).collect();
            x = Self::rmsnorm_data(&x);

            for li in 0..self.n_layer {
                let x_res = x.clone();
                x = Self::rmsnorm_data(&x);

                let q = self.linear_data(&x, &format!("layer{}.attn_wq", li));
                let k = self.linear_data(&x, &format!("layer{}.attn_wk", li));
                let v = self.linear_data(&x, &format!("layer{}.attn_wv", li));

                all_keys[li].push(k);
                all_vals[li].push(v);

                let mut x_attn = Vec::new();
                for h in 0..self.n_head {
                    let hs = h * self.head_dim;
                    let q_h = &q[hs..hs + self.head_dim];
                    let scale = 1.0 / (self.head_dim as f64).sqrt();

                    let mut attn_logits: Vec<f64> = Vec::new();
                    for t in 0..all_keys[li].len() {
                        let k_h = &all_keys[li][t][hs..hs + self.head_dim];
                        let dot: f64 = q_h.iter().zip(k_h.iter()).map(|(a, b)| a * b).sum();
                        attn_logits.push(dot * scale);
                    }

                    let attn_weights = Self::softmax_data(&attn_logits);
                    for j in 0..self.head_dim {
                        let out: f64 = attn_weights.iter().enumerate()
                            .map(|(t, &w)| w * all_vals[li][t][hs + j]).sum();
                        x_attn.push(out);
                    }
                }

                x = self.linear_data(&x_attn, &format!("layer{}.attn_wo", li));
                x = x.iter().zip(x_res.iter()).map(|(a, b)| a + b).collect();

                let x_res = x.clone();
                x = Self::rmsnorm_data(&x);
                x = self.linear_data(&x, &format!("layer{}.mlp_fc1", li));
                x = x.iter().map(|&v| if v > 0.0 { v } else { 0.0 }).collect();
                x = self.linear_data(&x, &format!("layer{}.mlp_fc2", li));
                x = x.iter().zip(x_res.iter()).map(|(a, b)| a + b).collect();
            }

            let logits = self.linear_data(&x, "lm_head");
            let scaled: Vec<f64> = logits.iter().map(|&l| l / temperature).collect();
            let probs = Self::softmax_data(&scaled);
            token_id = rng.weighted_choice(&probs);
            if token_id == self.bos { break; }
            sample.push(self.uchars[token_id]);
        }

        sample.iter().collect()
    }

    pub fn generate_batch(&self, n: usize, temperature: f64) -> String {
        let base_seed = (self.step as u32).wrapping_mul(1337).wrapping_add(42);
        let samples: Vec<String> = (0..n)
            .map(|i| self.generate(temperature, base_seed.wrapping_add(i as u32)))
            .collect();
        samples.join("\n")
    }

    pub fn get_step(&self) -> usize { self.step }
    pub fn get_num_params(&self) -> usize { self.num_params }

    // ─── Helpers (tape-based) ────────────────────────────────────
    fn linear(&self, tape: &mut Tape, x: &[usize], name: &str, param_ids: &[usize]) -> Vec<usize> {
        let (start, rows, cols) = self.get_matrix_offset(name);
        let mut out = Vec::with_capacity(rows);
        for r in 0..rows {
            let mut sum = tape.alloc(0.0, Op::None);
            let row_offset = start + r * cols;
            for c in 0..cols {
                let prod = tape.mul(param_ids[row_offset + c], x[c]);
                sum = tape.add(sum, prod);
            }
            out.push(sum);
        }
        out
    }

    fn softmax(&self, tape: &mut Tape, logits: &[usize]) -> Vec<usize> {
        let max_val = logits.iter().map(|&id| tape.data(id)).fold(f64::NEG_INFINITY, f64::max);

        let mut exps = Vec::with_capacity(logits.len());
        for &id in logits {
            let neg_max_node = tape.alloc(-max_val, Op::None);
            let shifted = tape.add(id, neg_max_node);
            let e = tape.exp(shifted);
            exps.push(e);
        }

        let mut total = tape.alloc(0.0, Op::None);
        for &e in &exps { total = tape.add(total, e); }

        let inv_total = tape.pow_scalar(total, -1.0);
        let mut result = Vec::with_capacity(exps.len());
        for &e in &exps {
            result.push(tape.mul(e, inv_total));
        }
        result
    }

    fn rmsnorm(&self, tape: &mut Tape, x: &[usize]) -> Vec<usize> {
        let n = x.len() as f64;
        let mut ms = tape.alloc(0.0, Op::None);
        for &xi in x {
            let sq = tape.mul(xi, xi);
            ms = tape.add(ms, sq);
        }
        let inv_n = tape.alloc(1.0 / n, Op::None);
        ms = tape.mul(ms, inv_n);
        let eps = tape.alloc(1e-5, Op::None);
        ms = tape.add(ms, eps);
        let scale = tape.pow_scalar(ms, -0.5);
        x.iter().map(|&xi| tape.mul(xi, scale)).collect()
    }

    // ─── Helpers (data-only, for inference) ──────────────────────
    fn linear_data(&self, x: &[f64], name: &str) -> Vec<f64> {
        let (start, rows, cols) = self.get_matrix_offset(name);
        let mut out = Vec::with_capacity(rows);
        for r in 0..rows {
            let offset = start + r * cols;
            let sum: f64 = (0..cols).map(|c| self.param_data[offset + c] * x[c]).sum();
            out.push(sum);
        }
        out
    }

    fn softmax_data(logits: &[f64]) -> Vec<f64> {
        let max_val = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = logits.iter().map(|&v| (v - max_val).exp()).collect();
        let total: f64 = exps.iter().sum();
        exps.iter().map(|&e| e / total).collect()
    }

    fn rmsnorm_data(x: &[f64]) -> Vec<f64> {
        let ms: f64 = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
        let scale = (ms + 1e-5).powf(-0.5);
        x.iter().map(|&v| v * scale).collect()
    }
}
