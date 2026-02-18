# microGPT Studio — Design

**Date:** 2026-02-13
**Goal:** Interactive browser-based GPT trainer with 3 engine implementations + 3D visualization

## Architecture

```
┌─────────────────────────────────────────────┐
│  Browser (Netlify hosted, zero backend)      │
│                                              │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐    │
│  │ JS Engine│ │WASM Engine│ │WebGPU Eng│    │
│  │(baseline)│ │ (Rust)   │ │(shaders) │    │
│  └────┬─────┘ └────┬─────┘ └────┬─────┘    │
│       └─────────┬───┘────────────┘           │
│           ┌─────▼──────┐                     │
│           │ Benchmark  │                     │
│           │  Harness   │                     │
│           └─────┬──────┘                     │
│    ┌────────────┼────────────┐               │
│    ▼            ▼            ▼               │
│  ┌─────┐  ┌─────────┐  ┌──────────┐        │
│  │ UI  │  │ Charts  │  │ Three.js │        │
│  │Ctrls│  │(loss etc)│  │ 3D Brain │        │
│  └─────┘  └─────────┘  └──────────┘        │
└─────────────────────────────────────────────┘
```

## Phases

### Phase 1: Core Engines + Basic UI
- JS autograd engine (port of microGPT)
- Training loop with Web Workers (non-blocking UI)
- Basic HTML/CSS UI: dataset picker, train button, loss display, generated samples
- Benchmark timing infrastructure

### Phase 2: Rust/WASM Engine
- Rust autograd (Value struct, backward pass, topological sort)
- Compile to WASM via wasm-pack
- Same API surface as JS engine — swappable
- Benchmark comparison: JS vs WASM

### Phase 3: WebGPU Compute
- Compute shaders for: linear (matmul), softmax, rmsnorm
- GPU buffer management for params + gradients
- Fallback to JS/WASM if WebGPU unavailable
- Benchmark: JS vs WASM vs WebGPU

### Phase 4: Three.js Visualization
- 3D network graph: nodes = neurons, edges = weights
- Forward pass animation: signals ripple through layers
- Attention heatmap: heads glow by weight intensity
- Loss-driven particle chaos (high loss = turbulent)
- Camera orbiting, interactive

### Phase 5: Polish
- Responsive design
- Shareable datasets via URL params
- Write-up / blog post
- Deploy to Netlify

## Tech Stack
- **Build:** Vite
- **3D:** Three.js
- **GPU:** WebGPU (compute shaders, WGSL)
- **WASM:** Rust + wasm-pack
- **Charts:** Canvas 2D (lightweight, no dep)
- **Hosting:** Netlify (victoriadigital team)

## Model Config (same as CLI)
- n_embd: 16, n_head: 4, n_layer: 1, block_size: 16
- ~5,120 params
- Character-level tokenizer
- Bundled datasets: HP+D&D fantasy, names (original), custom input

## File Structure
```
microgpt-studio/
├── index.html
├── vite.config.js
├── package.json
├── src/
│   ├── main.js              # Entry point
│   ├── engines/
│   │   ├── js-engine.js     # Pure JS autograd + GPT
│   │   ├── wasm-engine.js   # WASM wrapper
│   │   └── webgpu-engine.js # WebGPU wrapper
│   ├── ui/
│   │   ├── controls.js      # Sliders, buttons, dataset picker
│   │   ├── charts.js        # Loss curve, benchmark bars
│   │   └── samples.js       # Generated text display
│   ├── viz/
│   │   └── brain.js         # Three.js 3D visualization
│   ├── benchmark.js          # Timing harness
│   └── datasets.js           # Bundled datasets
├── rust-autograd/            # Rust WASM crate (Phase 2)
│   ├── Cargo.toml
│   └── src/lib.rs
├── shaders/                  # WGSL compute shaders (Phase 3)
│   ├── linear.wgsl
│   ├── softmax.wgsl
│   └── rmsnorm.wgsl
└── public/
    └── datasets/
        ├── fantasy.txt
        └── names.txt
```
