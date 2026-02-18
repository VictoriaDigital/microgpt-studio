/**
 * WASM (Rust) microGPT engine wrapper.
 * Loads the compiled WASM module and provides the same API as js-engine.
 */

let wasmModule = null;

export async function initWasm() {
  try {
    const mod = await import('../wasm-pkg/microgpt_wasm.js');
    await mod.default();
    wasmModule = mod;
    return true;
  } catch (e) {
    console.warn('WASM engine not available:', e);
    return false;
  }
}

export class WasmMicroGPT {
  constructor() {
    if (!wasmModule) throw new Error('WASM not initialized. Call initWasm() first.');
    this.inner = new wasmModule.WasmMicroGPT();
    this.step = 0;
    this._numParams = 0;
    this._numDocs = 0;
    this._vocabSize = 0;
  }

  loadDataset(text) {
    const result = JSON.parse(this.inner.load_dataset(text));
    this._numDocs = result.numDocs;
    this._vocabSize = result.vocabSize;
    return result;
  }

  initParams() {
    const result = JSON.parse(this.inner.init_params());
    this._numParams = result.numParams;
    return result;
  }

  trainStep(totalSteps) {
    const result = JSON.parse(this.inner.train_step(totalSteps));
    this.step = result.step;
    return result;
  }

  generate(temperature = 0.5) {
    const seed = Math.floor(Math.random() * 4294967295);
    return this.inner.generate(temperature, seed);
  }

  generateBatch(n = 10, temperature = 0.5) {
    const text = this.inner.generate_batch(n, temperature);
    return text.split('\n').filter(s => s.length > 0);
  }

  getInfo() {
    return {
      engine: 'Rust/WASM',
      numParams: this._numParams,
      numDocs: this._numDocs,
      vocabSize: this._vocabSize,
      step: this.step,
    };
  }
}
