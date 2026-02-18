/**
 * WebGPU-accelerated microGPT engine.
 * Uses compute shaders for matrix multiply, softmax, and rmsnorm.
 * Falls back gracefully if WebGPU is unavailable.
 */

// ─── WGSL Shaders ────────────────────────────────────────────────
const MATMUL_SHADER = `
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<uniform> dims: vec4<u32>; // M, N, K, _

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    let col = gid.y;
    let M = dims.x;
    let N = dims.y;
    let K = dims.z;

    if (row >= M || col >= N) { return; }

    var sum: f32 = 0.0;
    for (var k: u32 = 0u; k < K; k = k + 1u) {
        sum = sum + a[row * K + k] * b[k * N + col];
    }
    c[row * N + col] = sum;
}
`;

const SOFTMAX_SHADER = `
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@group(0) @binding(2) var<uniform> len: u32;

@compute @workgroup_size(1)
fn main() {
    // Find max
    var max_val: f32 = input[0];
    for (var i: u32 = 1u; i < len; i = i + 1u) {
        max_val = max(max_val, input[i]);
    }
    // Exp and sum
    var total: f32 = 0.0;
    for (var i: u32 = 0u; i < len; i = i + 1u) {
        output[i] = exp(input[i] - max_val);
        total = total + output[i];
    }
    // Normalize
    for (var i: u32 = 0u; i < len; i = i + 1u) {
        output[i] = output[i] / total;
    }
}
`;

const RMSNORM_SHADER = `
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@group(0) @binding(2) var<uniform> len: u32;

@compute @workgroup_size(1)
fn main() {
    var ms: f32 = 0.0;
    for (var i: u32 = 0u; i < len; i = i + 1u) {
        ms = ms + input[i] * input[i];
    }
    ms = ms / f32(len);
    let scale: f32 = inverseSqrt(ms + 1e-5);
    for (var i: u32 = 0u; i < len; i = i + 1u) {
        output[i] = input[i] * scale;
    }
}
`;

export class WebGPUEngine {
  constructor() {
    this.device = null;
    this.available = false;
    this.pipelines = {};
  }

  async init() {
    if (!navigator.gpu) {
      console.warn('WebGPU not available');
      return false;
    }

    try {
      const adapter = await navigator.gpu.requestAdapter();
      if (!adapter) return false;
      this.device = await adapter.requestDevice();
      this.available = true;

      // Create compute pipelines
      this.pipelines.matmul = this.device.createComputePipeline({
        layout: 'auto',
        compute: {
          module: this.device.createShaderModule({ code: MATMUL_SHADER }),
          entryPoint: 'main',
        },
      });

      this.pipelines.softmax = this.device.createComputePipeline({
        layout: 'auto',
        compute: {
          module: this.device.createShaderModule({ code: SOFTMAX_SHADER }),
          entryPoint: 'main',
        },
      });

      this.pipelines.rmsnorm = this.device.createComputePipeline({
        layout: 'auto',
        compute: {
          module: this.device.createShaderModule({ code: RMSNORM_SHADER }),
          entryPoint: 'main',
        },
      });

      return true;
    } catch (e) {
      console.warn('WebGPU init failed:', e);
      return false;
    }
  }

  createBuffer(data, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC) {
    const buffer = this.device.createBuffer({
      size: data.byteLength,
      usage: usage | GPUBufferUsage.COPY_DST,
      mappedAtCreation: true,
    });
    new Float32Array(buffer.getMappedRange()).set(data);
    buffer.unmap();
    return buffer;
  }

  createOutputBuffer(size) {
    return this.device.createBuffer({
      size: size * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
  }

  createReadBuffer(size) {
    return this.device.createBuffer({
      size: size * 4,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
  }

  /**
   * GPU matrix multiply: C = A @ B^T (row-major)
   * A: [M, K], B: [N, K] (stored as [N, K] for weight matrix convention)
   * Actually: C[i,j] = sum_k A[i,k] * W[j,k] where W is stored row-major
   * So we need W transposed: C = A @ W^T
   * Or equivalently: C[i,j] = sum_k x[k] * W[j,k]
   */
  async matmul(x, weight, M, N, K) {
    // x: Float32Array [M * K], weight: Float32Array [N * K]
    // output: Float32Array [M * N]
    // C[m,n] = sum_k x[m*K + k] * weight[n*K + k]
    // Transpose weight for standard matmul: B[k,n] = weight[n*K + k]
    const wT = new Float32Array(K * N);
    for (let n = 0; n < N; n++) {
      for (let k = 0; k < K; k++) {
        wT[k * N + n] = weight[n * K + k];
      }
    }

    const bufA = this.createBuffer(x);
    const bufB = this.createBuffer(wT);
    const bufC = this.createOutputBuffer(M * N);
    const dims = new Uint32Array([M, N, K, 0]);
    const bufDims = this.createBuffer(dims, GPUBufferUsage.UNIFORM);

    const bindGroup = this.device.createBindGroup({
      layout: this.pipelines.matmul.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: bufA } },
        { binding: 1, resource: { buffer: bufB } },
        { binding: 2, resource: { buffer: bufC } },
        { binding: 3, resource: { buffer: bufDims } },
      ],
    });

    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.pipelines.matmul);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(M / 16), Math.ceil(N / 16));
    pass.end();

    const readBuf = this.createReadBuffer(M * N);
    encoder.copyBufferToBuffer(bufC, 0, readBuf, 0, M * N * 4);
    this.device.queue.submit([encoder.finish()]);

    await readBuf.mapAsync(GPUMapMode.READ);
    const result = new Float32Array(readBuf.getMappedRange()).slice();
    readBuf.unmap();

    [bufA, bufB, bufC, bufDims, readBuf].forEach(b => b.destroy());
    return result;
  }

  async softmax(input) {
    const n = input.length;
    const bufIn = this.createBuffer(input);
    const bufOut = this.createOutputBuffer(n);
    const lenBuf = this.createBuffer(new Uint32Array([n]), GPUBufferUsage.UNIFORM);

    const bindGroup = this.device.createBindGroup({
      layout: this.pipelines.softmax.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: bufIn } },
        { binding: 1, resource: { buffer: bufOut } },
        { binding: 2, resource: { buffer: lenBuf } },
      ],
    });

    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.pipelines.softmax);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(1);
    pass.end();

    const readBuf = this.createReadBuffer(n);
    encoder.copyBufferToBuffer(bufOut, 0, readBuf, 0, n * 4);
    this.device.queue.submit([encoder.finish()]);

    await readBuf.mapAsync(GPUMapMode.READ);
    const result = new Float32Array(readBuf.getMappedRange()).slice();
    readBuf.unmap();

    [bufIn, bufOut, lenBuf, readBuf].forEach(b => b.destroy());
    return result;
  }

  async rmsnorm(input) {
    const n = input.length;
    const bufIn = this.createBuffer(input);
    const bufOut = this.createOutputBuffer(n);
    const lenBuf = this.createBuffer(new Uint32Array([n]), GPUBufferUsage.UNIFORM);

    const bindGroup = this.device.createBindGroup({
      layout: this.pipelines.rmsnorm.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: bufIn } },
        { binding: 1, resource: { buffer: bufOut } },
        { binding: 2, resource: { buffer: lenBuf } },
      ],
    });

    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.pipelines.rmsnorm);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(1);
    pass.end();

    const readBuf = this.createReadBuffer(n);
    encoder.copyBufferToBuffer(bufOut, 0, readBuf, 0, n * 4);
    this.device.queue.submit([encoder.finish()]);

    await readBuf.mapAsync(GPUMapMode.READ);
    const result = new Float32Array(readBuf.getMappedRange()).slice();
    readBuf.unmap();

    [bufIn, bufOut, lenBuf, readBuf].forEach(b => b.destroy());
    return result;
  }

  /**
   * Benchmark: run matmul N times and return avg time
   */
  async benchmark(M = 64, N = 64, K = 64, iterations = 100) {
    const a = new Float32Array(M * K).map(() => Math.random());
    const b = new Float32Array(N * K).map(() => Math.random());

    // Warmup
    await this.matmul(a, b, M, N, K);

    const t0 = performance.now();
    for (let i = 0; i < iterations; i++) {
      await this.matmul(a, b, M, N, K);
    }
    const t1 = performance.now();

    return {
      avgMs: (t1 - t0) / iterations,
      totalMs: t1 - t0,
      iterations,
      dims: `${M}x${K} @ ${K}x${N}`,
    };
  }

  isAvailable() { return this.available; }
}
