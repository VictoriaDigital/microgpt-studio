/**
 * Three.js 3D Neural Network Visualization
 * Shows the actual GPT architecture with all neurons + weight visualization.
 */
import * as THREE from 'three';

const COLORS = {
  bg: 0x0a0a0f,
  embedding: 0x818cf8,
  attention: 0xf59e0b,
  mlp: 0x34d399,
  output: 0xf87171,
  connection: 0x3a3a6e,
  activeConn: 0x818cf8,
  particle: 0x818cf8,
  positiveWeight: 0x34d399,
  negativeWeight: 0xf87171,
};

export class BrainViz {
  constructor(container) {
    this.container = container;
    this.scene = null;
    this.camera = null;
    this.renderer = null;
    this.nodes = [];
    this.connections = [];
    this.particles = [];
    this.animating = false;
    this.clock = new THREE.Clock();
    this.loss = 4.0;
    this.showWeights = false;

    // Camera control state
    this.cameraDistance = 18;
    this.cameraAngleX = 0;
    this.cameraAngleY = 0.3;
    this.isDragging = false;
    this.lastMouse = { x: 0, y: 0 };
    this.targetDistance = 18;
    this.targetAngleX = 0;
    this.targetAngleY = 0.3;
  }

  init() {
    const w = this.container.clientWidth;
    const h = this.container.clientHeight;

    this.scene = new THREE.Scene();
    this.scene.fog = new THREE.FogExp2(COLORS.bg, 0.015);

    this.camera = new THREE.PerspectiveCamera(50, w / h, 0.1, 200);
    this.updateCamera();

    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setSize(w, h);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setClearColor(COLORS.bg);
    this.container.appendChild(this.renderer.domElement);

    // Lights — brighter for better visibility
    const ambient = new THREE.AmbientLight(0x606080, 0.8);
    this.scene.add(ambient);
    const point1 = new THREE.PointLight(0x818cf8, 1.5, 50);
    point1.position.set(0, 8, 10);
    this.scene.add(point1);
    const point2 = new THREE.PointLight(0x34d399, 0.8, 40);
    point2.position.set(-5, -3, 8);
    this.scene.add(point2);

    this.buildNetwork();
    this.setupControls();

    window.addEventListener('resize', () => this.resize());
    this.animating = true;
    this.animate();
  }

  setupControls() {
    const el = this.renderer.domElement;

    // Drag to rotate
    el.addEventListener('mousedown', (e) => {
      this.isDragging = true;
      this.lastMouse = { x: e.clientX, y: e.clientY };
    });

    el.addEventListener('mousemove', (e) => {
      if (!this.isDragging) return;
      const dx = e.clientX - this.lastMouse.x;
      const dy = e.clientY - this.lastMouse.y;
      this.targetAngleX += dx * 0.005;
      this.targetAngleY = Math.max(-1.2, Math.min(1.2, this.targetAngleY + dy * 0.005));
      this.lastMouse = { x: e.clientX, y: e.clientY };
    });

    el.addEventListener('mouseup', () => { this.isDragging = false; });
    el.addEventListener('mouseleave', () => { this.isDragging = false; });

    // Scroll to zoom
    el.addEventListener('wheel', (e) => {
      e.preventDefault();
      this.targetDistance = Math.max(5, Math.min(40, this.targetDistance + e.deltaY * 0.02));
    }, { passive: false });

    // Touch support
    let lastTouch = null;
    let lastTouchDist = 0;
    el.addEventListener('touchstart', (e) => {
      if (e.touches.length === 1) {
        lastTouch = { x: e.touches[0].clientX, y: e.touches[0].clientY };
      } else if (e.touches.length === 2) {
        lastTouchDist = Math.hypot(
          e.touches[0].clientX - e.touches[1].clientX,
          e.touches[0].clientY - e.touches[1].clientY
        );
      }
    });
    el.addEventListener('touchmove', (e) => {
      e.preventDefault();
      if (e.touches.length === 1 && lastTouch) {
        const dx = e.touches[0].clientX - lastTouch.x;
        const dy = e.touches[0].clientY - lastTouch.y;
        this.targetAngleX += dx * 0.005;
        this.targetAngleY = Math.max(-1.2, Math.min(1.2, this.targetAngleY + dy * 0.005));
        lastTouch = { x: e.touches[0].clientX, y: e.touches[0].clientY };
      } else if (e.touches.length === 2) {
        const dist = Math.hypot(
          e.touches[0].clientX - e.touches[1].clientX,
          e.touches[0].clientY - e.touches[1].clientY
        );
        this.targetDistance = Math.max(5, Math.min(40, this.targetDistance - (dist - lastTouchDist) * 0.05));
        lastTouchDist = dist;
      }
    }, { passive: false });
  }

  updateCamera() {
    // Smooth interpolation
    this.cameraDistance += (this.targetDistance - this.cameraDistance) * 0.08;
    this.cameraAngleX += (this.targetAngleX - this.cameraAngleX) * 0.08;
    this.cameraAngleY += (this.targetAngleY - this.cameraAngleY) * 0.08;

    this.camera.position.set(
      Math.sin(this.cameraAngleX) * Math.cos(this.cameraAngleY) * this.cameraDistance,
      Math.sin(this.cameraAngleY) * this.cameraDistance,
      Math.cos(this.cameraAngleX) * Math.cos(this.cameraAngleY) * this.cameraDistance,
    );
    this.camera.lookAt(0, 0, 0);
  }

  buildNetwork() {
    // Actual GPT architecture neuron counts:
    // vocab_size=56, n_embd=16, n_head=4, head_dim=4, mlp_hidden=64
    const layers = [
      { name: 'Token Embed', x: -8, count: 56, color: COLORS.embedding, size: 0.06, spacing: 0.18 },
      { name: 'Pos Embed',   x: -6, count: 16, color: COLORS.embedding, size: 0.1, spacing: 0.3 },
      { name: 'RMSNorm',     x: -4.5, count: 16, color: 0x9ca3af, size: 0.08, spacing: 0.3 },
      { name: 'Q',           x: -3, count: 16, color: COLORS.attention, size: 0.1, spacing: 0.3 },
      { name: 'K',           x: -2, count: 16, color: COLORS.attention, size: 0.1, spacing: 0.3 },
      { name: 'V',           x: -1, count: 16, color: COLORS.attention, size: 0.1, spacing: 0.3 },
      { name: 'Heads',       x: 0.5, count: 4, color: 0xfbbf24, size: 0.25, spacing: 1.2 },
      { name: 'Attn Out',    x: 2, count: 16, color: COLORS.attention, size: 0.1, spacing: 0.3 },
      { name: 'MLP Up',      x: 4, count: 64, color: COLORS.mlp, size: 0.04, spacing: 0.08 },
      { name: 'ReLU',        x: 5.5, count: 64, color: 0xfb923c, size: 0.04, spacing: 0.08 },
      { name: 'MLP Down',    x: 7, count: 16, color: COLORS.mlp, size: 0.1, spacing: 0.3 },
      { name: 'Output',      x: 9, count: 56, color: COLORS.output, size: 0.06, spacing: 0.18 },
    ];

    layers.forEach((layer, li) => {
      const layerNodes = [];
      for (let i = 0; i < layer.count; i++) {
        const y = (i - layer.count / 2) * layer.spacing;
        const z = (Math.sin(i * 1.7 + li * 0.9) * 0.3);

        const geometry = new THREE.SphereGeometry(layer.size, 10, 6);
        const material = new THREE.MeshPhongMaterial({
          color: layer.color,
          emissive: layer.color,
          emissiveIntensity: 0.35,
          transparent: true,
          opacity: 0.85,
        });
        const mesh = new THREE.Mesh(geometry, material);
        mesh.position.set(layer.x, y, z);
        mesh.userData = { layer: li, index: i, baseColor: layer.color, glow: 0 };
        this.scene.add(mesh);
        layerNodes.push(mesh);
      }
      this.nodes.push(layerNodes);
    });

    // Connections — sparse but representative
    for (let li = 0; li < layers.length - 1; li++) {
      const from = this.nodes[li];
      const to = this.nodes[li + 1];

      // More connections for small layers, fewer for large
      const density = Math.min(60, Math.max(8, Math.floor(
        Math.sqrt(from.length * to.length) * 0.8
      )));

      for (let c = 0; c < density; c++) {
        const fi = Math.floor(Math.random() * from.length);
        const ti = Math.floor(Math.random() * to.length);

        const geometry = new THREE.BufferGeometry().setFromPoints([
          from[fi].position, to[ti].position
        ]);
        const material = new THREE.LineBasicMaterial({
          color: COLORS.connection,
          transparent: true,
          opacity: 0.25,
        });
        const line = new THREE.Line(geometry, material);
        line.userData = { fromLayer: li, toLayer: li + 1 };
        this.scene.add(line);
        this.connections.push(line);
      }
    }

    // Floating particles
    const pCount = 300;
    const positions = new Float32Array(pCount * 3);
    for (let i = 0; i < pCount; i++) {
      positions[i * 3] = (Math.random() - 0.5) * 22;
      positions[i * 3 + 1] = (Math.random() - 0.5) * 14;
      positions[i * 3 + 2] = (Math.random() - 0.5) * 6;
    }
    const pGeo = new THREE.BufferGeometry();
    pGeo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    const pMat = new THREE.PointsMaterial({
      color: COLORS.particle,
      size: 0.04,
      transparent: true,
      opacity: 0.3,
    });
    this.particleSystem = new THREE.Points(pGeo, pMat);
    this.scene.add(this.particleSystem);

    // Layer labels
    layers.forEach((layer, li) => {
      const canvas = document.createElement('canvas');
      canvas.width = 192;
      canvas.height = 40;
      const ctx = canvas.getContext('2d');
      ctx.fillStyle = '#b0b8cc';
      ctx.font = 'bold 16px monospace';
      ctx.textAlign = 'center';
      ctx.fillText(layer.name, 96, 16);
      ctx.fillStyle = '#6b7280';
      ctx.font = '12px monospace';
      ctx.fillText(`${layer.count} neurons`, 96, 34);
      const texture = new THREE.CanvasTexture(canvas);
      const spriteMat = new THREE.SpriteMaterial({ map: texture, transparent: true, opacity: 0.8 });
      const sprite = new THREE.Sprite(spriteMat);
      const maxY = layer.count * layer.spacing / 2;
      sprite.position.set(layer.x, -maxY - 0.6, 0);
      sprite.scale.set(2, 0.4, 1);
      this.scene.add(sprite);
    });
  }

  onTrainStep(step, loss) {
    this.loss = loss;
    // Activate layers in sequence to simulate forward pass
    const layerIndex = step % this.nodes.length;
    this.activateLayer(layerIndex);
  }

  activateLayer(li) {
    if (li >= this.nodes.length) return;
    this.nodes[li].forEach(node => {
      node.userData.glow = 1.0;
    });
    this.connections.forEach(conn => {
      if (conn.userData.fromLayer === li) {
        conn.material.opacity = 0.7;
        conn.material.color.setHex(COLORS.activeConn);
      }
    });
  }

  setLoss(loss) { this.loss = loss; }

  animate() {
    if (!this.animating) return;
    requestAnimationFrame(() => this.animate());

    const dt = this.clock.getDelta();
    const t = this.clock.getElapsedTime();

    this.updateCamera();

    const lossIntensity = Math.max(0, Math.min(1, (this.loss - 1.5) / 2.5));

    // Node animations
    this.nodes.forEach((layerNodes, li) => {
      layerNodes.forEach((node, ni) => {
        // Gentle float
        node.position.y += Math.sin(t * 1.2 + ni * 0.5 + li * 1.1) * 0.002;
        node.position.z += Math.cos(t * 0.8 + ni * 0.3) * 0.001 * lossIntensity;

        // Glow decay
        if (node.userData.glow > 0) {
          node.userData.glow *= 0.93;
          const mat = node.material;
          mat.emissiveIntensity = 0.35 + node.userData.glow * 0.65;
          mat.opacity = 0.85 + node.userData.glow * 0.15;
          if (node.userData.glow < 0.02) {
            node.userData.glow = 0;
            mat.emissiveIntensity = 0.35;
            mat.opacity = 0.85;
          }
        }

        // Subtle pulse
        const scale = 1 + Math.sin(t * 1.5 + ni) * 0.03 * lossIntensity;
        node.scale.setScalar(scale);
      });
    });

    // Connection decay
    this.connections.forEach(conn => {
      if (conn.material.opacity > 0.25) {
        conn.material.opacity *= 0.97;
        if (conn.material.opacity < 0.26) {
          conn.material.opacity = 0.25;
          conn.material.color.setHex(COLORS.connection);
        }
      }
    });

    // Particles
    const positions = this.particleSystem.geometry.attributes.position.array;
    for (let i = 0; i < positions.length; i += 3) {
      positions[i] += Math.sin(t * 0.5 + i) * 0.001;
      positions[i + 1] += Math.cos(t * 0.4 + i * 0.7) * 0.001;
      if (positions[i] > 11) positions[i] = -11;
      if (positions[i] < -11) positions[i] = 11;
    }
    this.particleSystem.geometry.attributes.position.needsUpdate = true;
    this.particleSystem.rotation.y = t * 0.01;

    this.renderer.render(this.scene, this.camera);
  }

  resize() {
    const w = this.container.clientWidth;
    const h = this.container.clientHeight;
    if (w === 0 || h === 0) return;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }

  destroy() {
    this.animating = false;
    if (this.renderer) {
      this.renderer.dispose();
      this.container.removeChild(this.renderer.domElement);
    }
  }
}
