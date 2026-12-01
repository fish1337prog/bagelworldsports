// Bagelworld Sports — browser pose-tracking bridge.
//
// Owns the webcam (getUserMedia) and MediaPipe Pose Landmarker. Unity never talks to MediaPipe
// directly: it pulls the latest result each frame through Assets/Plugins/WebGL/BagelTracking.jslib,
// which copies `BagelTracking.buffer` straight into the Unity heap (no JSON, no SendMessage,
// no per-frame allocations).
//
// Inference is driven by new camera frames (requestVideoFrameCallback), not by Unity's render
// loop, so tracking rate and render rate are independent.
//
// Buffer layout (Float32, keep in sync with WebGLPoseProvider.cs):
//   [0] sequence number (increments per inference result)
//   [1] capture timestamp (ms since tracking started)
//   [2] status code (see STATUS)
//   [3] pose present (0/1)
//   [4] video width    [5] video height
//   [6] last inference time (ms)   [7] measured detection rate (Hz)
//   [8 .. 8+33*5)    image landmarks: x, y, z, visibility, presence   (raw MediaPipe convention)
//   [173 .. 173+33*3) world landmarks: x, y, z in metres, hip-centred  (raw MediaPipe convention)

import { FilesetResolver, PoseLandmarker } from "./vendor/vision_bundle.mjs";

const LANDMARKS = 33;
const HEADER = 8;
const IMAGE_OFFSET = HEADER;
const WORLD_OFFSET = HEADER + LANDMARKS * 5;
const BUFFER_FLOATS = WORLD_OFFSET + LANDMARKS * 3; // 272

export const STATUS = Object.freeze({
  Idle: 0,
  RequestingCamera: 1,
  LoadingModel: 2,
  Running: 3,
  PermissionDenied: -1,
  NoCamera: -2,
  CameraBusy: -3,
  ModelLoadFailed: -4,
  Unsupported: -5,
  CameraDisconnected: -6,
  InsecureContext: -7,
});

const MODEL_PATHS = {
  lite: "tracking/vendor/models/pose_landmarker_lite.task",
  full: "tracking/vendor/models/pose_landmarker_full.task",
};
const WASM_PATH = "tracking/vendor/wasm";

class BagelTrackingBridge {
  constructor() {
    this.buffer = new Float32Array(BUFFER_FLOATS);
    this.status = STATUS.Idle;
    this.message = "";
    this.video = null;
    this.stream = null;
    this.landmarker = null;
    this.modelVariant = null;
    this.delegate = null;
    this._fileset = null;
    this._loading = null;
    this._running = false;
    this._lastVideoTime = -1;
    this._lastTimestamp = 0;
    this._rateWindow = [];
    this._targetIntervalMs = 1000 / 30;
    this._lastDetectAt = 0;
    this._epoch = performance.now();
    this._loop = this._loop.bind(this);
    this.buffer[2] = this.status;

    document.addEventListener("visibilitychange", () => {
      // Browsers throttle hidden tabs anyway; make sure we resume cleanly when visible again.
      if (!document.hidden && this._running) this._schedule();
    });
  }

  /** Environment checks that do not need a permission prompt. Returns null when OK. */
  static checkSupport() {
    if (!window.isSecureContext) return { status: STATUS.InsecureContext, message: "The camera only works over HTTPS or on localhost." };
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia)
      return { status: STATUS.Unsupported, message: "This browser cannot access a webcam." };
    if (typeof WebAssembly !== "object") return { status: STATUS.Unsupported, message: "This browser does not support WebAssembly." };
    return null;
  }

  _setStatus(status, message = "") {
    this.status = status;
    this.message = message;
    this.buffer[2] = status;
    if (status !== STATUS.Running) this.buffer[3] = 0;
    console.info(`[BagelTracking] status=${status} ${message}`);
  }

  /** Downloads WASM + model without touching the camera. Safe to call repeatedly. */
  preload(variant = "lite") {
    if (this.landmarker && this.modelVariant === variant) return Promise.resolve();
    if (this._loading && this._loadingVariant === variant) return this._loading;
    this._loadingVariant = variant;
    this._loading = (async () => {
      this._fileset ??= await FilesetResolver.forVisionTasks(WASM_PATH);
      const make = (delegate) =>
        PoseLandmarker.createFromOptions(this._fileset, {
          baseOptions: { modelAssetPath: MODEL_PATHS[variant] ?? MODEL_PATHS.lite, delegate },
          runningMode: "VIDEO",
          numPoses: 1,
          minPoseDetectionConfidence: 0.5,
          minPosePresenceConfidence: 0.5,
          minTrackingConfidence: 0.5,
          outputSegmentationMasks: false,
        });
      let landmarker;
      try {
        landmarker = await make("GPU");
        this.delegate = "GPU";
      } catch (gpuErr) {
        console.warn("[BagelTracking] GPU delegate unavailable, falling back to CPU", gpuErr);
        landmarker = await make("CPU");
        this.delegate = "CPU";
      }
      this.landmarker?.close();
      this.landmarker = landmarker;
      this.modelVariant = variant;
      this._lastTimestamp = 0;
    })().finally(() => {
      this._loading = null;
    });
    return this._loading;
  }

  /** Requests the camera (shows the browser permission prompt) and starts tracking. */
  async start(variant = "lite", targetFps = 30) {
    const unsupported = BagelTrackingBridge.checkSupport();
    if (unsupported) {
      this._setStatus(unsupported.status, unsupported.message);
      return false;
    }
    this._targetIntervalMs = 1000 / Math.max(10, Math.min(60, targetFps));
    if (this._running && this.modelVariant === variant) return true;

    try {
      if (!this.stream || !this.stream.active) {
        this._setStatus(STATUS.RequestingCamera, "Waiting for camera permission…");
        this.stream = await navigator.mediaDevices.getUserMedia({
          audio: false,
          video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30, max: 60 }, facingMode: "user" },
        });
        const track = this.stream.getVideoTracks()[0];
        track.addEventListener("ended", () => {
          this._running = false;
          this._setStatus(STATUS.CameraDisconnected, "The camera was disconnected.");
        });
        this._attachVideo();
        await this.video.play();
      }
    } catch (err) {
      this._setStatus(...mapCameraError(err));
      return false;
    }

    try {
      this._setStatus(STATUS.LoadingModel, "Loading body tracking…");
      await this.preload(variant);
    } catch (err) {
      console.error("[BagelTracking] model load failed", err);
      this._setStatus(STATUS.ModelLoadFailed, "Body tracking failed to load. Check your connection and try again.");
      return false;
    }

    this.buffer[4] = this.video.videoWidth;
    this.buffer[5] = this.video.videoHeight;
    this._running = true;
    this._lastVideoTime = -1;
    // Timestamps are sent as float32, so keep them small (relative to this start) to stay precise.
    this._epoch = performance.now();
    this._setStatus(STATUS.Running, `Tracking (${this.modelVariant}, ${this.delegate})`);
    this._schedule();
    return true;
  }

  /** Stops tracking and releases the camera (turns off the webcam light). */
  stop() {
    this._running = false;
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = null;
    if (this.video) this.video.srcObject = null;
    this._setStatus(STATUS.Idle, "");
  }

  _attachVideo() {
    if (!this.video) {
      const v = document.createElement("video");
      v.setAttribute("playsinline", "");
      v.muted = true;
      v.autoplay = true;
      // Kept in the DOM (some browsers throttle detached video) but invisible.
      v.style.cssText = "position:fixed;left:0;top:0;width:2px;height:2px;opacity:0;pointer-events:none;";
      document.body.appendChild(v);
      this.video = v;
    }
    this.video.srcObject = this.stream;
  }

  _schedule() {
    if (!this._running || !this.video) return;
    if (this.video.requestVideoFrameCallback) this.video.requestVideoFrameCallback(this._loop);
    else requestAnimationFrame(this._loop);
  }

  _loop() {
    if (!this._running) return;
    const now = performance.now();
    const v = this.video;
    if (v.readyState >= 2 && v.currentTime !== this._lastVideoTime && now - this._lastDetectAt >= this._targetIntervalMs - 2) {
      this._lastVideoTime = v.currentTime;
      this._lastDetectAt = now;
      // detectForVideo requires strictly increasing timestamps.
      const ts = Math.max(now, this._lastTimestamp + 1);
      this._lastTimestamp = ts;
      try {
        const t0 = performance.now();
        const result = this.landmarker.detectForVideo(v, ts);
        this._write(result, ts, performance.now() - t0);
      } catch (err) {
        console.error("[BagelTracking] inference error", err);
      }
    }
    this._schedule();
  }

  _write(result, timestamp, inferenceMs) {
    const b = this.buffer;
    const pose = result.landmarks && result.landmarks[0];
    const world = result.worldLandmarks && result.worldLandmarks[0];
    const has = !!(pose && world && pose.length === LANDMARKS && world.length === LANDMARKS);

    this._rateWindow.push(timestamp);
    while (this._rateWindow.length > 1 && timestamp - this._rateWindow[0] > 1000) this._rateWindow.shift();

    b[1] = timestamp - this._epoch;
    b[3] = has ? 1 : 0;
    b[4] = this.video.videoWidth;
    b[5] = this.video.videoHeight;
    b[6] = inferenceMs;
    b[7] = this._rateWindow.length > 1 ? ((this._rateWindow.length - 1) * 1000) / (timestamp - this._rateWindow[0]) : 0;
    if (has) {
      for (let i = 0; i < LANDMARKS; i++) {
        const p = pose[i];
        const o = IMAGE_OFFSET + i * 5;
        b[o] = p.x;
        b[o + 1] = p.y;
        b[o + 2] = p.z;
        b[o + 3] = p.visibility ?? 0;
        b[o + 4] = p.presence ?? p.visibility ?? 0;
        const w = world[i];
        const ow = WORLD_OFFSET + i * 3;
        b[ow] = w.x;
        b[ow + 1] = w.y;
        b[ow + 2] = w.z;
      }
    }
    b[0] = b[0] + 1; // publish last so a reader never sees a half-written frame as "new"
  }
}

function mapCameraError(err) {
  const name = err && err.name;
  switch (name) {
    case "NotAllowedError":
    case "PermissionDeniedError":
      return [STATUS.PermissionDenied, "Camera permission was denied. Allow camera access in the address bar, then try again."];
    case "NotFoundError":
    case "DevicesNotFoundError":
    case "OverconstrainedError":
      return [STATUS.NoCamera, "No webcam was found. Connect a camera and try again."];
    case "NotReadableError":
    case "TrackStartError":
    case "AbortError":
      return [STATUS.CameraBusy, "The camera is being used by another app. Close it and try again."];
    case "SecurityError":
      return [STATUS.InsecureContext, "The camera is blocked on this page. It needs HTTPS or localhost."];
    default:
      console.error("[BagelTracking] camera error", err);
      return [STATUS.NoCamera, "The camera could not be started."];
  }
}

const bridge = new BagelTrackingBridge();
bridge.STATUS = STATUS;
bridge.BUFFER_FLOATS = BUFFER_FLOATS;
bridge.checkSupport = BagelTrackingBridge.checkSupport;
window.BagelTracking = bridge;
window.dispatchEvent(new Event("bageltracking-ready"));
export default bridge;
