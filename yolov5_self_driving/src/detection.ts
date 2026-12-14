import * as ort from "onnxruntime-web";

export type Detection = {
  id: string;
  className: string;
  confidence: number;
  bbox: [number, number, number, number];
  trackId?: number;
};

export type FrameResult = {
  frame: number;
  timestamp: number;
  detections: Detection[];
};

export type CocoCategory = { id: number; name: string };

export const COCO_CLASSES: CocoCategory[] = [
  "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
  "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
  "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
  "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
  "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
  "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
  "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
  "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
  "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
  "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
  "toothbrush"
].map((name, index) => ({ id: index, name }));

let sessionPromise: Promise<ort.InferenceSession> | null = null;

export async function loadModel(onStatus?: (status: string) => void) {
  if (!sessionPromise) {
    ort.env.wasm.wasmPaths = "/models/";
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;
    onStatus?.("Initializing YOLOv5n model");
    sessionPromise = ort.InferenceSession.create("/models/yolov5n.onnx", {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
  }
  return sessionPromise;
}

function letterbox(sourceWidth: number, sourceHeight: number, size = 640) {
  const scale = Math.min(size / sourceWidth, size / sourceHeight);
  const scaledWidth = Math.round(sourceWidth * scale);
  const scaledHeight = Math.round(sourceHeight * scale);
  const padX = Math.floor((size - scaledWidth) / 2);
  const padY = Math.floor((size - scaledHeight) / 2);
  return { scale, scaledWidth, scaledHeight, padX, padY };
}

function float32ToFloat16(value: number) {
  const float = new Float32Array([value]);
  const bytes = new Uint32Array(float.buffer)[0];
  const sign = (bytes >>> 16) & 0x8000;
  let exponent = (bytes >>> 23) & 0xff;
  let mantissa = bytes & 0x7fffff;
  if (exponent === 255) {
    return sign | (mantissa ? 0x7e00 : 0x7c00);
  }
  exponent = exponent - 127 + 15;
  if (exponent >= 31) return sign | 0x7c00;
  if (exponent <= 0) {
    if (exponent < -10) return sign;
    mantissa = (mantissa | 0x800000) >> (1 - exponent);
    return sign | (mantissa >> 13);
  }
  return sign | (exponent << 10) | (mantissa >> 13);
}

export async function prepareImageTensor(source: CanvasImageSource, width: number, height: number) {
  const canvas = document.createElement("canvas");
  canvas.width = 640;
  canvas.height = 640;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("Canvas 2D is unavailable.");

  const layout = letterbox(width, height);
  ctx.fillStyle = "#7f7f7f";
  ctx.fillRect(0, 0, 640, 640);
  ctx.drawImage(source, layout.padX, layout.padY, layout.scaledWidth, layout.scaledHeight);

  const pixels = ctx.getImageData(0, 0, 640, 640).data;
  const float = new Uint16Array(3 * 640 * 640);
  for (let i = 0, p = 0; i < pixels.length; i += 4, p++) {
    float[p] = float32ToFloat16(pixels[i] / 255);
    float[640 * 640 + p] = float32ToFloat16(pixels[i + 1] / 255);
    float[2 * 640 * 640 + p] = float32ToFloat16(pixels[i + 2] / 255);
  }
  return { tensor: new ort.Tensor("float16", float, [1, 3, 640, 640]), layout };
}

function iou(a: [number, number, number, number], b: [number, number, number, number]) {
  const x1 = Math.max(a[0], b[0]);
  const y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[2], b[2]);
  const y2 = Math.min(a[3], b[3]);
  const intersection = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
  const areaB = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
  return intersection / (areaA + areaB - intersection || 1);
}

function nms(detections: Detection[], threshold = 0.45) {
  const selected: Detection[] = [];
  for (const detection of [...detections].sort((a, b) => b.confidence - a.confidence)) {
    if (selected.every((item) => item.className !== detection.className || iou(item.bbox, detection.bbox) < threshold)) {
      selected.push(detection);
    }
  }
  return selected;
}

export async function detectSource(
  source: CanvasImageSource,
  sourceWidth: number,
  sourceHeight: number,
  confidenceThreshold: number,
) {
  const session = await loadModel();
  const { tensor, layout } = await prepareImageTensor(source, sourceWidth, sourceHeight);
  const output = await session.run({ images: tensor });
  const first = Object.values(output)[0];
  if (!first) throw new Error("The model returned no detections.");

  const data = first.data as Float32Array | Int32Array;
  const candidates: Detection[] = [];
  const dims = [...first.dims];
  let rows: number;
  let cols: number;
  let rowMajor: boolean;
  if (dims.length === 3 && dims[1] < dims[2]) {
    // YOLOv5 exports may use [batch, attributes, anchors].
    rows = dims[2];
    cols = dims[1];
    rowMajor = false;
  } else {
    // Standard [batch, candidates, attributes] YOLOv5 export.
    rows = dims[1];
    cols = dims[2];
    rowMajor = true;
  }
  if (cols < 6) throw new Error("Unsupported ONNX output tensor shape.");

  for (let i = 0; i < rows; i++) {
    const offset = rowMajor ? i * cols : i;
    const valueAt = (attributeIndex: number) => rowMajor
      ? Number(data[offset + attributeIndex])
      : Number(data[attributeIndex * rows + offset]);
    const confidenceScores = [];
    for (let c = 5; c < cols; c++) confidenceScores.push(valueAt(c));
    let classId = 0;
    let classConfidence = confidenceScores[0];
    for (let c = 1; c < confidenceScores.length; c++) {
      if (confidenceScores[c] > classConfidence) {
        classConfidence = confidenceScores[c];
        classId = c;
      }
    }
    const confidence = valueAt(4) * classConfidence;
    if (confidence < confidenceThreshold) continue;

    const cx = valueAt(0);
    const cy = valueAt(1);
    const bw = valueAt(2);
    const bh = valueAt(3);
    const x1 = (cx - bw / 2 - layout.padX) / layout.scale;
    const y1 = (cy - bh / 2 - layout.padY) / layout.scale;
    const x2 = (cx + bw / 2 - layout.padX) / layout.scale;
    const y2 = (cy + bh / 2 - layout.padY) / layout.scale;
    const className = COCO_CLASSES[classId]?.name ?? `Class ${classId}`;
    candidates.push({
      id: `${classId}-${i}-${Math.random().toString(36).slice(2, 7)}`,
      className,
      confidence,
      bbox: [
        Math.max(0, x1),
        Math.max(0, y1),
        Math.min(sourceWidth, x2),
        Math.min(sourceHeight, y2),
      ],
    });
  }
  return nms(candidates);
}

export function updateTracks(previous: Detection[], current: Detection[], threshold = 0.3) {
  const center = (box: [number, number, number, number]) => ({
    x: (box[0] + box[2]) / 2,
    y: (box[1] + box[3]) / 2,
  });
  const usedIds = new Set<number>();
  const nextIds = new Set(previous.map((item) => item.trackId).filter((id): id is number => id !== undefined));
  let nextTrackId = nextIds.size ? Math.max(...nextIds) + 1 : 1;

  return current.map((item) => {
    let bestId: number | undefined;
    let bestScore = threshold;
    for (const previousItem of previous) {
      if (previousItem.trackId === undefined || usedIds.has(previousItem.trackId)) continue;
      if (previousItem.className !== item.className) continue;
      const overlap = iou(previousItem.bbox, item.bbox);
      const previousCenter = center(previousItem.bbox);
      const currentCenter = center(item.bbox);
      const distance = Math.hypot(previousCenter.x - currentCenter.x, previousCenter.y - currentCenter.y);
      const previousArea = Math.max(1, (previousItem.bbox[2] - previousItem.bbox[0]) * (previousItem.bbox[3] - previousItem.bbox[1]));
      const distanceScore = Math.max(0, 1 - distance / Math.sqrt(previousArea));
      const score = overlap * 0.75 + distanceScore * 0.25;
      if (score > bestScore) {
        bestScore = score;
        bestId = previousItem.trackId;
      }
    }
    if (bestId === undefined) {
      bestId = nextTrackId++;
    }
    usedIds.add(bestId);
    return { ...item, trackId: bestId };
  });
}
