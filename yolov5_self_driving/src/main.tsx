import React, { ChangeEvent, DragEvent, useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity, BarChart3, Boxes, Check, ChevronDown, Download, FileImage, FileJson,
  FileSpreadsheet, Gauge, Info, Layers3, Pause, Play, RefreshCw, ScanLine,
  ShieldCheck, Trash2, UploadCloud, Video
} from "lucide-react";
import { detectSource, FrameResult, Detection, loadModel, updateTracks } from "./detection";
import "./styles.css";

type ProcessStatus = "idle" | "processing" | "complete" | "error";

const palette = ["#27d7a3", "#65a6ff", "#ffbe55", "#b78cff", "#ff7e9d", "#62d4ff"];

function formatBytes(bytes: number) {
  if (!bytes) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  const index = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
  return `${(bytes / 1024 ** index).toFixed(index ? 1 : 0)} ${units[index]}`;
}

function downloadBlob(name: string, blob: Blob) {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = name;
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function csvEscape(value: unknown) {
  const text = String(value ?? "");
  return `"${text.replace(/"/g, '""')}"`;
}

function escapeHtml(value: unknown) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

function App() {
  const [file, setFile] = useState<File | null>(null);
  const [mediaUrl, setMediaUrl] = useState("");
  const [mediaKind, setMediaKind] = useState<"image" | "video" | null>(null);
  const [confidence, setConfidence] = useState(0.25);
  const [sampleSeconds, setSampleSeconds] = useState(1);
  const [status, setStatus] = useState<ProcessStatus>("idle");
  const [processStep, setProcessStep] = useState("");
  const [progress, setProgress] = useState(0);
  const [error, setError] = useState("");
  const [imageDetections, setImageDetections] = useState<Detection[]>([]);
  const [frameResults, setFrameResults] = useState<FrameResult[]>([]);
  const [imageSize, setImageSize] = useState({ width: 0, height: 0 });
  const [duration, setDuration] = useState(0);
  const [processingMs, setProcessingMs] = useState(0);
  const [showOverlay, setShowOverlay] = useState(true);
  const [selectedFrame, setSelectedFrame] = useState(0);
  const [analyzedConfidence, setAnalyzedConfidence] = useState<number | null>(null);
  const [recordsPage, setRecordsPage] = useState(0);
  const [dragging, setDragging] = useState(false);
  const imageCanvasRef = useRef<HTMLCanvasElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const videoOverlayRef = useRef<HTMLCanvasElement>(null);
  const lastVideoUiSyncRef = useRef(0);
  const cancelRef = useRef(false);

  useEffect(() => () => {
    if (mediaUrl) URL.revokeObjectURL(mediaUrl);
  }, [mediaUrl]);

  const allDetections = useMemo(
    () => mediaKind === "image"
      ? imageDetections
      : frameResults.flatMap((frame) => frame.detections),
    [mediaKind, imageDetections, frameResults],
  );

  const categoryCounts = useMemo(() => {
    const counts = new Map<string, number>();
    allDetections.forEach((detection) => counts.set(detection.className, (counts.get(detection.className) ?? 0) + 1));
    return [...counts.entries()].sort((a, b) => b[1] - a[1]);
  }, [allDetections]);

  const detectionRows = useMemo(() => mediaKind === "video"
    ? frameResults.flatMap((frame) => frame.detections.map((d) => ({ frame, d })))
    : imageDetections.map((d) => ({ frame: null, d })),
  [mediaKind, frameResults, imageDetections]);
  const recordsPageSize = 50;
  const recordsPageCount = Math.max(1, Math.ceil(detectionRows.length / recordsPageSize));
  const visibleRecords = detectionRows.slice(recordsPage * recordsPageSize, (recordsPage + 1) * recordsPageSize);
  const frameChartResults = useMemo(() => {
    const maxBars = 120;
    if (frameResults.length <= maxBars) return frameResults;
    const stride = Math.ceil(frameResults.length / maxBars);
    return frameResults.filter((_, index) => index % stride === 0);
  }, [frameResults]);

  const uniqueTrackIds = useMemo(() => {
    if (mediaKind !== "video") return 0;
    return new Set(frameResults.flatMap((frame) => frame.detections.map((d) => d.trackId)).filter((id) => id !== undefined)).size;
  }, [mediaKind, frameResults]);

  const uniqueImageCount = imageDetections.length;
  const videoUniqueCounts = useMemo(() => {
    const counts = new Map<string, string>();
    frameResults.forEach((frame) => {
      frame.detections.forEach((d) => {
        if (d.trackId === undefined) return;
        const key = `${d.className}-${d.trackId}`;
        if (!counts.has(key)) counts.set(key, d.className);
      });
    });
    const result = new Map<string, number>();
    for (const name of counts.values()) result.set(name, (result.get(name) ?? 0) + 1);
    return [...result.entries()].sort((a, b) => b[1] - a[1]);
  }, [frameResults]);
  const thresholdUsed = analyzedConfidence ?? confidence;
  const thresholdNeedsApply = analyzedConfidence !== null && analyzedConfidence !== confidence;

  function resetResult() {
    cancelRef.current = true;
    setStatus("idle");
    setError("");
    setProgress(0);
    setProcessStep("");
    setImageDetections([]);
    setFrameResults([]);
    setRecordsPage(0);
    setAnalyzedConfidence(null);
    setDuration(0);
    setProcessingMs(0);
  }

  function acceptFile(nextFile: File) {
    const imageExtension = /\.(jpe?g|png|webp)$/i.test(nextFile.name);
    const videoExtension = /\.(mp4|mov|webm|m4v)$/i.test(nextFile.name);
    const isImage = nextFile.type.startsWith("image/") || imageExtension;
    const isVideo = nextFile.type.startsWith("video/") || videoExtension;
    if ((!isImage && !imageExtension) && (!isVideo && !videoExtension)) {
      if (mediaUrl) URL.revokeObjectURL(mediaUrl);
      setFile(null);
      setMediaUrl("");
      setMediaKind(null);
      setError("Unsupported file. Upload a JPG, PNG, WEBP, MP4, MOV, or WEBM file.");
      setStatus("error");
      return;
    }
    if (nextFile.size > 500 * 1024 * 1024) {
      if (mediaUrl) URL.revokeObjectURL(mediaUrl);
      setFile(null);
      setMediaUrl("");
      setMediaKind(null);
      setError("File exceeds the 500 MB browser processing limit.");
      setStatus("error");
      return;
    }
    resetResult();
    if (mediaUrl) URL.revokeObjectURL(mediaUrl);
    setFile(nextFile);
    setMediaKind(isImage ? "image" : "video");
    setMediaUrl(URL.createObjectURL(nextFile));
  }

  function onFileInput(event: ChangeEvent<HTMLInputElement>) {
    const nextFile = event.target.files?.[0];
    if (nextFile) acceptFile(nextFile);
  }

  function onDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setDragging(false);
    const nextFile = event.dataTransfer.files?.[0];
    if (nextFile) acceptFile(nextFile);
  }

  function removeFile() {
    cancelRef.current = true;
    if (mediaUrl) URL.revokeObjectURL(mediaUrl);
    setFile(null);
    setMediaUrl("");
    setMediaKind(null);
    resetResult();
  }

  function drawImageOverlay(canvas: HTMLCanvasElement, image: HTMLImageElement, detections: Detection[]) {
    canvas.width = image.naturalWidth;
    canvas.height = image.naturalHeight;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!showOverlay) return;
    detections.forEach((detection, index) => {
      const [x1, y1, x2, y2] = detection.bbox;
      const color = palette[index % palette.length];
      ctx.strokeStyle = color;
      ctx.lineWidth = Math.max(2, canvas.width / 320);
      ctx.fillStyle = color;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      const label = `${detection.className} ${(detection.confidence * 100).toFixed(1)}%`;
      ctx.font = `600 ${Math.max(13, canvas.width / 55)}px Inter, sans-serif`;
      const textWidth = ctx.measureText(label).width + 16;
      const labelHeight = Math.max(24, canvas.width / 28);
      ctx.fillRect(x1, Math.max(0, y1 - labelHeight), textWidth, labelHeight);
      ctx.fillStyle = "#07111f";
      ctx.fillText(label, x1 + 8, Math.max(14, y1 - labelHeight / 3));
    });
  }

  useEffect(() => {
    if (status !== "complete" || mediaKind !== "image" || !mediaUrl || !imageCanvasRef.current) return;
    const image = new Image();
    image.onload = () => {
      if (imageCanvasRef.current) drawImageOverlay(imageCanvasRef.current, image, imageDetections);
    };
    image.onerror = () => setError("Could not render the annotated image preview.");
    image.src = mediaUrl;
  }, [status, mediaKind, mediaUrl, imageDetections, showOverlay]);

  async function analyzeImage() {
    if (!file || !mediaUrl) return;
    cancelRef.current = false;
    setRecordsPage(0);
    setStatus("processing");
    setError("");
    setProgress(8);
    setProcessStep("Loading and validating image");
    const started = performance.now();
    try {
      await loadModel(setProcessStep);
      setProgress(35);
      setProcessStep("Running object detection");
      const image = new Image();
      image.decoding = "async";
      image.src = mediaUrl;
      await image.decode();
      setImageSize({ width: image.naturalWidth, height: image.naturalHeight });
      const detections = await detectSource(image, image.naturalWidth, image.naturalHeight, confidence);
      if (cancelRef.current) return;
      setImageDetections(detections);
      setAnalyzedConfidence(confidence);
      setProgress(88);
      setProcessStep("Generating analytics");
      setProgress(100);
      setProcessStep("Analysis complete");
      setProcessingMs(Math.round(performance.now() - started));
      setStatus("complete");
    } catch (caught) {
      setStatus("error");
      setError(caught instanceof Error ? caught.message : "Image analysis failed.");
    }
  }

  async function analyzeVideo() {
    if (!file || !mediaUrl) return;
    cancelRef.current = false;
    setRecordsPage(0);
    setStatus("processing");
    setError("");
    setProgress(5);
    setProcessStep("Loading and validating video");
    const started = performance.now();

    try {
      await loadModel(setProcessStep);
      const video = document.createElement("video");
      video.muted = true;
      video.playsInline = true;
      video.src = mediaUrl;
      await new Promise<void>((resolve, reject) => {
        video.onloadedmetadata = () => resolve();
        video.onerror = () => reject(new Error("The browser could not decode this video."));
      });
      const videoDuration = Number.isFinite(video.duration) ? video.duration : 0;
      setDuration(videoDuration);
      const frameInterval = Math.max(0.25, sampleSeconds);
      const frameCount = videoDuration ? Math.ceil(videoDuration / frameInterval) : 0;
      if (frameCount === 0) throw new Error("The video has no readable duration or frames.");
      const results: FrameResult[] = [];
      let previous: Detection[] = [];

      for (let frameIndex = 0; frameIndex < frameCount; frameIndex++) {
        if (cancelRef.current) return;
        const timestamp = Math.min(frameIndex * frameInterval, videoDuration);
        setProcessStep(`Extracting and detecting frame ${frameIndex + 1} of ${frameCount}`);
        await new Promise<void>((resolve, reject) => {
          if (video.readyState >= 2 && Math.abs(video.currentTime - timestamp) < 0.05) {
            resolve();
            return;
          }
          const timeout = window.setTimeout(() => {
            video.onseeked = null;
            reject(new Error(`Timed out reading video frame at ${timestamp.toFixed(2)} seconds.`));
          }, 15000);
          video.onseeked = () => {
            window.clearTimeout(timeout);
            resolve();
          };
          video.onerror = () => reject(new Error("A video frame could not be read."));
          video.currentTime = timestamp;
        });
        const detections = await detectSource(video, video.videoWidth, video.videoHeight, confidence);
        const tracked = updateTracks(previous, detections);
        previous = tracked;
        results.push({ frame: frameIndex + 1, timestamp, detections: tracked });
        setFrameResults([...results]);
        setProgress(10 + Math.round(((frameIndex + 1) / frameCount) * 86));
        await new Promise((resolve) => setTimeout(resolve, 0));
      }

      setSelectedFrame(0);
      setAnalyzedConfidence(confidence);
      setProgress(100);
      setProcessStep("Tracking and analytics complete");
      setProcessingMs(Math.round(performance.now() - started));
      setStatus("complete");
    } catch (caught) {
      setStatus("error");
      setError(caught instanceof Error ? caught.message : "Video analysis failed.");
    }
  }

  function analyze() {
    if (mediaKind === "image") void analyzeImage();
    if (mediaKind === "video") void analyzeVideo();
  }

  function seekToFrame(index: number) {
    if (mediaKind !== "video" || !videoRef.current || !frameResults[index]) return;
    const frame = frameResults[index];
    setSelectedFrame(index);
    const video = videoRef.current;
    if (Math.abs(video.currentTime - frame.timestamp) > 0.05) {
      video.currentTime = frame.timestamp;
    }
  }

  function syncSelectedFrame(currentTime: number) {
    if (!frameResults.length) return;
    let nearestIndex = 0;
    let nearestDistance = Number.POSITIVE_INFINITY;
    frameResults.forEach((frame, index) => {
      const distance = Math.abs(frame.timestamp - currentTime);
      if (distance < nearestDistance) {
        nearestDistance = distance;
        nearestIndex = index;
      }
    });
    const now = performance.now();
    if (now - lastVideoUiSyncRef.current < 400) return;
    lastVideoUiSyncRef.current = now;
    setSelectedFrame((previous) => previous === nearestIndex ? previous : nearestIndex);
  }

  useEffect(() => {
    if (mediaKind !== "video" || !videoRef.current || !videoOverlayRef.current) return;
    const canvas = videoOverlayRef.current;
    const frame = frameResults[selectedFrame];
    if (!frame) return;
    const video = videoRef.current;
    const draw = () => {
      const width = video.videoWidth || 1280;
      const height = video.videoHeight || 720;
      if (canvas.width !== width) canvas.width = width;
      if (canvas.height !== height) canvas.height = height;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      if (!showOverlay) return;
      frame.detections.forEach((detection, index) => {
        const [x1, y1, x2, y2] = detection.bbox;
        const color = palette[index % palette.length];
        ctx.strokeStyle = color;
        ctx.lineWidth = Math.max(2, canvas.width / 320);
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
        ctx.fillStyle = color;
        ctx.font = `600 ${Math.max(13, canvas.width / 55)}px Inter, sans-serif`;
        const label = `#${detection.trackId ?? "—"} ${detection.className} ${(detection.confidence * 100).toFixed(0)}%`;
        const width = ctx.measureText(label).width + 14;
        const height = Math.max(24, canvas.width / 28);
        ctx.fillRect(x1, Math.max(0, y1 - height), width, height);
        ctx.fillStyle = "#07111f";
        ctx.fillText(label, x1 + 7, Math.max(14, y1 - height / 3));
      });
    };
    video.onloadeddata = draw;
    video.onseeked = draw;
    draw();
  }, [selectedFrame, frameResults, showOverlay, mediaKind]);

  function exportImage() {
    if (mediaKind !== "image" || !mediaUrl) return;
    const canvas = document.createElement("canvas");
    const image = new Image();
    image.onload = () => {
      canvas.width = image.naturalWidth;
      canvas.height = image.naturalHeight;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.drawImage(image, 0, 0);
      imageDetections.forEach((detection, index) => {
        const [x1, y1, x2, y2] = detection.bbox;
        const color = palette[index % palette.length];
        ctx.strokeStyle = color;
        ctx.lineWidth = Math.max(2, canvas.width / 320);
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
        ctx.fillStyle = color;
        ctx.font = `600 ${Math.max(13, canvas.width / 55)}px Inter, sans-serif`;
        const label = `${detection.className} ${(detection.confidence * 100).toFixed(1)}%`;
        const width = ctx.measureText(label).width + 16;
        const height = Math.max(24, canvas.width / 28);
        ctx.fillRect(x1, Math.max(0, y1 - height), width, height);
        ctx.fillStyle = "#07111f";
        ctx.fillText(label, x1 + 8, Math.max(14, y1 - height / 3));
      });
      canvas.toBlob((blob) => {
        if (blob) downloadBlob("visioninsight-annotated-image.png", blob);
      }, "image/png");
    };
    image.src = mediaUrl;
  }

  async function exportVideo() {
    if (mediaKind !== "video" || !mediaUrl || !frameResults.length) return;
    if (!HTMLCanvasElement.prototype.captureStream || typeof MediaRecorder === "undefined") {
      setError("Annotated video export is not supported by this browser.");
      setStatus("error");
      return;
    }
    const video = document.createElement("video");
    video.muted = true;
    video.src = mediaUrl;
    await new Promise<void>((resolve, reject) => {
      video.onloadedmetadata = () => resolve();
      video.onerror = () => reject(new Error("Could not prepare annotated video export."));
    });

    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("Canvas 2D is unavailable.");

    const stream = canvas.captureStream(10);
    const mimeType = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm"]
      .find((type) => MediaRecorder.isTypeSupported(type));
    if (!mimeType) throw new Error("No supported WebM recorder found.");
    const recorder = new MediaRecorder(stream, { mimeType });
    const chunks: Blob[] = [];
    recorder.ondataavailable = (event) => {
      if (event.data.size) chunks.push(event.data);
    };
    const completed = new Promise<Blob>((resolve) => {
      recorder.onstop = () => resolve(new Blob(chunks, { type: mimeType }));
    });
    recorder.start();

    for (const frame of frameResults) {
      await new Promise<void>((resolve, reject) => {
        const timeout = window.setTimeout(() => reject(new Error("Timed out preparing an annotated video frame.")), 15000);
        video.onseeked = () => {
          window.clearTimeout(timeout);
          resolve();
        };
        video.onerror = () => reject(new Error("Could not read an annotated video frame."));
        video.currentTime = Math.min(frame.timestamp, duration);
      });
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      frame.detections.forEach((detection, index) => {
        const [x1, y1, x2, y2] = detection.bbox;
        const color = palette[index % palette.length];
        ctx.strokeStyle = color;
        ctx.lineWidth = Math.max(2, canvas.width / 320);
        ctx.fillStyle = color;
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
        ctx.font = `600 ${Math.max(13, canvas.width / 55)}px Inter, sans-serif`;
        const label = `#${detection.trackId ?? "—"} ${detection.className} ${(detection.confidence * 100).toFixed(0)}%`;
        const width = ctx.measureText(label).width + 14;
        const height = Math.max(24, canvas.width / 28);
        ctx.fillRect(x1, Math.max(0, y1 - height), width, height);
        ctx.fillStyle = "#07111f";
        ctx.fillText(label, x1 + 7, Math.max(14, y1 - height / 3));
      });
      await new Promise((resolve) => window.setTimeout(resolve, 100));
    }
    recorder.stop();
    const blob = await completed;
    stream.getTracks().forEach((track) => track.stop());
    downloadBlob("visioninsight-annotated-video.webm", blob);
  }

  function exportJson() {
    const report = {
      platform: "VisionInsight AI",
      model: "YOLOv5n ONNX",
      confidenceThreshold: thresholdUsed,
      media: file ? { name: file.name, type: file.type, sizeBytes: file.size } : null,
      processedAt: new Date().toISOString(),
      processingDurationMs: processingMs,
      image: mediaKind === "image" ? {
        width: imageSize.width,
        height: imageSize.height,
        detectedObjects: uniqueImageCount,
        categories: Object.fromEntries(categoryCounts),
        detections: imageDetections,
      } : null,
      video: mediaKind === "video" ? {
        durationSeconds: duration,
        sampleIntervalSeconds: sampleSeconds,
        totalFrameLevelDetections: allDetections.length,
        uniqueTrackedObjects: uniqueTrackIds,
        uniqueObjectsByCategory: Object.fromEntries(videoUniqueCounts),
        frameLevelCounts: frameResults.map((frame) => ({
          frame: frame.frame,
          timestampSeconds: frame.timestamp,
          detectionCount: frame.detections.length,
        })),
        frameResults,
      } : null,
    };
    downloadBlob("visioninsight-results.json", new Blob([JSON.stringify(report, null, 2)], { type: "application/json" }));
  }

  function exportCsv() {
    const rows: Array<Array<string | number>> = [
      ["record_type", "frame", "timestamp_seconds", "track_id", "class_name", "confidence", "x1", "y1", "x2", "y2"],
    ];
    rows.push(["summary", "", "", "", "total_frame_level_detections", allDetections.length, "", "", "", ""]);
    rows.push(["summary", "", "", "", mediaKind === "video" ? "unique_tracked_objects" : "detected_objects", mediaKind === "video" ? uniqueTrackIds : uniqueImageCount, "", "", "", ""]);
    if (mediaKind === "video") rows.push(["summary", "", "", "", "processed_frames", frameResults.length, "", "", "", ""]);
    (mediaKind === "video" ? videoUniqueCounts : categoryCounts).forEach(([name, count]) => {
      rows.push(["category", "", "", "", name, count, "", "", "", ""]);
    });
    if (mediaKind === "image") {
      imageDetections.forEach((d) => rows.push(["image", "", "", "", d.className, d.confidence.toFixed(4), d.bbox[0].toFixed(1), d.bbox[1].toFixed(1), d.bbox[2].toFixed(1), d.bbox[3].toFixed(1)]));
    } else {
      frameResults.forEach((frame) => frame.detections.forEach((d) => rows.push(["video", frame.frame, frame.timestamp.toFixed(2), d.trackId ?? "", d.className, d.confidence.toFixed(4), d.bbox[0].toFixed(1), d.bbox[1].toFixed(1), d.bbox[2].toFixed(1), d.bbox[3].toFixed(1)])));
    }
    const csv = rows.map((row) => row.map(csvEscape).join(",")).join("\n");
    downloadBlob("visioninsight-detections.csv", new Blob([csv], { type: "text/csv;charset=utf-8" }));
  }

  function exportSummary() {
    const categoryText = (mediaKind === "video" ? videoUniqueCounts : categoryCounts)
      .map(([name, count]) => `<tr><td>${escapeHtml(name)}</td><td>${Number(count)}</td></tr>`).join("");
    const safeFileName = escapeHtml(file?.name ?? "Media");
    const summary = `<!doctype html><html><head><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data:"><title>VisionInsight Report</title><style>
      body{font-family:Arial,sans-serif;color:#172033;margin:40px}.header{border-bottom:3px solid #19b98a;padding-bottom:20px}
      h1{margin:0}.meta{color:#667085}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:24px 0}
      .card{border:1px solid #dde3ea;border-radius:10px;padding:16px}.card strong{display:block;font-size:28px}
      table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:10px;border-bottom:1px solid #e7ebf0}
      </style></head><body><div class="header"><h1>VisionInsight AI — Detection Report</h1><p class="meta">${safeFileName} · ${escapeHtml(new Date().toLocaleString())}</p></div>
      <div class="grid"><div class="card"><strong>${mediaKind === "video" ? uniqueTrackIds : uniqueImageCount}</strong>${mediaKind === "video" ? "Unique tracked objects" : "Detected objects"}</div>
      <div class="card"><strong>${allDetections.length}</strong>Frame-level detections</div>${mediaKind === "video" ? `<div class="card"><strong>${frameResults.length}</strong>Processed frames</div>` : ""}
      <div class="card"><strong>${(processingMs / 1000).toFixed(2)} s</strong>Processing duration</div></div>
      <h2>Category breakdown</h2><table><thead><tr><th>Class</th><th>Count</th></tr></thead><tbody>${categoryText || "<tr><td colspan=\"2\">No detections</td></tr>"}</tbody></table>
      <h2>Model information</h2><p>Model: YOLOv5n ONNX · Confidence threshold: ${(thresholdUsed * 100).toFixed(0)}%</p></body></html>`;
    downloadBlob("visioninsight-summary-report.html", new Blob([summary], { type: "text/html" }));
  }

  const hasResults = status === "complete";
  const selectedResult = frameResults[selectedFrame];

  return (
    <main>
      <header className="topbar">
        <a className="brand" href="#workspace" aria-label="VisionInsight home">
          <span className="brandMark"><ScanLine size={20} /></span>
          <span><strong>VisionInsight</strong><small>AI Detection Platform</small></span>
        </a>
        <nav>
          <a href="#workspace">Workspace</a>
          <a href="#analytics">Analytics</a>
          <a href="#exports">Exports</a>
        </nav>
        <div className="systemStatus"><span className="liveDot" /> Model ready <span className="divider" /> 640 px</div>
      </header>

      <section className="hero" id="workspace">
        <div>
          <p className="eyebrow"><ShieldCheck size={14} /> Browser-based computer vision</p>
          <h1>See every object.<br /><span>Understand every scene.</span></h1>
          <p className="heroCopy">Run precise object detection and video tracking directly in your browser. Private, fast, and built for real-world analysis.</p>
        </div>
        <div className="heroMetrics">
          <div><strong>80</strong><span>COCO classes</span></div>
          <div><strong>640</strong><span>Inference size</span></div>
          <div><strong>Local</strong><span>Private processing</span></div>
        </div>
      </section>

      <section className="workspaceGrid">
        <aside className="panel uploadPanel">
          <div className="panelHeading"><div><span className="step">01</span><h2>Media input</h2></div></div>
          {!file ? (
            <div
              className={`dropzone ${dragging ? "dragging" : ""}`}
              onDragOver={(event) => { event.preventDefault(); setDragging(true); }}
              onDragLeave={() => setDragging(false)}
              onDrop={onDrop}
              onClick={() => document.getElementById("fileInput")?.click()}
            >
              <input id="fileInput" type="file" onChange={onFileInput} />
              <span className="uploadIcon"><UploadCloud size={26} /></span>
              <strong>Drop image or video here</strong>
              <p>or click to browse</p>
              <small>JPG, PNG, WEBP · MP4, MOV, WEBM · 500 MB max</small>
            </div>
          ) : (
            <div className="fileCard">
              <div className="filePreview">
                {mediaKind === "image" ? <img src={mediaUrl} alt="Uploaded preview" /> : <video src={mediaUrl} muted />}
                <span className="fileKind">{mediaKind === "image" ? <FileImage size={13} /> : <Video size={13} />}{mediaKind}</span>
              </div>
              <div className="fileMeta">
                <strong title={file.name}>{file.name}</strong>
                <span>{formatBytes(file.size)} · {mediaKind === "image" ? "Image" : "Video"}</span>
              </div>
              <button className="iconButton" onClick={removeFile} title="Remove file"><Trash2 size={16} /></button>
            </div>
          )}

          <div className="settings">
            <label>
              <span>Confidence threshold <b>{Math.round(confidence * 100)}%</b></span>
              <input type="range" min="0.1" max="0.9" step="0.05" value={confidence} onChange={(e) => setConfidence(Number(e.target.value))} disabled={status === "processing"} />
              <div className="rangeLabels"><span>10%</span><span>90%</span></div>
              <small className="settingHelp">
                Filters out detections below this confidence. Lower values find more objects but may add false detections; higher values are stricter.
                {thresholdNeedsApply && ` Current results use ${Math.round(thresholdUsed * 100)}%; analyze again to apply ${Math.round(confidence * 100)}%.`}
              </small>
            </label>
            {mediaKind === "video" && (
              <label>
                <span>Frame sampling <b>{sampleSeconds}s</b></span>
                <select value={sampleSeconds} onChange={(e) => setSampleSeconds(Number(e.target.value))} disabled={status === "processing"}>
                  <option value={0.5}>Every 0.5 seconds</option>
                  <option value={1}>Every 1 second</option>
                  <option value={2}>Every 2 seconds</option>
                  <option value={5}>Every 5 seconds</option>
                </select>
              </label>
            )}
          </div>

          <button className="primaryButton" onClick={analyze} disabled={!file || status === "processing"}>
            {status === "processing" ? <><RefreshCw className="spin" size={17} /> Processing</> : <><ScanLine size={17} /> {hasResults ? "Re-analyze" : "Analyze"} {mediaKind ?? "media"}</>}
          </button>
          {status === "processing" && <button className="cancelButton" onClick={() => { cancelRef.current = true; setStatus("idle"); setProcessStep("Processing cancelled"); }}>Cancel processing</button>}
        </aside>

        <section className="panel visualizationPanel">
          <div className="panelHeading visualizationHeading">
            <div><span className="step">02</span><h2>Detection workspace</h2></div>
            {status === "complete" && (
              <button className="toggleOverlay" onClick={() => setShowOverlay((value) => !value)}>
                <span className={showOverlay ? "toggle active" : "toggle"}><span /></span> Overlays
              </button>
            )}
          </div>

          {!file ? (
            <div className="emptyCanvas">
              <div className="emptyGrid" />
              <span><Layers3 size={28} /></span>
              <strong>Waiting for media</strong>
              <p>Upload an image or video to begin analysis</p>
            </div>
          ) : status === "processing" ? (
            <div className="processingCanvas">
              <div className="processingOrb"><Activity size={28} /></div>
              <strong>{processStep}</strong>
              <div className="progressTrack"><span style={{ width: `${progress}%` }} /></div>
              <small>{progress}% complete</small>
            </div>
          ) : status === "error" ? (
            <div className="errorCanvas"><Info size={26} /><strong>Analysis could not complete</strong><p>{error}</p></div>
          ) : (
            <div className="mediaCanvas">
              {mediaKind === "image" ? (
                <div className="imageCompare">
                  <div className="canvasPane">
                    <span className="canvasLabel">Original</span>
                    <img src={mediaUrl} alt="Original upload" />
                  </div>
                  <div className="canvasPane">
                    <span className="canvasLabel">Detection</span>
                    {hasResults ? <canvas ref={imageCanvasRef} /> : <img src={mediaUrl} alt="Awaiting detection" />}
                  </div>
                </div>
              ) : (
                <div className="videoCompare">
                  <video
                    ref={videoRef}
                    src={mediaUrl}
                    controls
                    preload="metadata"
                    onLoadedMetadata={(e) => setDuration(e.currentTarget.duration)}
                    onTimeUpdate={(e) => syncSelectedFrame(e.currentTarget.currentTime)}
                  />
                  {hasResults && <canvas className="videoOverlay" ref={videoOverlayRef} />}
                  {hasResults && selectedResult && (
                    <div className="frameBadge">{selectedResult.timestamp.toFixed(1)}s · Frame {selectedResult.frame}</div>
                  )}
                </div>
              )}
            </div>
          )}

          {mediaKind === "video" && frameResults.length > 0 && (
            <div className="timeline">
              <button className="timelinePlay" onClick={() => seekToFrame((selectedFrame + 1) % frameResults.length)} title="Next frame">
                <Play size={15} />
              </button>
              <input type="range" min={0} max={frameResults.length - 1} value={selectedFrame} onChange={(e) => seekToFrame(Number(e.target.value))} />
              <span>{selectedResult ? `${selectedResult.timestamp.toFixed(1)}s` : "0.0s"} / {duration.toFixed(1)}s</span>
            </div>
          )}
        </section>
      </section>

      {status === "idle" && file && <div className="readyStrip"><Check size={16} /> Media validated and ready for analysis</div>}

      {hasResults && (
        <section className="analytics" id="analytics">
          <div className="sectionHeading">
            <div><p className="eyebrow">Live analysis</p><h2>Detection analytics</h2></div>
            <div className="analysisTime"><Gauge size={15} /> {(processingMs / 1000).toFixed(2)}s processing</div>
          </div>

          <div className="statGrid">
            <article><span className="statIcon green"><Boxes size={18} /></span><div><small>{mediaKind === "video" ? "Unique tracked objects" : "Detected objects"}</small><strong>{mediaKind === "video" ? uniqueTrackIds : uniqueImageCount}</strong></div></article>
            <article><span className="statIcon blue"><Activity size={18} /></span><div><small>Frame-level detections</small><strong>{allDetections.length}</strong></div></article>
            {mediaKind === "video" && <article><span className="statIcon cyan"><Video size={18} /></span><div><small>Processed frames</small><strong>{frameResults.length}</strong></div></article>}
            <article><span className="statIcon amber"><BarChart3 size={18} /></span><div><small>Object categories</small><strong>{mediaKind === "video" ? videoUniqueCounts.length : categoryCounts.length}</strong></div></article>
            <article><span className="statIcon violet"><Gauge size={18} /></span><div><small>Mean confidence</small><strong>{allDetections.length ? `${(allDetections.reduce((sum, d) => sum + d.confidence, 0) / allDetections.length * 100).toFixed(1)}%` : "0%"}</strong></div></article>
          </div>

          <div className="analyticsGrid">
            <article className="panel chartPanel">
              <div className="cardHeading"><div><small>Distribution</small><h3>Objects by category</h3></div><ChevronDown size={16} /></div>
              <div className="barChart">
                {(mediaKind === "video" ? videoUniqueCounts : categoryCounts).map(([name, count], index) => {
                  const max = Math.max(...(mediaKind === "video" ? videoUniqueCounts : categoryCounts).map((item) => item[1]), 1);
                  return <div className="barRow" key={name}><span>{name}</span><div><i style={{ width: `${(count / max) * 100}%`, background: palette[index % palette.length] }} /></div><strong>{count}</strong></div>;
                })}
                {allDetections.length === 0 && <p className="noData">No objects met the confidence threshold.</p>}
              </div>
            </article>

            <article className="panel chartPanel">
              <div className="cardHeading"><div><small>Confidence</small><h3>Detection quality</h3></div><span className="qualityBadge">Measured</span></div>
              <div className="confidenceBands">
                {[
                  { label: "High · 80–100%", min: 0.8, max: 1, color: "#27d7a3" },
                  { label: "Medium · 50–79%", min: 0.5, max: 0.8, color: "#65a6ff" },
                  { label: `Low · ${Math.round(thresholdUsed * 100)}–49%`, min: thresholdUsed, max: 0.5, color: "#ffbe55" },
                ].map((band) => {
                  const count = allDetections.filter((d) => d.confidence >= band.min && d.confidence < band.max).length;
                  const pct = allDetections.length ? (count / allDetections.length) * 100 : 0;
                  return <div className="confidenceRow" key={band.label}><div><span>{band.label}</span><strong>{count}</strong></div><div><i style={{ width: `${pct}%`, background: band.color }} /></div></div>;
                })}
              </div>
            </article>
          </div>

          {mediaKind === "video" && (
            <article className="panel frameStats">
              <div className="cardHeading"><div><small>Timeline</small><h3>Frame-level activity</h3></div></div>
              <div className="frameChart">
                {frameChartResults.map((frame) => {
                  const index = frame.frame - 1;
                  const max = Math.max(...frameChartResults.map((item) => item.detections.length), 1);
                  return <button key={frame.frame} title={`${frame.timestamp.toFixed(1)}s · ${frame.detections.length} detections`} className={selectedFrame === index ? "selected" : ""} onClick={() => seekToFrame(index)}><i style={{ height: `${Math.max(8, (frame.detections.length / max) * 100)}%` }} /></button>;
                })}
              </div>
              <div className="frameLegend"><span>0s</span><span>{duration.toFixed(1)}s</span></div>
            </article>
          )}

          <article className="panel recordsPanel">
            <div className="cardHeading"><div><small>Detailed records</small><h3>{mediaKind === "video" ? "Timestamp detections" : "Detection records"}</h3></div><span>{allDetections.length} records</span></div>
            <div className="tableWrap">
              <table>
                <thead><tr><th>{mediaKind === "video" ? "Time" : "Object"}</th><th>Class</th><th>Confidence</th>{mediaKind === "video" && <th>Track ID</th>}<th>Bounding box</th></tr></thead>
                <tbody>
                  {visibleRecords.map(({ frame, d }, index) => (
                    <tr key={`${d.id}-${index}`}>
                      <td>{frame ? `${frame.timestamp.toFixed(1)}s · F${frame.frame}` : `#${index + 1}`}</td>
                      <td><span className="classDot" style={{ background: palette[index % palette.length] }} />{d.className}</td>
                      <td><span className="confidenceValue">{(d.confidence * 100).toFixed(1)}%</span></td>
                      {mediaKind === "video" && <td>{d.trackId ? `ID-${d.trackId}` : "—"}</td>}
                      <td>{d.bbox.map((value) => Math.round(value)).join(", ")}</td>
                    </tr>
                  ))}
                  {allDetections.length === 0 && <tr><td colSpan={mediaKind === "video" ? 5 : 4} className="emptyRow">No detection records</td></tr>}
                </tbody>
              </table>
            </div>
            {recordsPageCount > 1 && <div className="recordsPagination">
              <span>Showing {recordsPage * recordsPageSize + 1}–{Math.min((recordsPage + 1) * recordsPageSize, detectionRows.length)} of {detectionRows.length}</span>
              <div>
                <button disabled={recordsPage === 0} onClick={() => setRecordsPage((page) => page - 1)}>Previous</button>
                <span>Page {recordsPage + 1} of {recordsPageCount}</span>
                <button disabled={recordsPage + 1 >= recordsPageCount} onClick={() => setRecordsPage((page) => page + 1)}>Next</button>
              </div>
            </div>}
          </article>
        </section>
      )}

      {hasResults && (
        <section className="exports" id="exports">
          <div><p className="eyebrow">Reporting</p><h2>Export results</h2></div>
          {error && <p className="exportError">{error}</p>}
          <div className="exportActions">
            {mediaKind === "image" && <button onClick={exportImage}><FileImage size={17} /><span>Annotated image<small>PNG</small></span></button>}
            {mediaKind === "video" && <button onClick={() => void exportVideo().catch((caught) => {
              setError(caught instanceof Error ? caught.message : "Annotated video export failed.");
            })}><Video size={17} /><span>Annotated video<small>WEBM</small></span></button>}
            <button onClick={exportJson}><FileJson size={17} /><span>Detection data<small>JSON</small></span></button>
            <button onClick={exportCsv}><FileSpreadsheet size={17} /><span>Analysis report<small>CSV</small></span></button>
            <button onClick={exportSummary}><Download size={17} /><span>Summary report<small>HTML</small></span></button>
          </div>
        </section>
      )}

      <footer><span>VisionInsight AI</span><span>Local browser inference · YOLOv5n ONNX</span></footer>
    </main>
  );
}

createRoot(document.getElementById("root")!).render(
  <React.StrictMode><App /></React.StrictMode>,
);
