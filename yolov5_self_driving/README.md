# VisionInsight AI

A single-page, browser-based image and video object detection platform built with React, Vite, TypeScript, ONNX Runtime Web, and YOLOv5n.

## Features

- Drag-and-drop image and video uploads
- FP16 YOLOv5n ONNX inference entirely in the browser
- Bounding boxes, labels, confidence scores, and video tracking IDs
- Configurable confidence threshold and video frame sampling
- Frame-level analytics, category distribution, confidence bands, and detection records
- JSON, CSV, annotated PNG, and HTML summary exports
- Responsive desktop and mobile UI
- No authentication, database, accounts, or server uploads

## Development

```bash
npm install
npm run dev
```

Open `http://localhost:5173`.

## Production build

```bash
npm run build
npm run preview
```

The generated `dist/` directory is a static Vercel deployment.

## Vercel deployment

1. Import this project directory in Vercel.
2. Keep the framework as Vite.
3. Vercel uses `npm run build` and publishes `dist/`.
4. Deploy without environment variables.

Inference and uploaded media stay in the browser. The application does not transmit media to a backend.

## Static asset requirements

- `public/models/yolov5n.onnx`: approximately 3.8 MB
- `public/models/ort-wasm-simd-threaded.jsep.wasm`: approximately 28 MB
- `public/models/ort-wasm-simd-threaded.jsep.mjs`: approximately 46 KB

Vercel must serve `.onnx` and `.wasm` files as static assets. The included `vercel.json` sets immutable cache and content headers. No serverless function or database is required.

## Browser limits

- Maximum upload size: 500 MB
- Image inference runs locally at a 640 px input size
- Video processing is frame-sampled, not every source frame
- Frame-level detections and unique tracked objects are intentionally reported separately
- Tracking is association-based (IoU and center-distance) and may reassign IDs after a long occlusion
- Annotated PNG, JSON, CSV, and HTML exports contain the actual browser inference results
