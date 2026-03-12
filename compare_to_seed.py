import torch
import cv2
import numpy as np
import time
from pathlib import Path
from lightglue import LightGlue, SuperPoint
from lightglue.utils import load_image, rbd

# ─── CONFIGURATION ───────────────────────────────────────────────────────
SEED_IMAGE_PATH     = "seed_images/seed.jpeg"
RESIZE_TO_MAX       = 640
TARGET_HEIGHT       = 480                   # Both sides will have this height
MAX_KEYPOINTS       = 512
MATCH_THRESHOLD     = 0.85
MIN_MATCHES         = 20
CAMERA_INDEX        = 0
ANALYSIS_INTERVAL   = 6.0                   # seconds

# ─── DEVICE & MODELS ─────────────────────────────────────────────────────
torch.set_grad_enabled(False)
device = torch.device('cpu')

print(f"Using device: {device}")

extractor = SuperPoint(max_num_keypoints=MAX_KEYPOINTS).eval().to(device)
matcher = LightGlue(
    features='superpoint',
    filter_threshold=0.25,
    depth_confidence=0.9,
    width_confidence=0.95
).eval().to(device)

# ─── LOAD SEED IMAGE ─────────────────────────────────────────────────────
print("Loading seed image...")
try:
    seed_tensor = load_image(SEED_IMAGE_PATH)
    seed_tensor = seed_tensor.to(device)
except Exception as e:
    print(f"Error loading seed: {e}")
    exit(1)

with torch.inference_mode():
    seed_feats = extractor.extract(seed_tensor.unsqueeze(0))

print(f"Seed image has {seed_feats['keypoints'].shape[1]} keypoints")

# Prepare seed image for display (fixed height, preserve aspect ratio)
seed_img = cv2.cvtColor((seed_tensor.permute(1,2,0).cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
aspect_seed = seed_img.shape[1] / seed_img.shape[0]
seed_display = cv2.resize(seed_img, (int(TARGET_HEIGHT * aspect_seed), TARGET_HEIGHT))

# ─── OPEN CAMERA ─────────────────────────────────────────────────────────
cap = cv2.VideoCapture(CAMERA_INDEX)
if not cap.isOpened():
    print(f"Cannot open camera index {CAMERA_INDEX}")
    exit(1)

cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print(f"Camera opened (index {CAMERA_INDEX}). Analysis every {ANALYSIS_INTERVAL}s. Press 'q' to quit.")

# ─── STATE VARIABLES ─────────────────────────────────────────────────────
last_analysis_time   = time.time() - ANALYSIS_INTERVAL
last_num_matches     = 0
last_num_inliers     = 0
last_inlier_ratio    = 0.0
last_fps             = 0.0
analysis_frame_count = 0
kpts0_last           = None
kpts1_last           = None

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to read frame")
        break

    # Live preview resize (for analysis only)
    h, w = frame.shape[:2]
    if max(h, w) > RESIZE_TO_MAX:
        scale = RESIZE_TO_MAX / max(h, w)
        frame_small = cv2.resize(frame, None, fx=scale, fy=scale)
    else:
        frame_small = frame.copy()

    current_time = time.time()

    # ─── PERIODIC ANALYSIS ───────────────────────────────────────────────
    if current_time - last_analysis_time >= ANALYSIS_INTERVAL:
        t0 = time.time()

        live_rgb = cv2.cvtColor(frame_small, cv2.COLOR_BGR2RGB)
        live_tensor = torch.from_numpy(live_rgb / 255.0).permute(2, 0, 1).float()
        live_tensor = live_tensor.to(device)

        with torch.inference_mode():
            live_feats = extractor.extract(live_tensor.unsqueeze(0))
            pred = matcher({'image0': seed_feats, 'image1': live_feats})
            feats0 = rbd(seed_feats)
            feats1 = rbd(live_feats)
            pred   = rbd(pred)

        matches0 = pred['matches0']
        valid    = matches0 != -1
        kpts0    = feats0['keypoints'][valid]
        kpts1    = feats1['keypoints'][matches0[valid]]

        last_num_matches = len(kpts0)
        kpts0_last = kpts0
        kpts1_last = kpts1

        # Confidence
        if last_num_matches > 0:
            if 'mscores0' in pred:
                mscores = pred['mscores0'][valid]
                conf_raw = float(mscores.mean().cpu().numpy()) * 100
            else:
                conf_raw = min(80.0, last_num_matches * 3.0)
        else:
            conf_raw = 0.0

        # RANSAC inliers
        last_num_inliers = 0
        last_inlier_ratio = 0.0
        if last_num_matches >= 8:
            pts0 = kpts0.cpu().numpy()
            pts1 = kpts1.cpu().numpy()
            H, inlier_mask = cv2.findHomography(pts1, pts0, cv2.RANSAC, 5.0)
            if inlier_mask is not None:
                last_num_inliers = int(np.sum(inlier_mask))
                last_inlier_ratio = (last_num_inliers / last_num_matches) * 100 if last_num_matches > 0 else 0.0

        last_avg_conf = last_inlier_ratio if last_num_inliers > 0 else conf_raw

        analysis_time = time.time() - t0
        last_fps = 1.0 / analysis_time if analysis_time > 0 else 0.0
        analysis_frame_count += 1

        print(f"[{analysis_frame_count}] Analysis | Raw: {last_num_matches} | Inliers: {last_num_inliers} | "
              f"Conf: {last_avg_conf:.1f}% | Time: {analysis_time*1000:.0f} ms")

        last_analysis_time = current_time

    # ─── BUILD SIDE-BY-SIDE DISPLAY ───────────────────────────────────────
    # Left: seed image
    left = seed_display.copy()
    cv2.putText(left, "SEED IMAGE", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    # Right: live camera frame resized to same height as seed
    aspect_live = frame.shape[1] / frame.shape[0]
    right_width = int(TARGET_HEIGHT * aspect_live)
    right = cv2.resize(frame, (right_width, TARGET_HEIGHT))

    # Draw last known matches on right side
    color = (0, 255, 0) if last_num_inliers >= MIN_MATCHES else (0, 100, 255)

    if last_num_matches > 0 and kpts0_last is not None:
        # Scale keypoints to the resized right image
        scale_x = right_width / frame_small.shape[1] if frame_small.shape[1] != 0 else 1.0
        scale_y = TARGET_HEIGHT / frame_small.shape[0] if frame_small.shape[0] != 0 else 1.0
        
        for i in range(last_num_matches):
            x0 = int(kpts0_last[i][0].item() * scale_x)
            y0 = int(kpts0_last[i][1].item() * scale_y)
            x1 = int(kpts1_last[i][0].item() * scale_x)
            y1 = int(kpts1_last[i][1].item() * scale_y)
            cv2.line(right, (x0, y0), (x1, y1), color, 1)
            cv2.circle(right, (x0, y0), 3, (255, 0, 0), -1)
            cv2.circle(right, (x1, y1), 3, color, -1)

    # Text overlays on right side
    since_last = current_time - last_analysis_time
    txt1 = f"Raw: {last_num_matches}   Inliers: {last_num_inliers}/{MIN_MATCHES}"
    txt2 = f"Conf: {last_avg_conf:.1f}%   Analysis FPS: {last_fps:.1f}"
    txt3 = f"Last analysis: {since_last:.1f}s ago"

    cv2.putText(right, txt1, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.putText(right, txt2, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
    cv2.putText(right, txt3, (10, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 2)

    # Combine side-by-side
    combined = np.hstack((left, right))

    # Optional: make window larger if too small
    # combined = cv2.resize(combined, None, fx=1.5, fy=1.5)

    cv2.imshow("Seed vs Live - analysis every 6s", combined)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Done.")