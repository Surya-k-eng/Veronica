import cv2
import numpy as np
import os
import time

# ================= CONFIG =================
REF_PATH    = r"/media/sisyphus-06/Sirius/LightGlue/seed_images/seed2.png"
VIDEO_PATH  = r"/media/sisyphus-06/Sirius/LightGlue/seed_images/terrain.mp4"

MIN_MATCH_COUNT   = 8
MAX_PROCESS_WIDTH = 1280
LOCK_COLOR        = (0, 0, 255)    
SEARCH_COLOR      = (0, 255, 0)    
REF_DISPLAY_WIDTH = 110            
DISPLAY_SCALE     = 0.65           
TEMPLATE_THRESHOLD = 0.3  # LOWERED FOR TESTING!           
ORB_CONFIRM_THRESHOLD = 6
# =========================================

print("=== MISSILE LOCK MODE – TEMPLATE + ORB HYBRID (ROTATION PROOF) ===\n")

# Load reference
ref_full = cv2.imread(REF_PATH)
if ref_full is None:
    print("ERROR: Cannot load seed image")
    exit()

ref_gray = cv2.cvtColor(ref_full, cv2.COLOR_BGR2GRAY)
orb = cv2.ORB_create(nfeatures=2000)
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

kp_ref, des_ref = orb.detectAndCompute(ref_gray, None)
if des_ref is None:
    print("ERROR: No features found in reference image")
    exit()
    
ref_small = cv2.resize(ref_full, (REF_DISPLAY_WIDTH, int(REF_DISPLAY_WIDTH * ref_full.shape[0]/ref_full.shape[1])))

print(f"Reference loaded | Keypoints: {len(kp_ref)}")

# Pre-compute scaled references for template matching
scales = [0.8, 0.9, 1.0, 1.1, 1.2, 1.3]
scaled_refs = []
h, w = ref_gray.shape
for scale in scales:
    scaled_w = int(w * scale)
    scaled_h = int(h * scale)
    scaled_refs.append((scale, cv2.resize(ref_gray, (scaled_w, scaled_h))))

cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print("ERROR: Cannot open video file!")
    exit()

# Get video properties
fps = cap.get(cv2.CAP_PROP_FPS)
frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
duration = frame_count/fps
print(f"Video loaded: {frame_count} frames, {fps:.2f} FPS, {duration:.2f} seconds")

# Create window
cv2.namedWindow("TEMPLATE+ORB HYBRID – ROTATION PROOF", cv2.WINDOW_NORMAL)

tracker = None
locked = False
frame_idx = 0
detections = 0

# For FPS calculation
prev_time = time.time()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("\nEnd of video")
        break
    frame_idx += 1

    # Calculate and display FPS
    current_time = time.time()
    fps_display = 1.0 / (current_time - prev_time)
    prev_time = current_time

    display = frame.copy()
    frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Add FPS and frame counter to display
    cv2.putText(display, f"Frame: {frame_idx}/{frame_count} FPS: {fps_display:.1f}", 
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # ── If we have a lock, use CSRT tracker ─────────────
    if locked and tracker is not None:
        success, box = tracker.update(frame)
        if success:
            x, y, w_box, h_box = [int(v) for v in box]
            cv2.rectangle(display, (x, y), (x+w_box, y+h_box), LOCK_COLOR, 4)
            cv2.putText(display, "LOCKED", (x, y-15), cv2.FONT_HERSHEY_SIMPLEX, 1.2, LOCK_COLOR, 3)
        else:
            print(f"\nFrame {frame_idx}: CSRT lost → Template+ORB search...")
            locked = False
            tracker = None

    # ── TEMPLATE MATCHING FIRST ─────
    if not locked:
        best_confidence = 0
        best_location = None
        best_scale = 1.0
        
        for scale, scaled_ref in scaled_refs:
            scaled_w = int(w * scale)
            scaled_h = int(h * scale)
            
            if scaled_w > frame.shape[1] or scaled_h > frame.shape[0]:
                continue
                
            res = cv2.matchTemplate(frame_gray, scaled_ref, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            
            if max_val > best_confidence:
                best_confidence = max_val
                best_location = max_loc
                best_scale = scale
        
        # Draw template match confidence on frame
        cv2.putText(display, f"TM Confidence: {best_confidence:.3f}", 
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        
        # Show best match location if confidence is reasonable
        if best_confidence > 0.1 and best_location is not None:
            x, y = best_location
            scaled_w = int(w * best_scale)
            scaled_h = int(h * best_scale)
            cv2.rectangle(display, (x, y), (x+scaled_w, y+scaled_h), SEARCH_COLOR, 2)
            cv2.putText(display, f"Best match ({best_confidence:.2f})", 
                        (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, SEARCH_COLOR, 1)
        
        print(f"Frame {frame_idx:5d}/{frame_count} | TM: {best_confidence:.3f}", end="\r")
        
        if best_confidence > TEMPLATE_THRESHOLD:
            print(f"\nFrame {frame_idx}: TEMPLATE HIT {best_confidence:.3f}! ORB verifying...")
            
            x, y = best_location
            scaled_w = int(w * best_scale)
            scaled_h = int(h * best_scale)
            
            padding = 20
            roi_x1 = max(0, x - padding)
            roi_y1 = max(0, y - padding)
            roi_x2 = min(frame.shape[1], x + scaled_w + padding)
            roi_y2 = min(frame.shape[0], y + scaled_h + padding)
            
            roi = frame_gray[roi_y1:roi_y2, roi_x1:roi_x2]
            
            if roi.size > 0:
                # Draw ROI rectangle
                cv2.rectangle(display, (roi_x1, roi_y1), (roi_x2, roi_y2), (255, 0, 255), 2)
                
                kp_roi, des_roi = orb.detectAndCompute(roi, None)
                
                if des_roi is not None and len(des_roi) > 0 and des_ref is not None:
                    matches = bf.knnMatch(des_ref, des_roi, k=2)
                    
                    good = []
                    for match_pair in matches:
                        if len(match_pair) >= 2:
                            m, n = match_pair
                            if m.distance < 0.7 * n.distance:
                                good.append(m)
                    
                    good = sorted(good, key=lambda x: x.distance)[:20]
                    
                    # Draw match count
                    cv2.putText(display, f"ORB matches: {len(good)}", 
                                (roi_x1, roi_y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
                    
                    if len(good) >= ORB_CONFIRM_THRESHOLD:
                        detections += 1
                        print(f" → ORB CONFIRMED! ({detections}) matches: {len(good)}")
                        
                        bbox_x = max(0, x - padding//2)
                        bbox_y = max(0, y - padding//2)
                        bbox_w = min(frame.shape[1] - bbox_x, scaled_w + padding)
                        bbox_h = min(frame.shape[0] - bbox_y, scaled_h + padding)
                        
                        tracker = cv2.TrackerCSRT_create()
                        tracker.init(frame, (bbox_x, bbox_y, bbox_w, bbox_h))
                        locked = True
                        print(f"CSRT initialized: {bbox_x},{bbox_y},{bbox_w},{bbox_h}")
                    else:
                        print(f" → ORB rejected: only {len(good)} good matches")

    # ── SHOW SEED IMAGE TOP-RIGHT ──────────────────────
    ref_h, ref_w = ref_small.shape[:2]
    x_offset = display.shape[1] - ref_w - 10
    y_offset = 10
    display[y_offset:y_offset+ref_h, x_offset:x_offset+ref_w] = ref_small
    
    # Add status text
    status = "LOCKED" if locked else "SEARCHING"
    color = LOCK_COLOR if locked else SEARCH_COLOR
    cv2.putText(display, f"Status: {status}", (10, 90), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # Show window
    small_display = cv2.resize(display, None, fx=DISPLAY_SCALE, fy=DISPLAY_SCALE)
    cv2.imshow("TEMPLATE+ORB HYBRID – ROTATION PROOF", small_display)

    # Control playback speed - wait 1ms or 30ms for slower playback
    key = cv2.waitKey(30)  # Increased to 30ms for ~33 FPS playback
    if key & 0xFF == ord('q'):
        break
    elif key & 0xFF == ord(' '):  # Space to pause
        cv2.waitKey(0)
    elif key & 0xFF == ord('s'):  # S to step frame by frame
        cv2.waitKey(0)

cap.release()
cv2.destroyAllWindows()
print(f"\nFinished. Total detections/locks: {detections}")
print("Press any key to exit...")
cv2.waitKey(0)