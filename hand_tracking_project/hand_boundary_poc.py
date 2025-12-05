# hand_boundary_poc.py
# Requirements: Python 3.8+, OpenCV, NumPy
# pip install opencv-python numpy
#
# Run:
# python hand_boundary_poc.py

import cv2
import numpy as np
import time

# ---------- CONFIG ----------
CAM_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
# virtual boundary rectangle (x1,y1) top-left, (x2,y2) bottom-right
RECT = (int(FRAME_WIDTH * 0.55), int(FRAME_HEIGHT * 0.25),
        int(FRAME_WIDTH * 0.95), int(FRAME_HEIGHT * 0.75))
# Relative thresholds (fractions of frame diagonal)
WARNING_REL = 0.12   # start warning when distance < WARNING_REL * diag
DANGER_REL = 0.04    # danger when distance < DANGER_REL * diag
# Visual params
FONT = cv2.FONT_HERSHEY_SIMPLEX
TEXT_SCALE = 1.0
TEXT_THICK = 2
# Morphology
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
# ---------- END CONFIG ----------

def skin_mask_hsv(frame):
    """Simple HSV-based skin color mask. Returns binary mask."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    # Typical skin HSV range; may need tuning under different light
    lower = np.array([0, 30, 60], dtype=np.uint8)
    upper = np.array([30, 200, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)
    # small blur then morphological ops
    mask = cv2.GaussianBlur(mask, (7,7), 0)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL, iterations=1)
    return mask

def moving_mask(fg_detector, gray_frame):
    """Get foreground motion mask from background subtractor (MOG2)."""
    fg = fg_detector.apply(gray_frame)
    # clean up
    fg = cv2.medianBlur(fg, 5)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, KERNEL, iterations=1)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, KERNEL, iterations=1)
    _, fg = cv2.threshold(fg, 127, 255, cv2.THRESH_BINARY)
    return fg

def contour_closest_distance(contour, rect):
    """Compute minimal euclidean distance from contour points to rectangle boundary.
       rect = (x1,y1,x2,y2)
    """
    x1, y1, x2, y2 = rect
    # rectangle edges as line segments: top, bottom, left, right
    # We'll compute distance from contour points to each edge and take min.
    pts = contour.reshape(-1, 2)
    # clamp each point to rectangle (closest point in rect) then compute distance
    # For each point, closest point inside rectangle:
    clamped_x = np.clip(pts[:,0], x1, x2)
    clamped_y = np.clip(pts[:,1], y1, y2)
    dx = pts[:,0] - clamped_x
    dy = pts[:,1] - clamped_y
    dists = np.sqrt(dx*dx + dy*dy)
    return float(np.min(dists))

def draw_overlay(frame, state, fps, rect):
    x1,y1,x2,y2 = rect
    # rectangle color by state
    color_map = {
        "SAFE": (0, 200, 0),
        "WARNING": (0, 200, 200),
        "DANGER": (0, 0, 255)
    }
    color = color_map.get(state, (255,255,255))
    cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
    # state label
    cv2.putText(frame, f"State: {state}", (10,30), FONT, TEXT_SCALE, color, TEXT_THICK, cv2.LINE_AA)
    cv2.putText(frame, f"FPS: {fps:.1f}", (10,60), FONT, 0.7, (255,255,0), 2, cv2.LINE_AA)
    # Danger overlay
    if state == "DANGER":
        # flashing big text
        if int(time.time()*2) % 2 == 0:
            cv2.putText(frame, "DANGER DANGER", (int(frame.shape[1]*0.08), int(frame.shape[0]*0.5)),
                        FONT, 2.0, (0,0,255), 6, cv2.LINE_AA)

def main():
    cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        print("Cannot open camera")
        return

    fg_detector = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=25, detectShadows=False)

    prev_time = time.time()
    fps = 0.0
    frame_diag = np.sqrt(FRAME_WIDTH**2 + FRAME_HEIGHT**2)
    # Precompute absolute thresholds
    WARNING_ABS = WARNING_REL * frame_diag
    DANGER_ABS = DANGER_REL * frame_diag

    print("Starting camera. Press 'q' to quit. Calibrate lighting and background for best results.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # small smooth & resize already set via capture
        small = frame  # already at configured resolution
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        # two masks = skin_color & motion -> intersect to robustly get hand
        mask_skin = skin_mask_hsv(small)
        mask_motion = moving_mask(fg_detector, gray)
        combined = cv2.bitwise_and(mask_skin, mask_motion)

        # find contours on combined mask
        contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # fallback: if nothing found, try skin only (stationary hand)
        if not contours or max([cv2.contourArea(c) for c in contours]) < 5000:
            # use skin-only contours as fallback
            contours, _ = cv2.findContours(mask_skin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        state = "SAFE"
        min_dist = float('inf')
        if contours:
            # pick the largest contour by area
            biggest = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(biggest)
            if area > 1000:
                # draw contour & convex hull
                cv2.drawContours(small, [biggest], -1, (255, 0, 0), 2)
                hull = cv2.convexHull(biggest)
                cv2.drawContours(small, [hull], -1, (0, 255, 0), 2)

                # compute closest distance to rect boundary
                min_dist = contour_closest_distance(biggest, RECT)

                # decide state using absolute thresholds computed from frame diag
                if min_dist <= DANGER_ABS:
                    state = "DANGER"
                elif min_dist <= WARNING_ABS:
                    state = "WARNING"
                else:
                    state = "SAFE"

                # draw a small circle at contour centroid
                M = cv2.moments(biggest)
                if M["m00"] != 0:
                    cx = int(M["m10"]/M["m00"])
                    cy = int(M["m01"]/M["m00"])
                    cv2.circle(small, (cx, cy), 6, (255, 255, 0), -1)
                    cv2.putText(small, f"dist:{int(min_dist)}px", (cx+10, cy-10), FONT, 0.6, (200,200,200), 2, cv2.LINE_AA)

        # draw overlay (rectangle, state, fps)
        # Adjust rectangle position if user wants (RECT defined at top)
        draw_overlay(small, state, fps, RECT)

        # Show mask in corner for debugging - small preview
        mask_preview = cv2.cvtColor(cv2.resize(combined, (160,120)), cv2.COLOR_GRAY2BGR)
        h, w = small.shape[:2]
        small[ h-120-10 : h-10, w-160-10 : w-10 ] = mask_preview

        cv2.imshow("Hand-Boundary POC", small)

        # FPS calc
        now = time.time()
        dt = now - prev_time
        prev_time = now
        if dt > 0:
            fps = 0.9*fps + 0.1*(1.0/dt)

        # key controls
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        # 'r' to re-initialize background model (useful if background drifts)
        if key == ord('r'):
            fg_detector = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=25, detectShadows=False)
            print("Background model reset.")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
