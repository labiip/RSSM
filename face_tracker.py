import os
import cv2
import numpy as np
from config import INFER_CONFIG


class RobustFaceTracker:
    

    def __init__(self, min_size=(120, 120), detect_interval=None):
        
        # Prefer the local project copy, avoiding OpenCV C++ layer encoding problems with non-ASCII paths
        local_cascade = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "haarcascade_frontalface_alt2.xml")
        if os.path.exists(local_cascade):
            cascade_path = local_cascade
        else:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml"
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        if self.face_cascade.empty():
            raise RuntimeError(f"failed to load face detector: {cascade_path}")

        self.smoothed_box = None
        # Smaller EMA coefficient means smoother output and more lag; 0.15 trades box jitter against tracking motion.
        self.alpha = INFER_CONFIG.get("FACE_TRACKING_SMOOTH", 0.15)

        # frame-skip detection
        self.detect_interval = detect_interval if detect_interval is not None else INFER_CONFIG.get("FACE_DETECT_INTERVAL", 1)
        self.min_size = min_size
        self.frame_count = 0
        self.last_faces = None          # face list from the last detection

        # skin mask switch
        self.enable_skin_mask = INFER_CONFIG.get("ENABLE_SKIN_MASK", True)
        # debug overlay switch
        self.enable_debug = INFER_CONFIG.get("ENABLE_DEBUG_OVERLAY", False)

        # dynamic skin confidence history (used only when the mask is on)
        if self.enable_skin_mask:
            self.prev_coverages = [1.0] * 5
            self.history_valid_means = None
            self.skin_ema_alpha = 0.3
        else:
            self.prev_coverages = None
            self.history_valid_means = None

    @staticmethod
    def _compute_roi_skin_mask(roi_bgr):
       
        h, w = roi_bgr.shape[:2]
        if h == 0 or w == 0:
            return None, None, 0.0

        bgr_f = roi_bgr.astype(np.float32).reshape(-1, 3)
        mean_rgb = bgr_f.mean(axis=0)
        std_rgb = bgr_f.std(axis=0) + 1e-6
        lower = mean_rgb - 2.0 * std_rgb
        upper = mean_rgb + 2.0 * std_rgb
        mask_rgb = np.all((bgr_f >= lower) & (bgr_f <= upper), axis=1)
        mask_rb = bgr_f[:, 2] > bgr_f[:, 0]   # BGR order, R>B

        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV).reshape(-1, 3)
        sat = hsv[:, 1]
        val = hsv[:, 2]
        mask_hsv = (sat >= 30) & (val <= 240)

        final_mask = mask_rgb & mask_rb & mask_hsv
        coverage = np.mean(final_mask)
        # Very low coverage means abnormal lighting/pose in this frame (or the ROI drifted off the
        # face); the mean is not trustworthy then, so return None and let the caller fall back to the
        # history value instead of feeding noise into the skin signal.
        if coverage < 0.05:
            return None, None, 0.0

        valid_mean = bgr_f[final_mask].mean(axis=0) if np.any(final_mask) else mean_rgb
        return final_mask.reshape(h, w).astype(np.uint8) * 255, valid_mean, coverage

    def process_frame(self, frame):
        
        h_img, w_img, _ = frame.shape

        # face detection (with frame skipping)
        self.frame_count += 1
        # detect_interval<=1 means detect every frame; otherwise detect only on frames 1, 1+N, 1+2N...
        # and reuse last_faces in between, i.e. trade temporal redundancy for compute.
        do_detect = (self.detect_interval <= 1) or (self.frame_count % self.detect_interval == 1)

        if do_detect:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            # Histogram equalization improves recall in low-contrast (backlit / dark) scenes.
            gray = cv2.equalizeHist(gray)
            faces = self.face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=self.min_size
            )
            self.last_faces = faces
        else:
            faces = self.last_faces

        if faces is None or len(faces) == 0:
            # No face: let the caller reuse the last valid values, keeping the signal aligned with frames.
            return None, frame

        # Pick the largest face: if several faces appear (background pedestrians etc.), assume the subject is the biggest one.
        (x, y, w, h) = max(faces, key=lambda b: b[2] * b[3])

        # EMA smooth the face box: Haar detection jitters per frame and cutting ROIs directly would mix
        # "moving box" low-frequency noise into the BGR series; smoothing stabilizes the ROI position and
        # gives a cleaner pulse component.
        if self.smoothed_box is None:
            self.smoothed_box = np.array([x, y, w, h], dtype=np.float32)
        else:
            self.smoothed_box = (
                self.alpha * np.array([x, y, w, h], dtype=np.float32)
                + (1 - self.alpha) * self.smoothed_box
            )

        sx, sy, sw, sh = [int(v) for v in self.smoothed_box]

        # ROI definition (x1,y1,x2,y2): hard-coded as ratios of the face box.
        # The forehead band uses y in [5%,25%] (avoiding eyebrows and hairline), both cheeks use y in [45%,70%]
        # (from beside the nose up to above the mouth corners, avoiding mouth motion).
        fh_c = (sx + int(sw * 0.30), sy + int(sh * 0.05), sx + int(sw * 0.70), sy + int(sh * 0.25))
        fh_l = (sx + int(sw * 0.10), sy + int(sh * 0.05), sx + int(sw * 0.30), sy + int(sh * 0.25))
        fh_r = (sx + int(sw * 0.70), sy + int(sh * 0.05), sx + int(sw * 0.90), sy + int(sh * 0.25))
        ch_l = (sx + int(sw * 0.10), sy + int(sh * 0.45), sx + int(sw * 0.40), sy + int(sh * 0.70))
        ch_r = (sx + int(sw * 0.60), sy + int(sh * 0.45), sx + int(sw * 0.90), sy + int(sh * 0.70))

        roi_boxes = [fh_c, fh_l, fh_r, ch_l, ch_r]

        def clip_coords(x1, y1, x2, y2):
            """Clip ROI coordinates to the image to avoid index errors when the face touches the border."""
            return (max(0, x1), max(0, y1), min(w_img, x2), min(h_img, y2))

        roi_boxes_clipped = [clip_coords(*box) for box in roi_boxes]

        # An empty box after clipping (face outside the image) makes this frame a failure; the caller falls back to history.
        if any(x2 <= x1 or y2 <= y1 for (x1, y1, x2, y2) in roi_boxes_clipped):
            return None, frame

        roi_means = []

        # Without the debug overlay, do not copy the frame to save time
        debug_frame = frame.copy() if self.enable_debug else frame

        for i, (x1, y1, x2, y2) in enumerate(roi_boxes_clipped):
            roi_img = frame[y1:y2, x1:x2]

            if self.enable_skin_mask:
                mask, valid_mean, coverage = self._compute_roi_skin_mask(roi_img)
                # handle a sudden drop of the mask area
                if mask is None:
                    # mask totally failed (coverage<5%): reuse history if available, otherwise fall back to the ROI mean.
                    if self.history_valid_means is not None:
                        fused_mean = self.history_valid_means[i]
                    else:
                        fused_mean = cv2.mean(roi_img)[:3]
                else:
                    # if coverage drops by more than 0.3 against the previous frame, treat it as occlusion or head
                    # turn; weight 0.7 towards the history mean so a single noisy frame cannot spike the BGR series.
                    prev_cov = self.prev_coverages[i]
                    if coverage < 0.5 and (prev_cov - coverage) > 0.3:
                        if self.history_valid_means is not None:
                            alpha_skin = 0.7
                            fused_mean = (alpha_skin * self.history_valid_means[i] +
                                          (1 - alpha_skin) * valid_mean)
                        else:
                            fused_mean = valid_mean
                    else:
                        # normal frame: update the history EMA as a fallback for later occluded frames.
                        fused_mean = valid_mean
                        if self.history_valid_means is None:
                            self.history_valid_means = np.zeros((5, 3), dtype=np.float32)
                        self.history_valid_means[i] = (self.skin_ema_alpha * valid_mean +
                                                       (1 - self.skin_ema_alpha) * self.history_valid_means[i])
                    self.prev_coverages[i] = coverage
                roi_means.append(fused_mean)

                # debug overlay (drawn only when enabled)
                if self.enable_debug and mask is not None:
                    mask_bgr = (cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR) * 0.5).astype(np.uint8)
                    debug_frame[y1:y2, x1:x2] = cv2.addWeighted(debug_frame[y1:y2, x1:x2], 0.5, mask_bgr, 0.5, 0)
                    cv2.rectangle(debug_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            else:
                # skin mask disabled, take the plain ROI mean
                fused_mean = cv2.mean(roi_img)[:3]
                roi_means.append(fused_mean)
                if self.enable_debug:
                    cv2.rectangle(debug_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # draw the face box last
        if self.enable_debug:
            cv2.rectangle(debug_frame, (sx, sy), (sx + sw, sy + sh), (100, 100, 100), 1)

        return (
            roi_means[0], roi_means[1], roi_means[2], roi_means[3], roi_means[4]
        ), debug_frame

    def get_face_box(self):
       
        if self.smoothed_box is None:
            return None
        return tuple(int(v) for v in self.smoothed_box)
