"""Integrate Pyramidal Lucas-Kanade Optical Flow Box Propagation & Camera-Compensated Velocity into kaggle_video_annotator.ipynb."""
import json
import ast

NB_PATH = r'd:\video\notebooks\kaggle_video_annotator.ipynb'
nb = json.load(open(NB_PATH, encoding='utf-8'))
cells = [c for c in nb['cells'] if c['cell_type'] == 'code']

# =========================================================
# CELL 3: Add Optical Flow Helper Functions
# =========================================================
src3 = ''.join(cells[3]['source'])

of_helpers = '''
def compute_optical_flow(
    prev_gray: np.ndarray | None, curr_gray: np.ndarray, flow_scale: float
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Calculate forward-backward verified Lucas-Kanade optical flow points and camera homography."""
    if prev_gray is None:
        return None, None, None
    p0 = cv2.goodFeaturesToTrack(prev_gray, maxCorners=2500, qualityLevel=0.01, minDistance=5)
    if p0 is None or len(p0) < 8:
        return None, None, None
    p1, st1, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, p0, None, winSize=(21, 21), maxLevel=3)
    pb, st2, _ = cv2.calcOpticalFlowPyrLK(curr_gray, prev_gray, p1, None, winSize=(21, 21), maxLevel=3)
    good = (st1[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm(p0 - pb, axis=2)[:, 0] < 1.0)
    if good.sum() < 8:
        return None, None, None
    pts0 = (p0[good, 0] * flow_scale).astype(np.float32)
    pts1 = (p1[good, 0] * flow_scale).astype(np.float32)
    Hg = None
    if len(pts0) >= 12:
        H_cand, _ = cv2.findHomography(pts0, pts1, cv2.RANSAC, 3.0)
        if H_cand is not None and abs(np.linalg.det(H_cand[:2, :2]) - 1.0) < 0.25:
            Hg = H_cand
    return pts0, pts1, Hg


def flow_propagate_box(
    box: np.ndarray, pts0: np.ndarray | None, pts1: np.ndarray | None,
    Hg: np.ndarray | None, w_vid: int, h_vid: int
) -> np.ndarray:
    """Propagate a bounding box using in-box affine flow or global camera homography."""
    if pts0 is None or pts1 is None:
        return box.copy()
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    corners = np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
    in_box = (pts0[:, 0] >= x1) & (pts0[:, 0] <= x2) & (pts0[:, 1] >= y1) & (pts0[:, 1] <= y2)
    c2 = None
    if in_box.sum() >= 6:
        M, inliers = cv2.estimateAffinePartial2D(pts0[in_box], pts1[in_box], method=cv2.RANSAC, ransacReprojThreshold=2.5)
        if M is not None and inliers is not None and inliers.mean() >= 0.35:
            c2 = corners @ M[:, :2].T + M[:, 2]
    if c2 is None and Hg is not None:
        c2 = cv2.perspectiveTransform(corners[None], Hg)[0]
    if c2 is None:
        return box.copy()
    nx1 = float(max(0.0, min(float(w_vid), float(c2[:, 0].min()))))
    ny1 = float(max(0.0, min(float(h_vid), float(c2[:, 1].min()))))
    nx2 = float(max(0.0, min(float(w_vid), float(c2[:, 0].max()))))
    ny2 = float(max(0.0, min(float(h_vid), float(c2[:, 1].max()))))
    if (nx2 - nx1) < 4.0 or (ny2 - ny1) < 4.0:
        return box.copy()
    return np.array([nx1, ny1, nx2, ny2], dtype=np.float32)
'''

target_helper = "def analyze_frame_motion("
assert target_helper in src3, "analyze_frame_motion not found"
src3 = src3.replace(target_helper, of_helpers + "\n" + target_helper)
print("Added Optical Flow helper functions.")

# =========================================================
# CELL 3: Add prev_flow_gray initialization
# =========================================================
old_prev = "prev_small_gray = None\ntracks_frames: dict[str, list[dict]] = {}"
new_prev = "prev_small_gray = None\nprev_flow_gray = None  # Lucas-Kanade optical flow grayscale cache\ntracks_frames: dict[str, list[dict]] = {}"
assert old_prev in src3, "prev_small_gray not found"
src3 = src3.replace(old_prev, new_prev)
print("Added prev_flow_gray cache variable.")

# =========================================================
# CELL 3: Reset prev_flow_gray on scene cut
# =========================================================
old_cut_reset = """        if is_scene_cut:
            canonical_tracks.clear()
            tid_alias_map.clear()"""

new_cut_reset = """        if is_scene_cut:
            canonical_tracks.clear()
            tid_alias_map.clear()
            prev_flow_gray = None"""
assert old_cut_reset in src3, "scene cut reset block not found"
src3 = src3.replace(old_cut_reset, new_cut_reset)
print("Updated scene cut reset for optical flow.")

# =========================================================
# CELL 3: Calculate Optical Flow & Propagate at start of loop
# =========================================================
old_after_cut = """            print(f"[Frame {frame_idx}] Scene cut detected — locked boxes reset cleanly (offset={tid_offset})", flush=True)

        if AUTO_DISCOVER_CLASSES and (frame_idx == 0 or is_scene_cut or frame_idx % scene_refresh_every == 0):"""

new_after_cut = """            print(f"[Frame {frame_idx}] Scene cut detected — locked boxes reset cleanly (offset={tid_offset})", flush=True)

        # 0. Pyramidal Lucas-Kanade Optical Flow (forward-backward checked) for rock-solid box propagation
        flow_w = 960 if max(video_info.width, video_info.height) > 960 else video_info.width
        flow_scale = float(video_info.width) / float(flow_w)
        flow_h = max(1, int(round(video_info.height / flow_scale)))
        curr_flow_gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (flow_w, flow_h), interpolation=cv2.INTER_AREA)

        if (not is_scene_cut) and (prev_flow_gray is not None):
            flow_pts0, flow_pts1, flow_Hg = compute_optical_flow(prev_flow_gray, curr_flow_gray, flow_scale)
            if flow_pts0 is not None and len(flow_pts0) >= 8:
                cam_flow_vec = np.median(flow_pts1 - flow_pts0, axis=0)
            else:
                cam_flow_vec = np.zeros(2, dtype=np.float32)
        else:
            flow_pts0, flow_pts1, flow_Hg = None, None, None
            cam_flow_vec = np.zeros(2, dtype=np.float32)

        prev_flow_gray = curr_flow_gray

        # Propagate every existing canonical track box with optical flow
        for c_tid, c_info in canonical_tracks.items():
            c_info["box"] = flow_propagate_box(c_info["box"], flow_pts0, flow_pts1, flow_Hg, video_info.width, video_info.height)

        if AUTO_DISCOVER_CLASSES and (frame_idx == 0 or is_scene_cut or frame_idx % scene_refresh_every == 0):"""

assert old_after_cut in src3, "old_after_cut block not found"
src3 = src3.replace(old_after_cut, new_after_cut)
print("Added optical flow calculation and box propagation to main loop.")

# =========================================================
# CELL 3: Blend optical flow box with detector + camera-compensated speed
# =========================================================
old_tracking_block = """                    was_static = canonical_tracks[tid_int].get("is_static", False) if tid_int in canonical_tracks else False
                    if tid_int in canonical_tracks:
                        box, is_static_box = smooth_and_lock_box(
                            canonical_tracks[tid_int]["box"], raw_box, camera_is_panning, was_static=was_static
                        )
                        hits = canonical_tracks[tid_int]["hits"] + 1
                    else:
                        box, is_static_box = raw_box.astype(np.float32), False
                        hits = 1"""

new_tracking_block = """                    was_static = canonical_tracks[tid_int].get("is_static", False) if tid_int in canonical_tracks else False
                    if tid_int in canonical_tracks:
                        flow_propagated_b = canonical_tracks[tid_int]["box"]
                        blended_raw = (0.75 * flow_propagated_b + 0.25 * raw_box).astype(np.float32)
                        box, is_static_box = smooth_and_lock_box(
                            flow_propagated_b, blended_raw, camera_is_panning, was_static=was_static
                        )
                        hits = canonical_tracks[tid_int]["hits"] + 1
                    else:
                        box, is_static_box = raw_box.astype(np.float32), False
                        hits = 1"""

assert old_tracking_block in src3, "old_tracking_block not found"
src3 = src3.replace(old_tracking_block, new_tracking_block)
print("Updated box blending with optical flow.")

old_speed_calc = """                    # Speed calculation per track (EMA smoothed)
                    cx = float((box[0] + box[2]) / 2)
                    cy = float((box[1] + box[3]) / 2)
                    if tid_int in track_prev_center:
                        pcx, pcy = track_prev_center[tid_int]
                        spd_raw = float((cx - pcx) ** 2 + (cy - pcy) ** 2) ** 0.5
                    else:
                        spd_raw = 0.0"""

new_speed_calc = """                    # Speed calculation per track (Camera-Compensated via Optical Flow)
                    cx = float((box[0] + box[2]) / 2)
                    cy = float((box[1] + box[3]) / 2)
                    if tid_int in track_prev_center:
                        pcx, pcy = track_prev_center[tid_int]
                        comp_dx = (cx - pcx) - float(cam_flow_vec[0])
                        comp_dy = (cy - pcy) - float(cam_flow_vec[1])
                        spd_raw = float(comp_dx ** 2 + comp_dy ** 2) ** 0.5
                    else:
                        spd_raw = 0.0"""

assert old_speed_calc in src3, "old_speed_calc not found"
src3 = src3.replace(old_speed_calc, new_speed_calc)
print("Updated speed calculation to camera-compensated physics.")

cells[3]['source'] = src3

# Save back to notebook
code_idx = 0
for cell in nb['cells']:
    if cell['cell_type'] == 'code':
        cell['source'] = cells[code_idx]['source']
        code_idx += 1

with open(NB_PATH, 'w', encoding='utf-8') as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print("Notebook patched successfully!")
