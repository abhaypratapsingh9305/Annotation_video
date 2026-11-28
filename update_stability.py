"""Update kaggle_video_annotator.ipynb with enhanced stability engine, 6px font, and distinct cyan color for stable objects."""
import json
import ast

NB_PATH = r'd:\video\notebooks\kaggle_video_annotator.ipynb'
nb = json.load(open(NB_PATH, encoding='utf-8'))
cells = [c for c in nb['cells'] if c['cell_type'] == 'code']

# =========================================================
# 1. CELL 1: Update stability config constants
# =========================================================
src1 = ''.join(cells[1]['source'])

old_cfg = '''STABLE_BOX_DEADBAND_PX = 6.0    # 6 px se kam movement par box 100% locked rahega (0 jitter)
STABLE_SIZE_DEADBAND = 0.06     # 6% se kam size badalne par width/height lock rahegi
MOVING_BOX_EMA_ALPHA = 0.35     # Chalte object par smooth EMA blending
TRACK_HOLD_MOVING_FRAMES = 8    # Chalta object 8 frame miss ho toh bhi box hold rahega
TRACK_HOLD_STATIC_FRAMES = 24   # Ruka hua object 24 frame miss ho toh bhi blink nahi karega
SCENE_CUT_DIFF_THRESH = 28.0    # Shot/camera cut hone par locked boxes turant reset honge'''

new_cfg = '''STABLE_BOX_DEADBAND_PX = 14.0   # 14 px deadband: detector jitter par box 100% rock-solid rahega
STABLE_SIZE_DEADBAND = 0.12     # 12% size deadband: width/height lock rahegi (0 jitter)
MOVING_BOX_EMA_ALPHA = 0.30     # Chalte object par smooth EMA blending
TRACK_HOLD_MOVING_FRAMES = 12   # Chalta object 12 frame miss ho toh bhi hold rahega
TRACK_HOLD_STATIC_FRAMES = 90   # Ruka hua object 90 frames (~3 sec) hold rahega — 0 blinking!
SCENE_CUT_DIFF_THRESH = 32.0    # Shot/camera cut hone par locked boxes turant reset honge'''

assert old_cfg in src1, "Config block not found in Cell 1"
src1 = src1.replace(old_cfg, new_cfg)
cells[1]['source'] = src1
print("Cell 1 updated successfully.")

# =========================================================
# 2. CELL 3: Helpers & Stability Engine Updates
# =========================================================
src3 = ''.join(cells[3]['source'])

# A. Update analyze_frame_motion (fix camera_is_panning false trigger)
old_motion = '''def analyze_frame_motion(
    prev_small_gray: np.ndarray | None, frame_bgr: np.ndarray
) -> tuple[bool, bool, np.ndarray]:
    curr_small = cv2.resize(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA)
    if prev_small_gray is None:
        return False, False, curr_small
    diff = np.abs(curr_small.astype(np.float32) - prev_small_gray.astype(np.float32))
    mean_diff = float(np.mean(diff))
    changed_frac = float(np.mean(diff > 35.0))
    is_scene_cut = (mean_diff > SCENE_CUT_DIFF_THRESH) and (changed_frac > 0.40)
    camera_is_panning = mean_diff > 3.8
    return is_scene_cut, camera_is_panning, curr_small'''

new_motion = '''def analyze_frame_motion(
    prev_small_gray: np.ndarray | None, frame_bgr: np.ndarray
) -> tuple[bool, bool, np.ndarray]:
    curr_small = cv2.resize(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA)
    if prev_small_gray is None:
        return False, False, curr_small
    diff = np.abs(curr_small.astype(np.float32) - prev_small_gray.astype(np.float32))
    mean_diff = float(np.mean(diff))
    changed_frac = float(np.mean(diff > 35.0))
    is_scene_cut = (mean_diff > SCENE_CUT_DIFF_THRESH) and (changed_frac > 0.45)
    # Camera panning should only trigger on genuine global camera movement across the scene
    camera_is_panning = (mean_diff > 16.0) and (changed_frac > 0.35)
    return is_scene_cut, camera_is_panning, curr_small'''

assert old_motion in src3, "analyze_frame_motion not found in Cell 3"
src3 = src3.replace(old_motion, new_motion)
print("analyze_frame_motion updated.")

# B. Update smooth_and_lock_box (add was_static hysteresis)
old_smooth = '''def smooth_and_lock_box(
    prev_box: np.ndarray, new_box: np.ndarray, camera_is_panning: bool
) -> tuple[np.ndarray, bool]:
    w1 = max(1.0, float(prev_box[2] - prev_box[0]))
    h1 = max(1.0, float(prev_box[3] - prev_box[1]))
    w2 = max(1.0, float(new_box[2] - new_box[0]))
    h2 = max(1.0, float(new_box[3] - new_box[1]))
    cx1, cy1 = float(prev_box[0] + prev_box[2]) * 0.5, float(prev_box[1] + prev_box[3]) * 0.5
    cx2, cy2 = float(new_box[0] + new_box[2]) * 0.5, float(new_box[1] + new_box[3]) * 0.5
    dc = float(np.hypot(cx2 - cx1, cy2 - cy1))
    ds = float(max(abs(w2 - w1) / w1, abs(h2 - h1) / h1))
    if (not camera_is_panning) and (dc <= STABLE_BOX_DEADBAND_PX) and (ds <= STABLE_SIZE_DEADBAND):
        return prev_box.copy(), True
    iou = float(compute_iou_matrix(prev_box.reshape(1, 4), new_box.reshape(1, 4))[0, 0])
    alpha = 0.45 if camera_is_panning else (MOVING_BOX_EMA_ALPHA if iou >= 0.35 else 0.65)
    smoothed = (alpha * new_box + (1.0 - alpha) * prev_box).astype(np.float32)
    return smoothed, False'''

new_smooth = '''def smooth_and_lock_box(
    prev_box: np.ndarray, new_box: np.ndarray, camera_is_panning: bool, was_static: bool = False
) -> tuple[np.ndarray, bool]:
    w1 = max(1.0, float(prev_box[2] - prev_box[0]))
    h1 = max(1.0, float(prev_box[3] - prev_box[1]))
    w2 = max(1.0, float(new_box[2] - new_box[0]))
    h2 = max(1.0, float(new_box[3] - new_box[1]))
    cx1, cy1 = float(prev_box[0] + prev_box[2]) * 0.5, float(prev_box[1] + prev_box[3]) * 0.5
    cx2, cy2 = float(new_box[0] + new_box[2]) * 0.5, float(new_box[1] + new_box[3]) * 0.5
    dc = float(np.hypot(cx2 - cx1, cy2 - cy1))
    ds = float(max(abs(w2 - w1) / w1, abs(h2 - h1) / h1))
    # If already locked as static, widen deadband to 1.6x so detector noise never breaks lock
    deadband_px = STABLE_BOX_DEADBAND_PX * 1.6 if was_static else STABLE_BOX_DEADBAND_PX
    deadband_s = STABLE_SIZE_DEADBAND * 1.5 if was_static else STABLE_SIZE_DEADBAND
    if (not camera_is_panning) and (dc <= deadband_px) and (ds <= deadband_s):
        return prev_box.copy(), True
    iou = float(compute_iou_matrix(prev_box.reshape(1, 4), new_box.reshape(1, 4))[0, 0])
    alpha = 0.45 if camera_is_panning else (MOVING_BOX_EMA_ALPHA if iou >= 0.35 else 0.65)
    smoothed = (alpha * new_box + (1.0 - alpha) * prev_box).astype(np.float32)
    return smoothed, False'''

assert old_smooth in src3, "smooth_and_lock_box not found in Cell 3"
src3 = src3.replace(old_smooth, new_smooth)
print("smooth_and_lock_box updated.")

# C. Update reassociate_canonical_track (match static objects reliably)
old_reassoc = '''def reassociate_canonical_track(
    raw_tid: int, box: np.ndarray, cls_name: str,
    canonical_tracks: dict[int, dict], active_canon_ids: set[int],
    tid_alias_map: dict[int, int], tid_offset: int,
) -> int:
    mapped_tid = raw_tid + tid_offset
    if mapped_tid in tid_alias_map:
        return tid_alias_map[mapped_tid]
    if mapped_tid in canonical_tracks:
        return mapped_tid
    fam_new = CLASS_FAMILY.get(cls_name, cls_name)
    cx_n, cy_n = float(box[0] + box[2]) * 0.5, float(box[1] + box[3]) * 0.5
    best_tid, best_score = None, 0.0
    for c_tid, info in canonical_tracks.items():
        if c_tid in active_canon_ids or info.get("hits", 0) < 2:
            continue
        if CLASS_FAMILY.get(info["cls_name"], info["cls_name"]) != fam_new:
            continue
        pbox = info["box"]
        iou = float(compute_iou_matrix(box.reshape(1, 4), pbox.reshape(1, 4))[0, 0])
        cx_p, cy_p = float(pbox[0] + pbox[2]) * 0.5, float(pbox[1] + pbox[3]) * 0.5
        dc = float(np.hypot(cx_n - cx_p, cy_n - cy_p))
        if (iou >= 0.58 or (iou >= 0.40 and dc <= 24.0)) and iou > best_score:
            best_score = iou
            best_tid = c_tid
    if best_tid is not None:
        tid_alias_map[mapped_tid] = best_tid
        return best_tid
    return mapped_tid'''

new_reassoc = '''def reassociate_canonical_track(
    raw_tid: int, box: np.ndarray, cls_name: str,
    canonical_tracks: dict[int, dict], active_canon_ids: set[int],
    tid_alias_map: dict[int, int], tid_offset: int,
) -> int:
    mapped_tid = raw_tid + tid_offset
    if mapped_tid in tid_alias_map:
        return tid_alias_map[mapped_tid]
    if mapped_tid in canonical_tracks:
        return mapped_tid
    fam_new = CLASS_FAMILY.get(cls_name, cls_name)
    cx_n, cy_n = float(box[0] + box[2]) * 0.5, float(box[1] + box[3]) * 0.5
    best_tid, best_score = None, 0.0
    for c_tid, info in canonical_tracks.items():
        if c_tid in active_canon_ids:
            continue
        fam_p = CLASS_FAMILY.get(info["cls_name"], info["cls_name"])
        pbox = info["box"]
        iou = float(compute_iou_matrix(box.reshape(1, 4), pbox.reshape(1, 4))[0, 0])
        cx_p, cy_p = float(pbox[0] + pbox[2]) * 0.5, float(pbox[1] + pbox[3]) * 0.5
        dc = float(np.hypot(cx_n - cx_p, cy_n - cy_p))
        # Match if same family OR if previously static in the same position
        is_same_obj = (fam_p == fam_new) or (info.get("is_static", False) and dc <= 32.0)
        if is_same_obj:
            if (iou >= 0.45 or (iou >= 0.28 and dc <= 32.0)) and iou > best_score:
                best_score = iou
                best_tid = c_tid
    if best_tid is not None:
        tid_alias_map[mapped_tid] = best_tid
        return best_tid
    return mapped_tid'''

assert old_reassoc in src3, "reassociate_canonical_track not found in Cell 3"
src3 = src3.replace(old_reassoc, new_reassoc)
print("reassociate_canonical_track updated.")

# D. Update font size (6px) and annotators (distinct Electric Cyan for stable objects)
old_annotators = '''txt_scale = 0.28  # Fixed 3px look (reference image jaisa small font)
txt_thickness = max(1, int(round(res_scale)))
txt_padding = max(3, int(round(2.0 * res_scale)))
print(f"Video: {video_info.width}x{video_info.height} | text_scale={txt_scale}, box_thickness={box_thickness}")

box_annotator = sv.BoxAnnotator(
    color=PALETTE,
    thickness=box_thickness,
    color_lookup=sv.ColorLookup.CLASS,
)
label_annotator = sv.LabelAnnotator(
    color=PALETTE,
    text_color=sv.Color.BLACK,
    text_scale=txt_scale,
    text_thickness=txt_thickness,
    text_padding=txt_padding,
    text_position=sv.Position.TOP_LEFT,
    color_lookup=sv.ColorLookup.CLASS,
)
mask_annotator = sv.MaskAnnotator(
    color=PALETTE,
    opacity=0.18,
    color_lookup=sv.ColorLookup.CLASS,
)
# Static objects ke liye plain white box annotator (no colorful fill)
static_box_annotator = sv.BoxAnnotator(
    color=sv.ColorPalette.from_hex(["#FFFFFF"]),
    thickness=1,
    color_lookup=sv.ColorLookup.CLASS,
)
static_label_annotator = sv.LabelAnnotator(
    color=sv.ColorPalette.from_hex(["#333333"]),
    text_color=sv.Color.WHITE,
    text_scale=txt_scale,
    text_thickness=1,
    text_padding=2,
    text_position=sv.Position.TOP_LEFT,
    color_lookup=sv.ColorLookup.CLASS,
)'''

new_annotators = '''txt_scale = 0.48  # Exact 6px font size (crisp, readable, clean)
txt_thickness = 1
txt_padding = max(3, int(round(2.5 * res_scale)))
print(f"Video: {video_info.width}x{video_info.height} | text_scale={txt_scale} (6px), box_thickness={box_thickness}")

box_annotator = sv.BoxAnnotator(
    color=PALETTE,
    thickness=box_thickness,
    color_lookup=sv.ColorLookup.CLASS,
)
label_annotator = sv.LabelAnnotator(
    color=PALETTE,
    text_color=sv.Color.BLACK,
    text_scale=txt_scale,
    text_thickness=txt_thickness,
    text_padding=txt_padding,
    text_position=sv.Position.TOP_LEFT,
    color_lookup=sv.ColorLookup.CLASS,
)
mask_annotator = sv.MaskAnnotator(
    color=PALETTE,
    opacity=0.18,
    color_lookup=sv.ColorLookup.CLASS,
)
# Dedicated distinct color for stable/background objects: Electric Cyan (#00E5FF)
# Clear visual separation: Stable = Cyan, Moving = Vibrant Multi-Color Palette
STATIC_COLOR_PALETTE = sv.ColorPalette.from_hex(["#00E5FF"])
static_box_annotator = sv.BoxAnnotator(
    color=STATIC_COLOR_PALETTE,
    thickness=box_thickness,
    color_lookup=sv.ColorLookup.CLASS,
)
static_label_annotator = sv.LabelAnnotator(
    color=STATIC_COLOR_PALETTE,
    text_color=sv.Color.BLACK,
    text_scale=txt_scale,
    text_thickness=txt_thickness,
    text_padding=txt_padding,
    text_position=sv.Position.TOP_LEFT,
    color_lookup=sv.ColorLookup.CLASS,
)'''

assert old_annotators in src3, "Annotators block not found in Cell 3"
src3 = src3.replace(old_annotators, new_annotators)
print("Annotators & 6px font updated.")

# E. Update tracking loop (stateful is_static with hysteresis + consistent disp_lbl)
old_loop_chunk = '''                    if tid_int in canonical_tracks:
                        box, is_static = smooth_and_lock_box(canonical_tracks[tid_int]["box"], raw_box, camera_is_panning)
                        hits = canonical_tracks[tid_int]["hits"] + 1
                    else:
                        box, is_static = raw_box.astype(np.float32), False
                        hits = 1'''

new_loop_chunk = '''                    was_static = canonical_tracks[tid_int].get("is_static", False) if tid_int in canonical_tracks else False
                    if tid_int in canonical_tracks:
                        box, is_static_box = smooth_and_lock_box(
                            canonical_tracks[tid_int]["box"], raw_box, camera_is_panning, was_static=was_static
                        )
                        hits = canonical_tracks[tid_int]["hits"] + 1
                    else:
                        box, is_static_box = raw_box.astype(np.float32), False
                        hits = 1'''

assert old_loop_chunk in src3, "old_loop_chunk not found in Cell 3"
src3 = src3.replace(old_loop_chunk, new_loop_chunk)
print("smooth_and_lock_box call updated.")

old_speed_block = '''                    # Speed calculation per track (EMA smoothed)
                    cx = float((box[0] + box[2]) / 2)
                    cy = float((box[1] + box[3]) / 2)
                    if tid_int in track_prev_center:
                        pcx, pcy = track_prev_center[tid_int]
                        spd_raw = float((cx - pcx) ** 2 + (cy - pcy) ** 2) ** 0.5
                    else:
                        spd_raw = 0.0
                    track_speed[tid_int] = spd_raw * 0.3 + track_speed.get(tid_int, 0.0) * 0.7
                    track_prev_center[tid_int] = (cx, cy)
                    spd_smooth = track_speed[tid_int]
                    fps_val = float(video_info.fps or 30.0)
                    if spd_smooth < 1.5:
                        spd_label = "standing"
                    elif spd_smooth < 10.0:
                        spd_label = "walking"
                    else:
                        spd_label = "moving"
                    spd_str = f"{spd_smooth / fps_val:.1f}h/s"
                    full_disp = f"{trim_label(disp_lbl)} {spd_label} {spd_str}"

                    canonical_tracks[tid_int] = {
                        "box": box,
                        "cls_name": cls_name,
                        "conf": float(conf),
                        "hits": hits,
                        "missed": 0,
                        "is_static": is_static,
                        "disp_lbl": disp_lbl,
                    }
                    # is_static=True -> color_id=-1 (plain white box), else colored box
                    color_id = -1 if is_static else tid_int % NUM_COLORS
                    all_boxes.append(box)
                    all_labels.append(full_disp)
                    all_color_ids.append(color_id)'''

new_speed_block = '''                    # Speed calculation per track (EMA smoothed)
                    cx = float((box[0] + box[2]) / 2)
                    cy = float((box[1] + box[3]) / 2)
                    if tid_int in track_prev_center:
                        pcx, pcy = track_prev_center[tid_int]
                        spd_raw = float((cx - pcx) ** 2 + (cy - pcy) ** 2) ** 0.5
                    else:
                        spd_raw = 0.0
                    track_speed[tid_int] = spd_raw * 0.25 + track_speed.get(tid_int, 0.0) * 0.75
                    track_prev_center[tid_int] = (cx, cy)
                    spd_smooth = track_speed[tid_int]
                    fps_val = float(video_info.fps or 30.0)

                    # Stateful is_static tracking with hysteresis (prevents flickering)
                    prev_static_streak = canonical_tracks[tid_int].get("static_streak", 0) if tid_int in canonical_tracks else 0
                    if is_static_box or spd_smooth < 2.5:
                        static_streak = min(30, prev_static_streak + 1)
                    else:
                        static_streak = max(0, prev_static_streak - 1)

                    if static_streak >= 2:
                        final_is_static = True
                    elif static_streak == 0 or spd_smooth > 5.0:
                        final_is_static = False
                    else:
                        final_is_static = was_static

                    is_person = any(w in cls_name.lower() for w in ["person", "man", "woman", "worker", "pedestrian", "dancer", "guest"])
                    if is_person:
                        spd_label = "standing" if spd_smooth < 1.5 else ("walking" if spd_smooth < 8.0 else "moving")
                        spd_str = f"{spd_smooth / fps_val:.1f}h/s"
                        full_disp = f"#{tid_int} {trim_label(disp_lbl)} | {spd_label} {spd_str}"
                    else:
                        full_disp = f"#{tid_int} {trim_label(disp_lbl)}"

                    canonical_tracks[tid_int] = {
                        "box": box,
                        "cls_name": cls_name,
                        "conf": float(conf),
                        "hits": hits,
                        "missed": 0,
                        "is_static": final_is_static,
                        "static_streak": static_streak,
                        "disp_lbl": full_disp,  # EXACT full_disp persisted so coasted frames never blink
                    }
                    # is_static=True -> color_id=-1 (distinct Electric Cyan box), else colorful track ID
                    color_id = -1 if final_is_static else tid_int % NUM_COLORS
                    all_boxes.append(box)
                    all_labels.append(full_disp)
                    all_color_ids.append(color_id)'''

assert old_speed_block in src3, "old_speed_block not found in Cell 3"
src3 = src3.replace(old_speed_block, new_speed_block)
print("speed & is_static hysteresis block updated.")

# F. Update coasting loop (solid hold + no premature drop)
old_coast = '''            for c_tid in list(canonical_tracks.keys()):
                if c_tid in matched_canon_ids:
                    continue
                info = canonical_tracks[c_tid]
                info["missed"] += 1
                max_hold = 3 if camera_is_panning else (TRACK_HOLD_STATIC_FRAMES if info["is_static"] else TRACK_HOLD_MOVING_FRAMES)
                if info["hits"] < 3 or info["missed"] > max_hold:
                    if info["missed"] > (TRACK_HOLD_STATIC_FRAMES + 20):
                        canonical_tracks.pop(c_tid, None)
                    continue
                if len(matched_box_arr) > 0:
                    ov_iou = float(np.max(compute_iou_matrix(info["box"].reshape(1, 4), matched_box_arr)))
                    if ov_iou > 0.65:
                        continue
                c_cid = get_or_add_cls_id(info["cls_name"])[0]
                frame_track_list.append({
                    "track_id": c_tid,
                    "cls": c_cid,
                    "cls_name": info["cls_name"],
                    "bbox": [round(float(v), 1) for v in info["box"]],
                    "conf": round(float(info["conf"]), 3),
                })
                all_boxes.append(info["box"])
                all_labels.append(trim_label(info["disp_lbl"]))
                all_color_ids.append(-1 if info["is_static"] else c_tid % NUM_COLORS)'''

new_coast = '''            for c_tid in list(canonical_tracks.keys()):
                if c_tid in matched_canon_ids:
                    continue
                info = canonical_tracks[c_tid]
                info["missed"] += 1
                max_hold = TRACK_HOLD_STATIC_FRAMES if info["is_static"] else TRACK_HOLD_MOVING_FRAMES
                if camera_is_panning:
                    max_hold = min(max_hold, 12)
                if info["missed"] > max_hold:
                    if info["missed"] > (TRACK_HOLD_STATIC_FRAMES + 30):
                        canonical_tracks.pop(c_tid, None)
                    continue
                if len(matched_box_arr) > 0:
                    ov_iou = float(np.max(compute_iou_matrix(info["box"].reshape(1, 4), matched_box_arr)))
                    if ov_iou > 0.65:
                        continue
                c_cid = get_or_add_cls_id(info["cls_name"])[0]
                frame_track_list.append({
                    "track_id": c_tid,
                    "cls": c_cid,
                    "cls_name": info["cls_name"],
                    "bbox": [round(float(v), 1) for v in info["box"]],
                    "conf": round(float(info["conf"]), 3),
                })
                all_boxes.append(info["box"])
                all_labels.append(info["disp_lbl"])  # Same exact label as live frame, zero blinking
                all_color_ids.append(-1 if info["is_static"] else c_tid % NUM_COLORS)'''

assert old_coast in src3, "old_coast block not found in Cell 3"
src3 = src3.replace(old_coast, new_coast)
print("coasting block updated.")

cells[3]['source'] = src3

# Save back into notebook
code_idx = 0
for cell in nb['cells']:
    if cell['cell_type'] == 'code':
        cell['source'] = cells[code_idx]['source']
        code_idx += 1

with open(NB_PATH, 'w', encoding='utf-8') as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print("Notebook successfully saved!")
