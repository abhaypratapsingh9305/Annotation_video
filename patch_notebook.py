"""Patch kaggle_video_annotator.ipynb with all visual features from reference image."""
import json

NB_PATH = r'd:\video\notebooks\kaggle_video_annotator.ipynb'

nb = json.load(open(NB_PATH, encoding='utf-8'))
cells = [c for c in nb['cells'] if c['cell_type'] == 'code']

# =========================================================
# CHANGE 1: Cell 1 (config) — Enable Pose
# =========================================================
src1 = ''.join(cells[1]['source'])

src1 = src1.replace(
    'USE_POSE = False                # True karne par human pose detect karega',
    'USE_POSE = True                 # True karne par human pose detect karega'
)
src1 = src1.replace(
    'DRAW_POSE_ON_VIDEO = False      # True karne par video par skeleton lines/dots dikhengi',
    'DRAW_POSE_ON_VIDEO = True       # True karne par video par skeleton lines/dots dikhengi'
)
cells[1]['source'] = src1
print('CHANGE1: Pose enabled')

# =========================================================
# CHANGE 2–5: Cell 3 (main processing) — all visual changes
# =========================================================
src3 = ''.join(cells[3]['source'])

# --- 2a. Fixed font size ---
old = 'txt_scale = round(min(0.85, max(0.45, 0.38 * res_scale)), 2)'
new = 'txt_scale = 0.28  # Fixed 3px look (reference image jaisa small font)'
assert old in src3, f'NOT FOUND: {old!r}'
src3 = src3.replace(old, new)
print('CHANGE2a: font size fixed to 0.28')

# --- 2b. Add static_box_annotator after mask_annotator ---
old = '''\
mask_annotator = sv.MaskAnnotator(
    color=PALETTE,
    opacity=0.18,
    color_lookup=sv.ColorLookup.CLASS,
)'''
new = '''\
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
assert old in src3, f'NOT FOUND: mask_annotator block'
src3 = src3.replace(old, new)
print('CHANGE2b: static_box_annotator added')

# --- 2c. Speed tracking dicts ---
old = 'track_cls_votes: dict[int, Counter] = {}\ntrack_is_vlm: set[int] = set()'
new = '''\
track_cls_votes: dict[int, Counter] = {}
track_is_vlm: set[int] = set()
track_prev_center: dict[int, tuple] = {}  # Speed: tid -> prev (cx,cy)
track_speed: dict[int, float] = {}         # Speed: tid -> smoothed px/frame'''
assert old in src3, f'NOT FOUND: track_cls_votes block'
src3 = src3.replace(old, new)
print('CHANGE2c: speed tracking dicts added')

# --- 2d. Speed calc + is_static marker inside tracked_det loop ---
old = '''\
                    canonical_tracks[tid_int] = {
                        "box": box,
                        "cls_name": cls_name,
                        "conf": float(conf),
                        "hits": hits,
                        "missed": 0,
                        "is_static": is_static,
                        "disp_lbl": disp_lbl,
                    }
                    color_id = tid_int % NUM_COLORS
                    all_boxes.append(box)
                    all_labels.append(trim_label(disp_lbl))
                    all_color_ids.append(color_id)'''
new = '''\
                    # Speed calculation per track (EMA smoothed)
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
assert old in src3, f'NOT FOUND: canonical_tracks append block'
src3 = src3.replace(old, new)
print('CHANGE2d: speed calc + static marker in main loop')

# --- 2e. Coasted tracks - static marker ---
old = '''\
                all_boxes.append(info["box"])
                all_labels.append(trim_label(info["disp_lbl"]))
                all_color_ids.append(c_tid % NUM_COLORS)'''
new = '''\
                all_boxes.append(info["box"])
                all_labels.append(trim_label(info["disp_lbl"]))
                all_color_ids.append(-1 if info["is_static"] else c_tid % NUM_COLORS)'''
assert old in src3, f'NOT FOUND: coasted tracks color append'
src3 = src3.replace(old, new)
print('CHANGE2e: coasted tracks static marker')

# --- 2f. Replace render block: static/moving split + HUD overlay ---
old = '''\
        if all_boxes:
            merged_det = sv.Detections(
                xyxy=np.array(all_boxes, dtype=np.float32),
                confidence=np.ones(len(all_boxes), dtype=np.float32),
                class_id=np.array(all_color_ids, dtype=int),
            )
            annotated = box_annotator.annotate(scene=annotated, detections=merged_det)
            annotated = label_annotator.annotate(scene=annotated, detections=merged_det, labels=all_labels)

        sink.write_frame(annotated)'''
new = '''\
        if all_boxes:
            boxes_arr = np.array(all_boxes, dtype=np.float32)
            cids_arr = np.array(all_color_ids, dtype=int)
            lbls_list = list(all_labels)
            # Static objects (color_id==-1): plain white thin box only
            static_mask = cids_arr == -1
            moving_mask = ~static_mask
            if np.any(static_mask):
                s_det = sv.Detections(
                    xyxy=boxes_arr[static_mask],
                    confidence=np.ones(int(static_mask.sum()), dtype=np.float32),
                    class_id=np.zeros(int(static_mask.sum()), dtype=int),
                )
                s_lbls = [l for l, m in zip(lbls_list, static_mask.tolist()) if m]
                annotated = static_box_annotator.annotate(scene=annotated, detections=s_det)
                annotated = static_label_annotator.annotate(scene=annotated, detections=s_det, labels=s_lbls)
            # Moving objects: vibrant colored box
            if np.any(moving_mask):
                m_det = sv.Detections(
                    xyxy=boxes_arr[moving_mask],
                    confidence=np.ones(int(moving_mask.sum()), dtype=np.float32),
                    class_id=cids_arr[moving_mask],
                )
                m_lbls = [l for l, m in zip(lbls_list, moving_mask.tolist()) if m]
                annotated = box_annotator.annotate(scene=annotated, detections=m_det)
                annotated = label_annotator.annotate(scene=annotated, detections=m_det, labels=m_lbls)

        # HUD overlay: frame counter + camera state at bottom-left
        h_frm, w_frm = annotated.shape[:2]
        cam_state = "panning" if camera_is_panning else "static"
        hud_txt = f"frame {frame_idx}  camera: {cam_state}"
        cv2.putText(annotated, hud_txt, (8, h_frm - 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(annotated, hud_txt, (8, h_frm - 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        # Progress bar at very bottom of frame
        if total_frames > 0:
            bar_w = int(w_frm * frame_idx / max(1, total_frames))
            cv2.rectangle(annotated, (0, h_frm - 6), (w_frm, h_frm), (30, 30, 30), -1)
            cv2.rectangle(annotated, (0, h_frm - 6), (bar_w, h_frm), (0, 200, 100), -1)

        sink.write_frame(annotated)'''
assert old in src3, f'NOT FOUND: render block'
src3 = src3.replace(old, new)
print('CHANGE2f: render block replaced with static/moving split + HUD')

cells[3]['source'] = src3

# =========================================================
# Write back to notebook
# =========================================================
code_idx = 0
for cell in nb['cells']:
    if cell['cell_type'] == 'code':
        cell['source'] = cells[code_idx]['source']
        code_idx += 1

with open(NB_PATH, 'w', encoding='utf-8') as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print('\nALL CHANGES SAVED to notebook.')
