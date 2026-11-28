"""Patch static vs moving object classification and coloring in kaggle_video_annotator.ipynb."""
import json
import ast

NB_PATH = r'd:\video\notebooks\kaggle_video_annotator.ipynb'
nb = json.load(open(NB_PATH, encoding='utf-8'))

# Cell 8 is the main processing loop cell
c8 = nb['cells'][8]
src = ''.join(c8['source'])

# 1. Update smooth_and_lock_box call inside loop to check raw_box displacement
old_smooth_call = """                    was_static = canonical_tracks[tid_int].get("is_static", False) if tid_int in canonical_tracks else False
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

new_smooth_call = """                    was_static = canonical_tracks[tid_int].get("is_static", False) if tid_int in canonical_tracks else False
                    if tid_int in canonical_tracks:
                        flow_propagated_b = canonical_tracks[tid_int]["box"]
                        # Check displacement between optical flow box and detector box
                        box_locked, is_static_box = smooth_and_lock_box(
                            flow_propagated_b, raw_box, camera_is_panning, was_static=was_static
                        )
                        if is_static_box:
                            box = flow_propagated_b.copy()
                        else:
                            box = (0.60 * raw_box + 0.40 * flow_propagated_b).astype(np.float32)
                        hits = canonical_tracks[tid_int]["hits"] + 1
                    else:
                        box, is_static_box = raw_box.astype(np.float32), False
                        hits = 1"""

assert old_smooth_call in src, "old_smooth_call not found"
src = src.replace(old_smooth_call, new_smooth_call)
print("Updated smooth_and_lock_box call.")

# 2. Update static vs moving classification logic
old_static_logic = """                    # Stateful is_static tracking with hysteresis (prevents flickering)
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
                    color_id = -1 if final_is_static else tid_int % NUM_COLORS"""

new_static_logic = """                    # Movable classes (people, vehicles, carts, animals) always get distinct vibrant colors
                    MOVABLE_ENTITIES = {
                        "person", "man", "woman", "child", "boy", "girl", "pedestrian", "worker", "cyclist",
                        "rider", "driver", "dancer", "guest", "shopper", "customer",
                        "car", "truck", "bus", "van", "suv", "vehicle", "cart", "shopping cart", "stroller",
                        "motorcycle", "bicycle", "bike", "forklift", "train", "boat",
                        "dog", "cat", "horse", "animal", "bird"
                    }
                    is_movable = any(w in cls_name.lower().replace("_", " ").split() or w in cls_name.lower() for w in MOVABLE_ENTITIES)
                    is_person = any(w in cls_name.lower() for w in ["person", "man", "woman", "worker", "pedestrian", "dancer", "guest", "shopper"])

                    # If movable entity, it is a moving foreground object (vibrant colored box)
                    # If background/shelf item (carton, shelf, lamp, chair, table), it is static (Electric Cyan box)
                    if is_movable:
                        final_is_static = False
                    elif spd_smooth > 4.0 and not is_static_box:
                        final_is_static = False  # item being actively carried/moved by someone
                    else:
                        final_is_static = True   # stationary background object

                    if is_person:
                        spd_label = "standing" if spd_smooth < 1.5 else ("walking" if spd_smooth < 8.0 else "moving")
                        spd_str = f"{spd_smooth / fps_val:.1f}h/s"
                        full_disp = f"#{tid_int} {trim_label(disp_lbl)} | {spd_label} {spd_str}"
                    elif is_movable and spd_smooth >= 1.5:
                        spd_str = f"{spd_smooth / fps_val:.1f}h/s"
                        full_disp = f"#{tid_int} {trim_label(disp_lbl)} | moving {spd_str}"
                    else:
                        full_disp = f"#{tid_int} {trim_label(disp_lbl)}"

                    canonical_tracks[tid_int] = {
                        "box": box,
                        "cls_name": cls_name,
                        "conf": float(conf),
                        "hits": hits,
                        "missed": 0,
                        "is_static": final_is_static,
                        "static_streak": 30 if final_is_static else 0,
                        "disp_lbl": full_disp,  # EXACT full_disp persisted so coasted frames never blink
                    }
                    # is_static=True -> color_id=-1 (distinct Electric Cyan box for background objects)
                    # is_static=False -> vibrant individual color from PALETTE for people, carts, vehicles
                    color_id = -1 if final_is_static else tid_int % NUM_COLORS"""

assert old_static_logic in src, "old_static_logic not found"
src = src.replace(old_static_logic, new_static_logic)
print("Updated static vs moving classification logic.")

# Save back to notebook as list of lines
c8['source'] = src.splitlines(True)

with open(NB_PATH, 'w', encoding='utf-8') as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print("Notebook patched and saved successfully!")
