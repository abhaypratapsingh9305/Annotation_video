import json
import ast

nb_path = r'd:\video\notebooks\kaggle_video_annotator.ipynb'
with open(nb_path, encoding='utf-8') as f:
    nb = json.load(f)

c8_src = ''.join(nb['cells'][8]['source'])

old_yolo_block = '''                    y_boxes, y_scores, y_cls = filter_valid_detections(
                        y_boxes, y_scores, y_cls, video_info.width, video_info.height, max_area_frac=0.88
                    )
                    if len(y_boxes) > 0:
                        det_boxes_parts.append(y_boxes)
                        det_conf_parts.append(y_scores)
                        det_cls_parts.append(y_cls)'''

new_yolo_block = '''                    y_boxes, y_scores, y_cls = filter_valid_detections(
                        y_boxes, y_scores, y_cls, video_info.width, video_info.height, max_area_frac=0.88
                    )
                    if len(y_boxes) > 0:
                        # Clean out random noisy YOLO COCO false positives (e.g. floor spots called frisbee/kite)
                        y_names_list = [id_to_cls.get(int(ci), "").lower() for ci in y_cls]
                        y_keep = []
                        for y_n, sc in zip(y_names_list, y_scores):
                            if y_n in ("frisbee", "kite", "snowboard", "surfboard", "skateboard") and sc < 0.45:
                                y_keep.append(False)
                            elif y_n in ("sports ball", "baseball glove") and sc < 0.35:
                                y_keep.append(False)
                            else:
                                y_keep.append(True)
                        y_keep_arr = np.array(y_keep, dtype=bool)
                        if np.any(y_keep_arr):
                            y_boxes = y_boxes[y_keep_arr]
                            y_scores = y_scores[y_keep_arr]
                            y_cls = y_cls[y_keep_arr]
                            det_boxes_parts.append(y_boxes)
                            det_conf_parts.append(y_scores)
                            det_cls_parts.append(y_cls)'''

if old_yolo_block in c8_src:
    c8_src = c8_src.replace(old_yolo_block, new_yolo_block)
    ast.parse(c8_src)
    nb['cells'][8]['source'] = [l + '\n' for l in c8_src.splitlines()]
    with open(nb_path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print('YOLO false positive filter applied and AST verified!')
else:
    print('Target block not found')
