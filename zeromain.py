import os
import sys
import json
import ctypes
from statistics import mean
import numpy as np

try:
    from nudenet import NudeDetector
except ImportError as e:
    ctypes.windll.user32.MessageBoxW(0, f"AI 모듈을 불러올 수 없습니다.\n{str(e)}", "오류", 0x10)
    sys.exit(1)

class NumpyEncoder(json.JSONEncoder):
    """ JSON 변환 시 Numpy 타입을 지원하기 위한 인코더 """
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyEncoder, self).default(obj)

def get_model_path():
    import os, sys
    if getattr(sys, 'frozen', False):
        _base_dir = os.path.dirname(sys.executable) 
    else:
        _base_dir = os.path.dirname(os.path.abspath(__file__)) 

    _model_abs_path = os.path.join(_base_dir, "dat", "640m.onnx")
    return _model_abs_path

def main():
    if len(sys.argv) < 3:
        print("Usage: process_ai.exe <input_json_path> <output_json_path>")
        sys.exit(1)
        
    in_json = sys.argv[1]
    out_json = sys.argv[2]
    
    model_path = get_model_path()
    
    if not os.path.exists(model_path):
        ctypes.windll.user32.MessageBoxW(0, f"AI 모델 파일을 찾을 수 없습니다.\n\n경로: {model_path}", "오류", 0x10)
        with open(out_json, 'w', encoding='utf-8') as f:
            json.dump({}, f)
        sys.exit(1)

    try:
        detector = NudeDetector(model_path, inference_resolution=640)
    except Exception as e:
        ctypes.windll.user32.MessageBoxW(0, f"AI 모델 초기화에 실패했습니다.\n\n상세내용: {str(e)}", "오류", 0x10)
        sys.exit(1)
    try:
        with open(in_json, 'r', encoding='utf-8') as f:
            tasks = json.load(f)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
        
    if not tasks:
        with open(out_json, 'w', encoding='utf-8') as f:
            json.dump({}, f)
        return

    output_results = {}
    
    TOP_RISK = {
        "PATTERN1",
        "PATTERN2",
        "PATTERN3",
        "PATTERN4"
    }
    
    for task in tasks:
        md5 = task.get('md5')
        imgs = task.get('imgs', [])
        
        if not imgs:
            continue
            
        try:
            batch_results = detector.detect_batch(imgs)
            
            all_dets = []
            for d in batch_results:
                all_dets.extend(d)
                
            total_det_count = len(all_dets)
            total_scores = [float(o.get("score", 0.0) if isinstance(o, dict) else getattr(o, "score", 0.0)) for o in all_dets]
            avg_score = mean(total_scores) if total_scores else 0.0
            
            risk_flag = ""
            for det in all_dets:
                cls = (det.get("class") if isinstance(det, dict) else getattr(det, "class", None))
                if cls is None:
                    cls = (det.get("label") if isinstance(det, dict) else getattr(det, "label", None))
                
                cls = (cls or "").strip().upper()
                
                if cls in TOP_RISK:
                    risk_flag = "★"
                    break
                    
            det30 = batch_results[0] if len(batch_results) > 0 else []
            det60 = batch_results[1] if len(batch_results) > 1 else []

            output_results[md5] = {
                "det30": det30,
                "det60": det60,
                "imgs": imgs,
                "total_det_count": total_det_count,
                "avg_score": float(avg_score),
                "risk_flag": risk_flag,
                "error": None
            }
        except Exception as e:
            output_results[md5] = {
                "error": str(e)
            }

    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(output_results, f, ensure_ascii=False, cls=NumpyEncoder)

if __name__ == "__main__":
    main()
