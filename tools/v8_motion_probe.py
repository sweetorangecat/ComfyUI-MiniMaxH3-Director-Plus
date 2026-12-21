import cv2, glob, os, numpy as np
fs=sorted(glob.glob('/root/ComfyUI/output/FYJ8_*.mp4'))
print('n',len(fs))
for f in fs:
    cid=os.path.basename(f).split('_')[1]
    cap=cv2.VideoCapture(f); prev=None; diffs=[]; t=0
    n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps=cap.get(cv2.CAP_PROP_FPS) or 24
    while True:
        ok,fr=cap.read()
        if not ok: break
        g=cv2.cvtColor(cv2.resize(fr,(320,180)),cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev is not None: diffs.append(float(np.abs(g-prev).mean()))
        prev=g
    cap.release()
    if not diffs: print(cid,'nodata'); continue
    # 每 0.5s 窗口均值（12 帧）
    w=[round(float(np.mean(diffs[i:i+12])),2) for i in range(0,len(diffs),12)]
    print(cid, 'n=%d'%n, 'mean=%.2f'%np.mean(diffs), 'w=',w)
