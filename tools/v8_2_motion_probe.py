import json, glob, cv2, numpy as np
cuts=json.load(open('/root/fyj_v82/cuts_v7.json'))
g=[]
for c in cuts:
    cid=c['id']; dur=float(c['dur']); fps=24.0
    f=sorted(glob.glob(f'/root/ComfyUI/output/FYJ82_{cid}_*.mp4'))[0]
    cap=cv2.VideoCapture(f); prev=None; d=[]
    while True:
        ok,fr=cap.read()
        if not ok: break
        gr=cv2.cvtColor(cv2.resize(fr,(320,180)),cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev is not None: d.append(float(np.abs(gr-prev).mean()))
        prev=gr
    cap.release()
    d=np.array(d); w=max(1,int(round(dur*fps)))
    cs=np.concatenate([[0],np.cumsum(d)]); sums=cs[w:]-cs[:-w]
    best=float(sums.max()/w); first=float(d[:w].mean()); sg = best/max(first,.01)
    g.append(sg)
    print(cid, 'first=%.2f peak=%.2f gain=%.2f'%(first,best,sg))
print('AVG_GAIN', round(sum(g)/len(g),2), 'MAX', round(max(g),2))
