import cv2, glob, os, numpy as np
for tag,pref in [('V8.2','FYJ82'),('V8.3','FYJ83')]:
    vals={}
    for f in sorted(glob.glob(f'/root/ComfyUI/output/{pref}_*.mp4')):
        cid=os.path.basename(f).split('_')[1]
        if cid=='final': continue
        cap=cv2.VideoCapture(f); prev=None; d=[]
        while True:
            ok,fr=cap.read()
            if not ok: break
            g=cv2.cvtColor(cv2.resize(fr,(320,180)),cv2.COLOR_BGR2GRAY).astype(np.float32)
            if prev is not None: d.append(float(np.abs(g-prev).mean()))
            prev=g
        cap.release()
        if d: vals[cid]=float(np.mean(d))
    ids=sorted(vals)
    print(tag,'n=',len(ids),'MEAN=%.2f'%(sum(vals.values())/len(vals)))
    print(' '.join(f'{i}:{vals[i]:.1f}' for i in ids))
    globals()['V_'+tag.replace('.','_')]=vals
a=V_V8_2; b=V_V8_3
print('=== DELTA ===')
print(' '.join(f'{i}:{b[i]-a[i]:+.1f}' for i in sorted(b) if i in a))
