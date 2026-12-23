import argparse, json, time
import cv2
import numpy as np

RANGES = {'pink': [((163,30,120),(179,120,255)), ((0,30,120),(5,120,255))],
          'blue': [((95,100,65),(115,255,255))],
          'green': [((47,85,65),(78,255,255))]}

def detect(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    out, annotated = {}, frame.copy()
    for name, ranges in RANGES.items():
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in ranges:
            mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3),np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5,5),np.uint8))
        cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cs = sorted((c for c in cs if cv2.contourArea(c) >= 80), key=cv2.contourArea, reverse=True)
        if not cs or (len(cs)>1 and cv2.contourArea(cs[1]) > 0.3*cv2.contourArea(cs[0])):
            out[name] = None
            continue
        c = cs[0]; m = cv2.moments(c)
        x,y = m['m10']/m['m00'],m['m01']/m['m00']
        out[name] = {'xy':[round(x,2),round(y,2)], 'area':cv2.contourArea(c)}
        cv2.drawContours(annotated,[c],-1,(0,255,255),2)
        cv2.circle(annotated,(round(x),round(y)),4,(255,255,255),-1)
        cv2.putText(annotated,name,(round(x)+8,round(y)),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,0),3)
        cv2.putText(annotated,name,(round(x)+8,round(y)),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
    return out, annotated

def main():
    p=argparse.ArgumentParser(); p.add_argument('--image'); p.add_argument('--camera',default='/dev/video0'); p.add_argument('--prefix',default='marker_check'); a=p.parse_args()
    if a.image:
        frame=cv2.imread(a.image)
        if frame is None: raise SystemExit('Cannot read image')
        frames=[frame]
    else:
        cap=cv2.VideoCapture(a.camera,cv2.CAP_V4L2)
        if not cap.isOpened(): raise SystemExit('Cannot open camera')
        cap.set(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*'MJPG'))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480); cap.set(cv2.CAP_PROP_FPS,30)
        frames=[]
        try:
            for i in range(45):
                ok, frame=cap.read()
                if not ok: raise SystemExit('Camera frame failed')
                if i>=30: frames.append(frame.copy())
        finally: cap.release()
    results=[]
    for frame in frames:
        out, overlay=detect(frame); results.append(out)
    summary={}
    for name in RANGES:
        xy=np.array([r[name]['xy'] for r in results if r[name] is not None])
        summary[name]={'valid':len(xy),'total':len(frames),'median_xy':np.median(xy,axis=0).round(2).tolist() if len(xy) else None,'std_xy':xy.std(axis=0).round(2).tolist() if len(xy) else None}
    data={'image_size':[frame.shape[1],frame.shape[0]],'last_frame':out,'summary':summary}
    print(json.dumps(data,indent=2));
    for suffix,img in [('_raw.jpg',frame),('_overlay.jpg',overlay)]:
        if not cv2.imwrite(a.prefix+suffix,img): raise SystemExit('Image write failed')
    with open(a.prefix+'.json','w') as f: json.dump(data,f,indent=2)
if __name__=='__main__': main()
