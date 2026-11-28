import argparse
from PIL import Image
from ultralytics import YOLO

def main():
    p=argparse.ArgumentParser(); p.add_argument('--weights',required=True); p.add_argument('--image',required=True); a=p.parse_args()
    model=YOLO(a.weights); result=model.predict(source=a.image,device='cpu',verbose=False)[0]
    probs=result.probs
    if probs is None: raise SystemExit('The supplied weights do not appear to be a YOLO classification model.')
    idx=int(probs.top1); name=result.names[idx]; conf=float(probs.top1conf)
    print(f'Prediction: {name}\nConfidence: {conf:.4f} ({conf*100:.2f}%)')
    print('Top 5:')
    for i in probs.top5: print(f'  {result.names[int(i)]}: {float(probs.data[int(i)]):.4f}')
if __name__=='__main__': main()
