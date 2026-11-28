import argparse, os
from ultralytics import YOLO

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',default='dataset'); p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--imgsz',type=int,default=224); p.add_argument('--batch',type=int,default=8)
    p.add_argument('--model',default='yolov8n-cls.pt'); p.add_argument('--workers',type=int,default=0)
    p.add_argument('--name',default='chilli_yolov8'); p.add_argument('--device',default='cpu')
    a=p.parse_args()
    if not os.path.isdir(os.path.join(a.data,'train')): raise SystemExit('Expected dataset/train/<class> folders. Run prepare_dataset.py first.')
    model=YOLO(a.model)
    project = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'runs', 'classify'))
    model.train(data=a.data,epochs=a.epochs,imgsz=a.imgsz,batch=a.batch,workers=a.workers,
                device=a.device,project=project,name=a.name,patience=15,plots=True,cache=False,
                cls_remap=False)
    print(f'Best weights: {os.path.join(project, a.name, "weights", "best.pt")}')
if __name__=='__main__': main()
