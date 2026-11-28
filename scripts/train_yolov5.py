import argparse, subprocess, sys
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--repo',default='external/yolov5'); p.add_argument('--data',default='dataset')
    p.add_argument('--epochs',type=int,default=30); p.add_argument('--img',type=int,default=224)
    p.add_argument('--batch',type=int,default=8); p.add_argument('--workers',type=int,default=0)
    p.add_argument('--model',default='yolov5n-cls.pt'); p.add_argument('--name',default='chilli_yolov5')
    a=p.parse_args(); repo=Path(a.repo).resolve()
    trainer=repo/'classify'/'train.py'
    if not trainer.exists(): raise SystemExit(f'YOLOv5 classify trainer not found: {trainer}. Clone https://github.com/ultralytics/yolov5')
    cmd=[sys.executable,str(trainer),'--model',a.model,'--data',str(Path(a.data).resolve()),'--epochs',str(a.epochs),
         '--img',str(a.img),'--batch-size',str(a.batch),'--workers',str(a.workers),'--device','cpu','--name',a.name]
    print('Running:', ' '.join(cmd)); subprocess.run(cmd,cwd=repo,check=True)
if __name__=='__main__': main()
