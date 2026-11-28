import argparse, subprocess, sys
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description='Train official YOLOv7 detection on full-image proxy labels.')
    p.add_argument('--repo',default='external/yolov7'); p.add_argument('--data',default='dataset_yolov7/data.yaml')
    p.add_argument('--epochs',type=int,default=30); p.add_argument('--img',type=int,default=416); p.add_argument('--batch',type=int,default=4)
    a=p.parse_args(); repo=Path(a.repo).resolve()
    trainer=repo/'train.py'
    if not trainer.exists(): raise SystemExit(f'YOLOv7 train.py not found at {trainer}. Clone https://github.com/WongKinYiu/yolov7')
    cfg=repo/'cfg'/'training'/'yolov7.yaml'
    weights='yolov7_training.pt'
    if not cfg.exists(): raise SystemExit(f'Expected config missing: {cfg}')
    cmd=[sys.executable,str(trainer),'--workers','0','--device','cpu','--batch-size',str(a.batch),'--data',str(Path(a.data).resolve()),
         '--img-size',str(a.img),str(a.img),'--cfg',str(cfg),'--weights',weights,'--name','chilli_yolov7_proxy','--epochs',str(a.epochs)]
    print('Running:', ' '.join(cmd)); print('This is a full-image proxy detection experiment, not lesion detection.')
    subprocess.run(cmd,cwd=repo,check=True)
if __name__=='__main__': main()
