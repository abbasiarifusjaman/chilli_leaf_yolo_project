import argparse, json, shutil
from pathlib import Path
import yaml

def main():
    p=argparse.ArgumentParser(description='Create YOLOv7 full-image proxy detection labels from class-folder splits.')
    p.add_argument('--source',default='dataset'); p.add_argument('--output',default='dataset_yolov7')
    p.add_argument('--classes',default='configs/classes.json'); a=p.parse_args()
    src,out=Path(a.source),Path(a.output); classes=json.loads(Path(a.classes).read_text(encoding='utf-8'))
    for split in ('train','val','test'):
        for sub in ('images','labels'): (out/sub/split).mkdir(parents=True,exist_ok=True)
        for cid,c in enumerate(classes):
            folder=src/split/c
            if not folder.exists(): continue
            for img in folder.iterdir():
                if img.suffix.lower() not in {'.jpg','.jpeg','.png','.bmp','.webp'}: continue
                name=f'{c}_{img.stem}'
                dest=out/'images'/split/(name+'.jpg')
                try:
                    from PIL import Image
                    with Image.open(img) as im: im.convert('RGB').save(dest,quality=95)
                except Exception as e: print('Skip',img,e); continue
                # Single near-full-frame target: class x_center y_center width height
                (out/'labels'/split/(name+'.txt')).write_text(f'{cid} 0.5 0.5 0.98 0.98\n',encoding='utf-8')
    data={'train':str((out/'images/train').resolve()),'val':str((out/'images/val').resolve()),
          'test':str((out/'images/test').resolve()),'nc':len(classes),'names':classes}
    (out/'data.yaml').write_text(yaml.safe_dump(data,sort_keys=False),encoding='utf-8')
    print('Created proxy dataset:',out.resolve())
    print('WARNING: these are whole-image boxes, NOT lesion annotations. Do not compare mAP with classification accuracy.')
if __name__=='__main__': main()
