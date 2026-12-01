"""基于颜色的人脸分割。安装 NumPy 和 Pillow 后，运行 python project3.py 可复现实验。

输入照片、标注和定位模型在 inputs 目录，输出保存在 results 目录。
segment() 只接收 8 位 RGB 图像，不读取文件名和参考标注。
检测框按（左、上、右、下）存储，右边界和下边界不包含在框内。
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageFilter


def rgb_to_ycbcr(rgb):
    """按全范围 BT.601 计算亮度和色度。灰色像素的两个色度分量均为 128。"""
    r, g, b = np.moveaxis(rgb.astype(np.float32), -1, 0)
    y = .299*r + .587*g + .114*b
    return y, 128.0 + .564334*(b-y), 128.0 + .713267*(r-y)


@lru_cache(maxsize=1)
def _model():
    """读取正脸级联的特征和各级阈值，将每个弱分类器的输出预先存入查找表。"""
    name = 'lbpcascade_frontalface_opencv.xml'
    path = ROOT / 'inputs' / 'models' / name
    if not path.is_file():
        raise FileNotFoundError(f'缺少正脸定位模型：{path}')
    root = ET.parse(path).getroot().find('cascade')
    if (root is None or root.findtext('featureType') != 'LBP' or
            root.findtext('width') != '24' or root.findtext('height') != '24'):
        raise ValueError('需要使用随包提供的 24×24 正脸 LBP 级联模型。')
    features = [tuple(map(int, t.findtext('rect').split())) for t in root.find('features')]
    stages = []
    for stage in root.find('stages'):
        nodes = []
        for tree in stage.find('weakClassifiers'):
            left, right, fi, *bitset = map(int, tree.findtext('internalNodes').split())
            leaves = list(map(float, tree.findtext('leafValues').split()))
            if left != 0 or right != -1 or len(bitset) != 8:
                raise ValueError('当前实现要求每个弱分类器只有两个叶节点。')
            scores = [leaves[0] if (bitset[k//32] >> (k % 32)) & 1 else leaves[1]
                      for k in range(256)]
            nodes.append((features[fi], np.asarray(scores, dtype=np.float32)))
        stages.append((float(stage.findtext('stageThreshold')), nodes))
    return stages


def _lbp_codes(sat, h, w):
    """用积分图求各矩形块的灰度和，与中心块比较。左上块对应最高位，其余按顺时针排列。"""
    sums = sat[h:, w:] - sat[:-h, w:] - sat[h:, :-w] + sat[:-h, :-w]
    nr, nc = sums.shape[0]-2*h, sums.shape[1]-2*w
    middle = sums[h:h+nr, w:w+nc]
    code = np.zeros_like(middle, dtype=np.uint8)
    for i, j in ((0,0), (0,1), (0,2), (1,2), (2,2), (2,1), (2,0), (1,0)):
        code <<= 1
        code |= sums[i*h:i*h+nr, j*w:j*w+nc] >= middle
    return code


def _scan_level(gray):
    sat = np.pad(gray, ((1,0),(1,0))).cumsum(0, dtype=np.int32).cumsum(1, dtype=np.int32)
    # 只把通过本级阈值的窗口送入下一级。
    ys, xs = np.mgrid[0:gray.shape[0]-23:2, 0:gray.shape[1]-23:2].reshape(2, -1)
    maps = {}
    for threshold, trees in _model():
        if not ys.size:
            break
        score = np.zeros(ys.size, dtype=np.float32)
        for (fx, fy, w, h), lut in trees:
            if (h,w) not in maps:
                maps[h,w] = _lbp_codes(sat, h, w)
            score += lut[maps[h,w][ys+fy, xs+fx]]
        keep = score >= threshold-1e-7
        ys, xs = ys[keep], xs[keep]
    return xs, ys


def _merge_boxes(hits):
    """合并不同位置或尺度上的重叠窗口。至少三个窗口相互支持时才保留检测框。"""
    if not hits:
        return []
    a = np.asarray(hits, dtype=np.float64)
    sizes = (a[:, 2]-a[:, 0])*(a[:, 3]-a[:, 1])
    def overlaps(one, size):
        w = np.maximum(0, np.minimum(one[2], a[:,2])-np.maximum(one[0], a[:,0]))
        h = np.maximum(0, np.minimum(one[3], a[:,3])-np.maximum(one[1], a[:,1]))
        intersection = w*h
        return intersection / (size+sizes-intersection)
    support = np.array([np.count_nonzero(overlaps(row, area) >= .45)
                        for row, area in zip(a,sizes)])
    active = np.ones(len(a), dtype=bool)
    out = []
    for k in np.argsort(-support, kind='stable'):
        if not active[k] or support[k] < 3:
            continue
        iou = overlaps(a[k], sizes[k])
        group = (iou >= .45) & active
        if np.count_nonzero(group) >= 3:
            out.append(tuple(map(int, np.rint(np.mean(a[group], axis=0)))))
            active[iou >= .20] = False
    return sorted(out)


def locate_faces(y):
    """在灰度图的多个尺度上搜索正脸，将检测框坐标换算回原图。"""
    gray = Image.fromarray(np.clip(y+0.5, 0, 255).astype(np.uint8))
    W, H = gray.size
    scale = min(1., 480. / max(W,H))
    hits = []
    while min(round(W*scale), round(H*scale)) >= 24:
        w, h = round(W*scale), round(H*scale)
        level = np.asarray(gray.resize((w,h), Image.Resampling.BILINEAR))
        xs, ys = _scan_level(level)
        hits.extend(zip(xs*W/w, ys*H/h, (xs+24)*W/w, (ys+24)*H/h))
        scale /= 1.13
    return _merge_boxes(hits)


def segment(rgb_uint8):
    """返回三种原图大小的布尔掩膜和检测框坐标。

    baseline 是全图肤色阈值的结果，shape_mask 是检测框内的椭圆。
    mask 在椭圆内按肤色筛选像素，再做闭运算连接小缺口。没有检测框时，
    后两种掩膜均为空；肤色阈值的结果仍然保留，用于对照。
    """
    rgb = np.asarray(rgb_uint8)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 1:
        raise ValueError('输入必须是非空的三通道 RGB 图像，数据类型为 uint8。')
    y, cb, cr = rgb_to_ycbcr(rgb)
    baseline = (y >= 25) & (cb >= 77) & (cb <= 127) & (cr >= 133) & (cr <= 173)
    boxes = locate_faces(y)
    shape_mask = np.zeros(y.shape, dtype=bool)
    mask = np.zeros_like(shape_mask)
    H, W = y.shape
    for x0, y0, x1, y1 in boxes:
        w, h = x1-x0, y1-y0
        if min(w,h) < 1:
            continue
        cx, cy = x0+.5*w, y0+.52*h
        rx, ry = .46*w, .55*h
        l, r = max(0, int(np.floor(cx-rx))), min(W, int(np.ceil(cx+rx)))
        t, b = max(0, int(np.floor(cy-ry))), min(H, int(np.ceil(cy+ry)))
        yy, xx = np.ogrid[t:b, l:r]
        dist = ((xx+.5-cx)/rx)**2 + ((yy+.5-cy)/ry)**2
        ellipse = dist <= 1.
        bb, rr, lum = cb[t:b,l:r], cr[t:b,l:r], y[t:b,l:r]
        accepted = baseline[t:b,l:r].copy()
        samples = accepted & (dist < .65) & (lum >= 45)
        if samples.sum() >= 20:
            cb0, cr0 = np.median(bb[samples]), np.median(rr[samples])
            # 根据框内肤色样点的中位数，补回色度接近的像素，例如脸部高光。
            local = ((bb-cb0)/16.)**2 + ((rr-cr0)/20.)**2 <= 1.
            accepted |= local & (lum >= 25) & (rr > bb)
        selected = accepted & ellipse
        radius = min(3, max(1, round(min(w,h)/90)))
        k = 2*radius+1
        clean = Image.fromarray(selected.astype(np.uint8)*255)
        clean = clean.filter(ImageFilter.MaxFilter(k)).filter(ImageFilter.MinFilter(k))
        mask[t:b,l:r] |= ellipse & (np.asarray(clean) > 0)
        shape_mask[t:b,l:r] |= ellipse
    return {'baseline':baseline, 'shape_mask':shape_mask, 'mask':mask, 'boxes':boxes}


import argparse
import csv
import hashlib
import json
from time import perf_counter
from PIL import ImageDraw, ImageFont, ImageOps


ROOT = Path(__file__).resolve().parent
METHODS = ('rgb', 'baseline', 'shape_mask', 'mask')

def load_sample(s):
    """读取原图，并按标注的面部多边形生成参考掩膜。"""
    with Image.open(ROOT/s['path']) as im:
        rgb = np.asarray(im.convert('RGB'))
    h, w = rgb.shape[:2]
    assert (w,h) == (s['width'],s['height'])
    gt = Image.new('1',(w,h))
    ImageDraw.Draw(gt).polygon([tuple(pt) for pt in s['polygon']], fill=1)
    return rgb,np.asarray(gt,dtype=bool)

def fit_rgb(dev):
    # 每张开发图等量采点，避免近景的人脸占主导。测试图标注不参与设参。
    pixels=[]
    for s in dev:
        rgb,g = load_sample(s)
        p = rgb[g].astype(float)
        pixels.append(p[np.linspace(0,len(p)-1,2048).astype(int)])
    p=np.concatenate(pixels)
    mu=p.mean(axis=0)
    d=float(np.quantile(np.linalg.norm(p-mu,axis=1),.90))
    return mu,d

def metrics(m,g):
    """统计命中、多分和漏分的像素数，再计算交并比、精确率、召回率和 Dice 系数。"""
    m=np.asarray(m,bool)
    assert m.shape==g.shape
    tp=int((m&g).sum()); fp=int((m&~g).sum()); fn=int((~m&g).sum())
    return dict(tp=tp,fp=fp,fn=fn,iou=tp/max(tp+fp+fn,1),
                precision=tp/max(tp+fp,1), recall=tp/max(tp+fn,1),
                dice=2*tp/max(2*tp+fp+fn,1))

def image_mask(m):
    return Image.fromarray(np.asarray(m,dtype='uint8')*255)

def error_view(rgb,m,g):
    """将命中、多分、漏分的像素分别标成绿、橙、蓝色。"""
    e=(rgb*.22).astype('uint8')
    e[m&g]=[50,187,136]; e[m&~g]=[244,133,40]; e[~m&g]=[80,138,238]
    return Image.fromarray(e)

def font(px):
    for name in ['arial.ttf','DejaVuSans.ttf']:
        try:return ImageFont.truetype(name,px,layout_engine=ImageFont.Layout.BASIC)
        except OSError:pass
    return ImageFont.load_default(size=px)

def board(example,out):
    # 每一行是同一张图；最后一列围绕人工面部区域放大，便于观察边界偏差。
    widths=[226,226,226,226]; height=211; header=40
    canvas=Image.new('RGB',(sum(widths),header+height*len(example)), 'white')
    draw=ImageDraw.Draw(canvas)
    for j,v in enumerate(['Input / reference','YCbCr only','Final mask overlay','Error (face detail)']):
        draw.text((j*226+8,10),v,fill='#26343b',font=font(18))
    for i,(s,rgb,g,res,score) in enumerate(example):
        y=header+i*height
        a=rgb.copy()
        outline=Image.fromarray(a)
        pts=[tuple(p) for p in s['polygon']]
        ImageDraw.Draw(outline).line(pts+[pts[0]],fill=(51,207,205),width=max(2,rgb.shape[1]//200))
        m=res['mask']
        overlay=np.array(rgb*.30,dtype=np.uint8);overlay[m]=rgb[m]
        er=error_view(rgb,m,g)
        xl,yt,xr,yb=s['box']; margin=max(10,int(max(xr-xl,yb-yt)*.32))
        er=er.crop((max(0,xl-margin),max(0,yt-margin),min(er.width,xr+margin),min(er.height,yb+margin)))
        for j,im in enumerate([outline,image_mask(res['baseline']).convert('RGB'),Image.fromarray(overlay),er]):
            cell=ImageOps.pad(im,(218,173),method=Image.Resampling.LANCZOS,color='#e8edee')
            canvas.paste(cell,(j*226+4,y+4))
        draw.text((5,y+180),str(s['id']),fill='#23333b',font=font(17))
        draw.text((2*226+4,y+180),f"IoU {score['iou']:.3f}", fill='#23333b',font=font(17))
        draw.line((0,y+height-1,canvas.width,y+height-1),fill='#b0bdc0')
    canvas.save(out,quality=94)

def run(out):
    out.mkdir(parents=True,exist_ok=True)
    data=json.loads((ROOT/'inputs'/'dataset.json').read_text(encoding='utf-8-sig'))
    samples=data['samples']; dev=[s for s in samples if s['split']=='calibration']
    tests=[s for s in samples if s['split']=='test']
    assert dev and tests and len(samples)==len(dev)+len(tests)
    assert not {s['person'] for s in dev} & {s['person'] for s in tests}
    mu,d=fit_rgb(dev)
    rows=[]; saved={}; clocks={}
    for s in samples:
        rgb,g=load_sample(s); sid=str(s['id'])
        assert Path(sid).name==sid and sid not in saved
        for cond in (('original','dark60') if s['split']=='test' else ('original',)):
            img=rgb if cond=='original' else np.rint(rgb*.60).astype(np.uint8)
            start=perf_counter(); res=segment(img); dur=perf_counter()-start
            res['rgb']=np.linalg.norm(img.astype(float)-mu,axis=2)<=d
            for method in METHODS:
                mm=res[method]
                assert np.asarray(mm).dtype==np.bool_ and mm.shape==g.shape
                score=metrics(mm,g)
                rows.append(dict(id=sid,split=s['split'],condition=cond,method=method,
                                 **score,boxes=len(res.get('boxes',[]))))
            if cond=='original':
                clocks[sid]=dur
                folder=out/sid;folder.mkdir(exist_ok=True)
                image_mask(g).save(folder/'reference.png')
                for method in METHODS:image_mask(res[method]).save(folder/(method+'.png'))
                error=np.asarray(error_view(img,res['mask'],g)).copy()
                error[~(res['mask']|g)]=0
                Image.fromarray(error).save(folder/'errors.png')
                cut=Image.fromarray(np.where(res['mask'][:,:,None],rgb,0)).convert('RGBA')
                cut.putalpha(image_mask(res['mask']));cut.save(folder/'face.png')
                saved[sid]=(s,rgb,g,res,metrics(res['mask'],g))
        print('已完成',sid,flush=True)
    summary={}
    # 只对测试图逐张求指标再取平均，漏检的图也计入。
    for condition in ['original','dark60']:
        summary[condition]={}
        for method in METHODS:
            group=[r for r in rows if r['split']=='test' and r['condition']==condition and r['method']==method]
            summary[condition][method]={k:float(np.mean([r[k] for r in group])) for k in ['iou','dice','precision','recall']}
    for split in ['calibration','test']:
        ex=[saved[str(s['id'])] for s in samples if s['split']==split]
        for j in range(0,len(ex),3):
            board(ex[j:j+3],out/f'{split}_{j//3+1}.jpg')
    with (out/'metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    stats=dict(test_count=len(tests),calibration_count=len(dev),rgb_mean=mu.tolist(),rgb_radius=d,
               macro_test=summary,input_sha256={str(s['id']):hashlib.sha256((ROOT/s['path']).read_bytes()).hexdigest() for s in samples},
               original_seconds=clocks)
    (out/'summary.json').write_text(json.dumps(stats,indent=2,ensure_ascii=False),encoding='utf-8')
    print('测试图平均交并比：',round(summary['original']['mask']['iou'],4))
    print('结果目录：',out)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'results',help='输出目录，默认为脚本旁的 results。')
    parser.add_argument('--image', type=Path, help='对一张新照片进行分割，无需提供标注。')
    args=parser.parse_args()
    if args.image is None:run(args.out)
    else:
        args.out.mkdir(exist_ok=True,parents=True)
        with Image.open(args.image) as im:rgb=np.asarray(ImageOps.exif_transpose(im).convert('RGB'))
        res=segment(rgb)
        image_mask(res['mask']).save(args.out/(args.image.stem+'_mask.png'))
        cut=Image.fromarray(np.where(res['mask'][:,:,None],rgb,0)).convert('RGBA');cut.putalpha(image_mask(res['mask']))
        cut.save(args.out/(args.image.stem+'_face.png'))

