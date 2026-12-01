"""第四次 project：在第三次人脸掩膜上做形态学处理。
运行 python project4.py；依赖 NumPy 和 Pillow。输入及模型在 inputs，输出在 results。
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


# 参数只在 P01、P02 上选择，测试图不参与。
RADIUS_SCALE = 0.01
MAX_RADIUS = 7
MIN_AREA_FRACTION = 0.002


def _binary(mask):
    """检查二维输入，返回独立的布尔数组。"""
    a = np.asarray(mask)
    if a.ndim != 2 or min(a.shape) < 1:
        raise ValueError('掩膜必须是非空的二维数组。')
    return a.astype(bool, copy=True)


def _rank(mask, radius, maximum):
    a = _binary(mask)
    r = int(radius)
    if r != radius or r < 0:
        raise ValueError('结构元素半径必须是非负整数。')
    if r == 0:
        return a
    # 明确补零，避免图像库的边缘复制改变边界定义。
    padded = np.pad(a, r, constant_values=False)
    im = Image.fromarray(padded.astype(np.uint8)*255)
    kernel = ImageFilter.MaxFilter(2*r+1) if maximum else ImageFilter.MinFilter(2*r+1)
    return (np.asarray(im.filter(kernel)) > 0)[r:-r, r:-r].copy()


def dilate(mask, radius):
    """用边长 2r+1 的正方形膨胀，图像外部按背景处理。"""
    return _rank(mask, radius, True)


def erode(mask, radius):
    """用同一正方形腐蚀，图像外部按背景处理。"""
    return _rank(mask, radius, False)


def _composed(mask, radius, close):
    a = _binary(mask)
    r = int(radius)
    if r != radius or r < 0:
        raise ValueError('结构元素半径必须是非负整数。')
    if r == 0:
        return a
    # 给两个操作保留足够的外部区域，中途不截掉伸出原图的膨胀结果。
    padded = np.pad(a, 2*r, constant_values=False)
    result = erode(dilate(padded,r),r) if close else dilate(erode(padded,r),r)
    return result[2*r:-2*r,2*r:-2*r].copy()


def closing(mask, radius):
    """先膨胀后腐蚀，连接窄裂缝、填平小凹陷。"""
    return _composed(mask, radius, True)


def opening(mask, radius):
    """先腐蚀后膨胀，削弱细突起和孤立小块。"""
    return _composed(mask, radius, False)


def component_labels(mask, connectivity=8):
    """按逐行游程和并查集标记连通域。标签 0 表示背景。"""
    a = _binary(mask)
    if connectivity not in (4,8):
        raise ValueError('连通性只能取 4 或 8。')
    parent = [0]
    records = []
    previous = []
    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k
    for y,row in enumerate(a):
        ends = np.flatnonzero(np.diff(np.pad(row.astype(np.int8),(1,1))))
        current = []
        start_at = 0
        for left,right in zip(ends[::2],ends[1::2]):
            left,right = int(left),int(right)
            label = len(parent); parent.append(label)
            while start_at < len(previous):
                pl,pr,lab = previous[start_at]
                separated = pr < left if connectivity==8 else pr <= left
                if separated:
                    start_at += 1
                else:
                    break
            for pl,pr,lab in previous[start_at:]:
                separated = pl > right if connectivity==8 else pl >= right
                if separated:
                    break
                parent[root(label)] = root(lab)
            current.append((left,right,label))
            records.append((y,left,right,label))
        previous = current
    labels = np.zeros(a.shape,dtype=np.int32)
    mapping = {}
    for y,left,right,label in records:
        k = root(label)
        if k not in mapping:
            mapping[k] = len(mapping)+1
        labels[y,left:right] = mapping[k]
    areas = np.bincount(labels.ravel(),minlength=len(mapping)+1)
    return labels,areas


def fill_holes(mask):
    """填充不与外部背景相连的孔洞，背景按 4 连通判断。"""
    a = _binary(mask)
    yy,xx = np.nonzero(a)
    if yy.size == 0:
        return a
    top,bottom,left,right = int(yy.min()),int(yy.max()+1),int(xx.min()),int(xx.max()+1)
    # 在前景包围盒外加一圈背景，这一圈表示整幅图像之外的背景。
    crop = np.pad(a[top:bottom,left:right],1,constant_values=False)
    labels,_ = component_labels(~crop,4)
    exterior = np.unique(np.concatenate((labels[0],labels[-1],labels[:,0],labels[:,-1])))
    holes = (~crop) & (~np.isin(labels,exterior))
    a[top:bottom,left:right] = (crop|holes)[1:-1,1:-1]
    return a


def remove_small_components(mask, min_area):
    """只去除面积不足阈值的 8 连通前景，不强制只留下最大的一张脸。"""
    if int(min_area) != min_area or min_area < 0:
        raise ValueError('面积阈值必须是非负整数。')
    labels,areas = component_labels(mask,8)
    keep = areas >= int(min_area)
    keep[0] = False
    return keep[labels]


def _process(mask, radius_scale):
    a = _binary(mask)
    _,areas = component_labels(a,8)
    largest = int(areas[1:].max()) if len(areas)>1 else 0
    if largest == 0:
        return dict(closed=a.copy(),filled=a.copy(),opened=a.copy(),filtered=a.copy(),
                    mask=a.copy(),radius=0,min_area=0,largest_area=0)
    radius = max(1,min(MAX_RADIUS,int(np.floor(radius_scale*np.sqrt(largest)+.5))))
    min_area = max(16,int(np.ceil(MIN_AREA_FRACTION*largest)))
    closed = closing(a,radius)
    filled = fill_holes(closed)
    opened = opening(filled,radius)
    filtered = remove_small_components(opened,min_area)
    return dict(closed=closed,filled=filled,opened=opened,filtered=filtered,
                mask=filtered.copy(),radius=radius,min_area=min_area,largest_area=largest)


def postprocess(mask):
    """闭运算、填洞、开运算和小区域去除；尺度只由输入掩膜面积决定。"""
    return _process(mask,RADIUS_SCALE)


# 以下为数据读取、结果保存和实验对比部分。
import argparse
import csv
import hashlib
import json
from time import perf_counter
from PIL import ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parent
STAGES = ('before','closed','filled','opened','after')

def load_sample(s):
    """读取原始彩照；参考轮廓只用于计算指标和绘图。"""
    with Image.open(ROOT/s['path']) as im:
        rgb=np.asarray(im.convert('RGB'))
    assert rgb.shape[:2]==(s['height'],s['width'])
    ref=Image.new('1',(s['width'],s['height']))
    ImageDraw.Draw(ref).polygon([tuple(p) for p in s['polygon']], fill=1)
    return rgb,np.asarray(ref,dtype=bool)

def scores(m,g):
    """全图计算像素计数与指标，空预测的精确率按 0 处理。"""
    tp=int((m&g).sum());fp=int((m&~g).sum());fn=int((~m&g).sum())
    return dict(tp=tp,fp=fp,fn=fn,iou=tp/max(tp+fp+fn,1),
                precision=tp/max(tp+fp,1),recall=tp/max(tp+fn,1),
                dice=2*tp/max(2*tp+fp+fn,1))

def mask_image(m):
    return Image.fromarray(m.astype('uint8')*255)

def error_image(rgb,m,g):
    """绿色为命中，橙色为多分，蓝色为漏分，其他像素压暗。"""
    a=(rgb*.2).astype('uint8')
    a[m&g]=[50,187,136];a[m&~g]=[244,133,40];a[~m&g]=[80,138,238]
    return Image.fromarray(a)

def change_image(before,after):
    """灰色为原有前景，青色为新增像素，紫红色为删除像素。"""
    a=np.full((*before.shape,3),20,dtype='uint8')
    a[before]=[130,130,130]
    a[after&~before]=[0,225,225]
    a[before&~after]=[255,60,160]
    return Image.fromarray(a)

def font(px):
    for f in ('arial.ttf','DejaVuSans.ttf'):
        try:return ImageFont.truetype(f,px,layout_engine=ImageFont.Layout.BASIC)
        except OSError:pass
    return ImageFont.load_default(size=px)

def display_box(s):
    """只为展示放大脸区，不用于分割；四列图始终使用相同的裁剪框。"""
    x0,y0,x1,y1=s['box'];d=round(max(x1-x0,y1-y0)*.23)
    return (max(0,x0-d),max(0,y0-d),min(s['width'],x1+d),min(s['height'],y1+d))

def comparison_grid(items,path):
    """同一行依次显示原图、第三次结果、第四次结果和最终误差。"""
    cellw,cellh=225,211
    canvas=Image.new('RGB',(900,34+len(items)*cellh),'white');draw=ImageDraw.Draw(canvas)
    for j,title in enumerate(['Input / reference','Project 3 mask','After morphology','Final error']):
        draw.text((j*cellw+6,7),title,font=font(17),fill='#1d333b')
    for i,(s,rgb,g,data) in enumerate(items):
        y=34+i*cellh; box=display_box(s)
        orig=Image.fromarray(rgb)
        pts=[tuple(p) for p in s['polygon']]
        ImageDraw.Draw(orig).line(pts+[pts[0]],fill=(0,180,190),width=2)
        images=[orig,mask_image(data['before']).convert('RGB'),
                mask_image(data['after']).convert('RGB'),error_image(rgb,data['after'],g)]
        for j,im in enumerate(images):
            panel=ImageOps.pad(im.crop(box),(217,175),method=Image.Resampling.NEAREST,color='#e8edee')
            canvas.paste(panel,(j*cellw+4,y+3))
        draw.text((4,y+181),s['id'],font=font(17),fill='#1d333b')
        for j,key in ((1,'before'),(2,'after')):
            draw.text((j*cellw+4,y+181),f"IoU {scores(data[key],g)['iou']:.4f}",font=font(16),fill='#1d333b')
        draw.line((0,y+cellh-1,900,y+cellh-1),fill='#b2c1c4')
    canvas.save(path,quality=95)

def stage_grid(s,rgb,g,data,path):
    """用开发图演示各阶段；变化图仅标出新增与删除的像素。"""
    imgs=[Image.fromarray(rgb),mask_image(data['before']),mask_image(data['closed']),
          mask_image(data['filled']),mask_image(data['opened']),change_image(data['before'],data['after'])]
    titles=['Input','Project 3','Closing','Fill holes','Opening','Changes: +cyan -pink']
    canvas=Image.new('RGB',(900,484),'white');draw=ImageDraw.Draw(canvas)
    for i,(im,title) in enumerate(zip(imgs,titles)):
        x=(i%3)*300;y=(i//3)*242
        draw.text((x+8,y+7),title,font=font(18),fill='#26343b')
        img=ImageOps.pad(im.convert('RGB').crop(display_box(s)),(290,207),method=Image.Resampling.NEAREST,color='#e8edee')
        canvas.paste(img,(x+5,y+31))
    canvas.save(path,quality=95)

def run_experiment(out):
    """先重新运行第三次分割，再逐阶段做形态学处理；测试标注不参与设参。"""
    out.mkdir(parents=True,exist_ok=True)
    meta=json.loads((ROOT/'inputs/dataset.json').read_text(encoding='utf-8-sig'))
    samples=meta['samples']
    dev=[s for s in samples if s['split']=='calibration']
    test=[s for s in samples if s['split']=='test']
    assert not {s['person'] for s in dev}&{s['person'] for s in test}
    records=[]; visuals=[]; elapsed={}
    for s in samples:
        rgb,g=load_sample(s); sid=s['id']
        for cond in (('original','dark60') if s['split']=='test' else ('original',)):
            img=rgb if cond=='original' else np.rint(rgb*.60).astype(np.uint8)
            baseline=segment(img)['mask']
            start=perf_counter();post=postprocess(baseline);duration=perf_counter()-start
            stages={'before':baseline,'closed':post['closed'],'filled':post['filled'],
                    'opened':post['opened'],'after':post['mask']}
            for name,m in stages.items():
                assert m.dtype==bool and m.shape==g.shape
                records.append(dict(id=sid,split=s['split'],condition=cond,stage=name,
                                    radius=post['radius'],min_area=post['min_area'],
                                    added=int((m&~baseline).sum()),removed=int((baseline&~m).sum()),**scores(m,g)))
            if cond=='original':
                elapsed[sid]=duration
                folder=out/sid;folder.mkdir(exist_ok=True)
                for name,m in stages.items(): mask_image(m).save(folder/(name+'.png'))
                mask_image(g).save(folder/'reference.png')
                change_image(baseline,post['mask']).save(folder/'changes.png')
                cut=Image.fromarray(np.where(post['mask'][:,:,None],rgb,0)).convert('RGBA')
                cut.putalpha(mask_image(post['mask']));cut.save(folder/'face.png')
                visuals.append((s,rgb,g,stages))
        print('已完成',sid,flush=True)
    means={}
    for cond in ('original','dark60'):
        means[cond]={}
        for stage in STAGES:
            chosen=[r for r in records if r['split']=='test' and r['condition']==cond and r['stage']==stage]
            means[cond][stage]={k:float(np.mean([r[k] for r in chosen])) for k in ('iou','precision','recall','dice')}
    for split in ('calibration','test'):
        vals=[t for t in visuals if t[0]['split']==split]
        for i in range(0,len(vals),3):
            comparison_grid(vals[i:i+3],out/f'{split}_{i//3+1}.jpg')
    # 阶段演示固定使用开发图 P02，避免根据测试效果选择展示对象。
    v=next(t for t in visuals if t[0]['id']=='P02')
    stage_grid(*v,out/'morphology_stages.jpg')
    # 重现参数选择过程：只比较两张开发图，核对结果，不改变测试时的固定参数。
    calibration=[]
    for scale in (.005,.01,.02,.04):
        selected=[t for t in visuals if t[0]['split']=='calibration']
        values=[scores(_process(t[3]['before'],scale)['mask'],t[2])['iou'] for t in selected]
        calibration.append(dict(radius_scale=scale,macro_iou=float(np.mean(values))))
    with (out/'calibration.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['radius_scale','macro_iou'])
        writer.writeheader();writer.writerows(calibration)
    with (out/'metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader();writer.writerows(records)
    summary={'calibration_count':len(dev),'test_count':len(test),'macro_test':means,
             'radius_scale':RADIUS_SCALE,'min_area_fraction':MIN_AREA_FRACTION,
             'input_sha256':{s['id']:hashlib.sha256((ROOT/s['path']).read_bytes()).hexdigest() for s in samples},
             'morphology_seconds':elapsed}
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print('测试图平均交并比：',means['original']['before']['iou'],'→',means['original']['after']['iou'])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'results',help='输出目录')
    p.add_argument('--image',type=Path,help='对一张新照片完成分割和形态学处理，无需标注')
    args=p.parse_args()
    if args.image is None:run_experiment(args.out)
    else:
        args.out.mkdir(parents=True,exist_ok=True)
        with Image.open(args.image) as im:rgb=np.asarray(ImageOps.exif_transpose(im).convert('RGB'))
        before=segment(rgb)['mask'];after=postprocess(before)['mask']
        mask_image(before).save(args.out/(args.image.stem+'_before.png'))
        mask_image(after).save(args.out/(args.image.stem+'_after.png'))
        cut=Image.fromarray(np.where(after[:,:,None],rgb,0)).convert('RGBA');cut.putalpha(mask_image(after))
        cut.save(args.out/(args.image.stem+'_face.png'))

