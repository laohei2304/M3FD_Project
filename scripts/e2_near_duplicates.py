#!/usr/bin/env python3
"""独立 RGB 划分审计。建议在正式 test 完成后运行。只写两份 E2 结果。
放在工程 scripts/ 下，运行 python scripts/e2_near_duplicates.py [--workers 2]。
--self-test 仅在临时目录操作合成样本。无模型加载、无训练、无联网。
"""
from __future__ import annotations
import argparse
import hashlib
import itertools
import json
import math
import os
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

for env_key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[env_key] = "1"
import numpy as np
import PIL
from PIL import Image

SPLITS = ("train", "val", "test")
DEFAULT_NAMES = ("People", "Car", "Bus", "Motorcycle", "Lamp", "Truck")
EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
# 事先固定的启发式阈值。三项同时满足，均含端点；只按 main 报主结果。
LEVELS = {"strict": (4, 6, 8), "main": (6, 8, 12), "loose": (8, 10, 16)}
BINS = [0, 64, 128, 192, 256]
MAX_EXAMPLES = 20
DCT = np.cos(np.pi / 32 * np.outer(np.arange(8), np.arange(32) + 0.5)) / 4
DCT[0] /= np.sqrt(2)
BITS = np.array([x.bit_count() for x in range(256)], dtype=np.uint8)

def need(ok, msg):
    if not ok:
        raise ValueError(msg)

def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def sha(path):
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()

def names_at(root):
    path = root / "configs/classes.yaml"
    if not path.exists():
        return list(DEFAULT_NAMES), "M3FD default"
    import yaml
    names = [v["name"] for v in yaml.safe_load(path.read_text(encoding="utf8"))]
    need(len(names) == len(set(names)) == 6, "classes.yaml 六类定义错误")
    return names, sha(path)

def labels_at(data, split, paths, nc):
    """只用类别 ID 计数。优先使用 A1 的已裁剪配对清单，备选 YOLO 标签。"""
    manifest = data / (split + "_pairs.json")
    counts = np.zeros((len(paths), nc), dtype=np.int64)
    if manifest.exists():
        rows = load(manifest)
        db = {r["stem"]: r for r in rows}
        need(len(rows) == len(db) and set(db) == {p.stem for p in paths},
             f"{manifest} 与图片 stem 集合不一致")
        for i, path in enumerate(paths):
            row = db[path.stem]
            need(row.get("split", split) == split, f"{manifest} 内 split 不符")
            for box in row["boxes"]:
                k = box[0]
                need(type(k) is int and 0 <= k < nc, f"{manifest} 类别越界")
                counts[i, k] += 1
        return counts, manifest.name
    folder = data / "RGB/labels" / split
    if not folder.is_dir():
        return None, None
    for i, path in enumerate(paths):
        lab = folder / (path.stem + ".txt")
        need(lab.is_file(), f"缺标签 {lab}，空标签应保留空文件")
        for line in lab.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            fields = line.split()
            need(len(fields) == 5, f"YOLO 标签格式错误 {lab}")
            k = int(fields[0])
            need(0 <= k < nc, f"标签越界 {lab}")
            counts[i, k] += 1
    return counts, f"RGB/labels/{split}"

def packed(bits):
    return int.from_bytes(np.packbits(bits).tobytes(), "big")

def fingerprint(path):
    try:
        with Image.open(path) as src:
            rgb = src.convert("RGB")
            gray = rgb.convert("L")
            # 解码后 RGB 逐像素摘要含尺寸；相同字节内容与相同视觉指纹分开统计。
            hs = hashlib.sha256(f"{rgb.width}x{rgb.height}/RGB/".encode())
            hs.update(rgb.tobytes())
            pixels = np.asarray(gray)
            mean = float(pixels.mean())
            hist = np.asarray(gray.histogram(), dtype=float)
            std = float(np.sqrt(hist @ ((np.arange(256)-mean)**2) / pixels.size))
            small = np.asarray(gray.resize((9, 8), Image.Resampling.LANCZOS))
            dh = packed(small[:, 1:] > small[:, :-1])
            a = np.asarray(gray.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64)
            # 8×8 正交 DCT-II 低频区，删除 DC 后 63 位，自定义 pHash 变体。
            freq = np.round((DCT @ a @ DCT.T).ravel()[1:], 8)
            ph = packed(freq > np.median(freq))
            thumb = np.asarray(gray.resize((16, 16), Image.Resampling.BOX), dtype=np.int16).ravel()
            return dh, ph, thumb, hs.hexdigest(), mean, std
    except Exception as exc:
        raise ValueError(f"无法读取 {path}，请检查文件或符号链接：{exc}") from exc

def pop(x):
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x)
    return BITS[x.view(np.uint8).reshape(-1, 8)].sum(axis=1, dtype=np.uint16)

def class_counts(arr, names):
    if arr is None:
        return None
    return {name: int(n) for name, n in zip(names, (arr > 0).sum(0))}

def stats(y, boxes, names):
    h = np.histogram(y, bins=BINS)[0]
    result = dict(images=len(y), brightness=dict(mean=float(y.mean()), sd=float(y.std()),
        p10_p50_p90=np.percentile(y, [10, 50, 90]).tolist(), histogram=h.tolist(),
        proportions=(h / len(y)).tolist()), classes=None)
    if boxes is not None:
        hits = class_counts(boxes, names)
        totals = boxes.sum(0)
        n = int(totals.sum())
        result.update(boxes=n, empty_labels=int(np.count_nonzero(boxes.sum(1) == 0)),
            classes={k: dict(images=hits[k], prevalence=hits[k]/len(y), boxes=int(v),
                             box_share=int(v)/n if n else None) for k, v in zip(names, totals)})
    return result

def differences(a, b, names):
    # 方向统一为后一个 split 减前一个 split，比例差单位为百分点。
    x, y = a["brightness"], b["brightness"]
    diff = dict(brightness_mean_delta=y["mean"]-x["mean"],
        brightness_hist_tv=sum(abs(i-j) for i, j in zip(x["proportions"],y["proportions"]))/2,
        prevalence_delta_pp=None, box_share_delta_pp=None, box_share_tv=None)
    if a["classes"] and b["classes"]:
        def delta(key):
            return {k: 100*(b["classes"][k][key]-a["classes"][k][key]) for k in names}
        diff["prevalence_delta_pp"] = delta("prevalence")
        if a["boxes"] and b["boxes"]:
            diff["box_share_delta_pp"] = delta("box_share")
            diff["box_share_tv"] = sum(map(abs, diff["box_share_delta_pp"].values()))/200
    return diff

def compare(left, right, groups, arrays, names):
    """分行遍历矩阵上三角或矩形；宽松双哈希预筛后才计算缩略图 MAE。"""
    dh, ph, thumb, exact, lum, std = arrays
    a, b = groups[left], groups[right]
    same = left == right
    na, nb = len(a["paths"]), len(b["paths"])
    total = na*(na-1)//2 if same else na*nb
    counts = dict.fromkeys(LEVELS, 0)
    per_side = {k: np.zeros(len(groups[k]["paths"]), dtype=bool) for k in (left, right)}
    exact_side = {k: np.zeros_like(mask) for k, mask in per_side.items()}
    examples = []
    n_exact = low = 0
    for li in range(na):
        i = a["start"] + li
        begin = li+1 if same else 0
        if begin == nb:
            continue
        offset = b["start"] + begin
        sl = slice(offset, b["start"] + nb)
        d = pop(dh[sl] ^ dh[i])
        p = pop(ph[sl] ^ ph[i])
        subset = np.flatnonzero((d <= LEVELS["loose"][0]) & (p <= LEVELS["loose"][1]))
        if not subset.size:
            continue
        end_ids = offset + subset
        d, p = d[subset], p[subset]
        mae = np.abs(thumb[end_ids] - thumb[i]).mean(axis=1)
        masks = {k: (d <= td) & (p <= tp) & (mae <= tm)
                 for k, (td, tp, tm) in LEVELS.items()}
        for k, mask in masks.items():
            counts[k] += int(mask.sum())
        main = masks["main"]
        if not main.any():
            continue
        ids = end_ids[main]
        rel = ids - b["start"]
        per_side[left][li] = True
        per_side[right][rel] = True
        match = exact[ids] == exact[i]
        n_exact += int(match.sum())
        if match.any():
            exact_side[left][li] = True
            exact_side[right][rel[match]] = True
        low += int(((std[i] < 8) | (std[ids] < 8)).sum())
        if not same:
            # 保存每组最接近的少数对，不保留完整配对矩阵。
            dd, pp, mm = d[main], p[main], mae[main]
            order = np.lexsort((ids, mm, dd + pp, ~match))[:MAX_EXAMPLES]
            examples.extend((not bool(match[t]), int(dd[t]+pp[t]), float(mm[t]),
                             li, int(rel[t]), int(dd[t]), int(pp[t])) for t in order)
            examples = sorted(examples)[:MAX_EXAMPLES]
    affected = {}
    for k, mask in per_side.items():
        boxes = groups[k]["boxes"]
        affected[k] = dict(images=int(mask.sum()), fraction=float(mask.mean()),
            exact_images=int(exact_side[k].sum()),
            class_images=class_counts(boxes[mask] if boxes is not None else None, names))
    def endpoint(g, pos):
        j = g["start"] + pos
        cats = None if g["boxes"] is None else [names[z] for z in np.flatnonzero(g["boxes"][pos])]
        return dict(file=g["paths"][pos].name, classes=cats, brightness=round(float(lum[j]), 2),
                    low_texture=bool(std[j] < 8))
    cases = [dict(pair=left+"-"+right, left=endpoint(a, i), right=endpoint(b, j),
                  exact_rgb=not neq, dhash=d, phash=p, mae=round(m, 4))
             for neq, _, m, i, j, d, p in examples]
    return dict(possible_pairs=total, counts=counts, exact_rgb_pairs=n_exact,
        main_nonexact=counts["main"]-n_exact, low_texture_pairs=low,
        main_per_100k=1e5*counts["main"]/total if total else None,
        affected=affected), cases, per_side, exact_side

def audit(root, workers, quiet=False):
    start = time.perf_counter()
    names, classes_hash = names_at(root)
    data = root/"outputs/data"
    source = data/"RGB/images"
    spec_file = data/"split.json"
    spec = load(spec_file) if spec_file.exists() else None
    split_hash = sha(spec_file) if spec is not None else None
    marker = data/"split.sha256"
    if marker.exists():
        need(split_hash and marker.read_text().split()[0] == split_hash, "split.json 的 SHA256 核验失败")
    warnings, groups, files = [], {}, []
    for key in SPLITS:
        folder = source / key
        need(folder.is_dir(), f"目录不存在 {folder}")
        paths = sorted((p for p in folder.iterdir() if p.suffix.lower() in EXT), key=lambda p:p.name)
        need(paths, f"没有图片 {folder}")
        stems = {p.stem for p in paths}
        need(len(stems) == len(paths), f"{key} 中存在同 stem 的多个图像文件")
        if spec is not None:
            need(len(spec[key]) == len(paths) and set(spec[key]) == stems, f"{key} 与 split.json 不一致")
        boxes, origin = labels_at(data, key, paths, len(names))
        if origin is None:
            warnings.append(f"{key} 缺少配对清单和 YOLO 标签，涉及该组的类别差异不可用。")
        groups[key] = dict(start=len(files), paths=paths, boxes=boxes, label_source=origin)
        files.extend(paths)
    collisions = len(files)-len({p.stem for p in files})
    if collisions:
        warnings.append(f"跨划分同名 stem 的多余出现次数为 {collisions}，请优先核对划分。")
    if spec is None:
        warnings.append("无 split.json，统计依据为实际目录。")
    if [len(groups[k]["paths"]) for k in SPLITS] != [2940,630,630]:
        warnings.append("实际样本量与 A1 默认 2940/630/630 不同。")
    if not quiet:
        print(f"读取 {len(files)} 张 RGB 图，CPU workers={workers}，不使用 GPU。", flush=True)
    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for j, row in enumerate(pool.map(fingerprint, files), 1):
            rows.append(row)
            if not quiet and j % 500 == 0:
                print(f"已解码 {j}/{len(files)}", flush=True)
    d, p, thumbs, hashes, means, deviations = zip(*rows)
    arrays = (np.asarray(d,dtype=np.uint64),np.asarray(p,dtype=np.uint64),np.stack(thumbs),
              np.asarray(hashes,dtype='S64'),np.asarray(means),np.asarray(deviations))
    inputs = hashlib.sha256()
    dist = {}
    for key, g in groups.items():
        n = len(g["paths"])
        sl = slice(g["start"], g["start"]+n)
        dist[key] = stats(arrays[4][sl], g["boxes"], names)
        dist[key].update(label_source=g["label_source"], symlinks=sum(x.is_symlink() for x in g["paths"]))
        for path, h in zip(g["paths"], hashes[sl]):
            inputs.update(json.dumps([key,path.name,h]).encode()+b"\n")
        if g["boxes"] is not None:
            inputs.update(g["boxes"].astype("<i8").tobytes())
    tables, queues, changes = {}, [], {}
    cross = {k:np.zeros(dist[k]["images"],bool) for k in SPLITS}
    exact_cross = {k:np.zeros_like(v) for k,v in cross.items()}
    for left,right in itertools.combinations_with_replacement(SPLITS,2):
        key = left+"-"+right
        pair, cases, seen, exact_seen = compare(left,right,groups,arrays,names)
        tables[key] = pair
        if left != right:
            changes[key] = differences(dist[left],dist[right],names)
            queues.append(cases)
            for k in seen:
                cross[k] |= seen[k]
                exact_cross[k] |= exact_seen[k]
        if not quiet:
            print(f"{key}  {pair['counts']['main']} / {pair['possible_pairs']}",flush=True)
    need(sum(v["possible_pairs"] for v in tables.values()) == math.comb(len(files),2),"配对数核验失败")
    samples = [item for row in itertools.zip_longest(*queues) for item in row if item][:MAX_EXAMPLES]
    affected = {}
    for k, mask in cross.items():
        boxes = groups[k]["boxes"]
        affected[k] = dict(images=int(mask.sum()), fraction=float(mask.mean()),
            exact_images=int(exact_cross[k].sum()),
            class_images=class_counts(boxes[mask] if boxes is not None else None,names))
    totals = {s:sum(tables[k]["counts"][s] for k in changes) for s in LEVELS}
    exact_n = sum(tables[k]["exact_rgb_pairs"] for k in changes)
    run = dict(version="E2.1", generated=datetime.now().astimezone().isoformat(timespec="seconds"),
        python=sys.version.split()[0], numpy=np.__version__, pillow=PIL.__version__, workers=workers,
        script_sha256=sha(Path(__file__)), split_sha256=split_hash, classes_sha256=classes_hash,
        image_and_label_digest=inputs.hexdigest(), seconds=round(time.perf_counter()-start,3))
    return dict(run=run, names=names, warnings=warnings,
        method=dict(thresholds={k:dict(dhash64_max=d,phash63_max=p,mae16_max=m) for k,(d,p,m) in LEVELS.items()},
            rule="inclusive AND, main includes exact RGB; strict and loose are sensitivity checks",
            exact="SHA256 of dimensions and decoded RGB", low_texture="either grayscale SD < 8",
            histogram_edges=BINS, direction="right minus left; pp = percentage points; TV in [0,1]",
            examples="round-robin between cross splits; each sorted by exact RGB, d+p, MAE, filenames"),
        splits=dist, pairs=tables, differences=changes,
        cross_total=dict(counts=totals, exact_rgb_pairs=exact_n, main_nonexact=totals["main"]-exact_n,
                         affected_unique=affected), cross_examples=samples)

def markdown(r):
    t, dist, diff = r["cross_total"],r["splits"],r["differences"]
    pairs = r["pairs"]
    def esc(text):
        return str(text).replace("|",r"\|").replace("\n"," ").replace("\r"," ")
    def num(v, digits=2):
        return f"{v:.{digits}f}" if v is not None else "—"
    def cat(x):
        return "未知" if x is None else ", ".join(x) or "无标注类别"
    evidence = (f"对固定划分的 {sum(x['images'] for x in dist.values())} 张 RGB 图做全对比，"
        f"主阈值下检出 {t['counts']['main']} 对跨划分候选，其中 {t['exact_rgb_pairs']} 对解码 RGB 像素完全一致，"
        f"{t['main_nonexact']} 对仅满足视觉近似条件。")
    exposed = pairs["train-test"]["affected"]["test"]
    evidence += (f"test 中有 {exposed['images']}/{dist['test']['images']} 张（{exposed['fraction']:.2%}）"
                 f"至少与一张 train 图匹配，其中像素完全相同的有 {exposed['exact_images']} 张。")
    if diff['train-test']['prevalence_delta_pp'] is not None:
        a = diff['train-test']['prevalence_delta_pp']
        k = max(a, key=lambda n: abs(a[n]))
        evidence += f"test 相对 train 的类别出现率最大绝对差为 {abs(a[k]):.2f} 个百分点（{k}）。"
    evidence += "本审计描述当前划分，未检验多次重划的稳定性，也不能据此估计 mAP 偏差。"
    lines = ["# E2 · M3FD RGB 近重复与划分审计",""]
    lines += ["> 核验提示　"+esc(w) for w in r["warnings"]]
    lines.extend(["",evidence,"",
        "## 指纹与配对","",
        "按图像对的 RGB 侧比较。dHash 为 9×8 灰度水平差分，pHash 变体取 32×32 灰度 DCT 左上 8×8 去直流后 63 位。"
        "三项上限依次为两种汉明距离与 16×16 灰度平均绝对误差（0–255），均需满足。"
        "严格 4/6/8，**主阈值 6/8/12**，宽松 8/10/16。阈值预设，仅用于敏感性检查。",
        "",
        "|组合|可比对数|严格|主阈值|宽松|其中像素相同|主阈值每十万对|主阈值涉及图数（左右）|",
        "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for k,x in pairs.items():
        c = x["counts"]
        n = " / ".join(str(v["images"]) for v in x["affected"].values())
        lines.append(f"|{k}|{x['possible_pairs']}|{c['strict']}|{c['main']}|{c['loose']}|{x['exact_rgb_pairs']}|{num(x['main_per_100k'])}|{n}|")
    n_cross = sum(pairs[k]["possible_pairs"] for k in diff)
    low_cross = sum(pairs[k]["low_texture_pairs"] for k in diff)
    c = t["counts"]
    lines.append(f"|跨组合计|{n_cross}|{c['strict']}|{c['main']}|{c['loose']}|{t['exact_rgb_pairs']}|{1e5*c['main']/n_cross:.2f}|见下表|")
    lines += ["", f"跨组主阈值候选中有 {low_cross} 对涉及低纹理图片。", "", "同组仅计无序对，不计自身。像素相同依据为尺寸和解码 RGB 的 SHA256，已包含在主阈值内。"
        "每张图在同一组合内只计一次，多个组合的图数不能直接相加。", "",
        "## 亮度与类别", "",
        "亮度为每张图全分辨率灰度均值，各图等权。四档按 0、64、128、192、256 分界，左闭右开。",
        "", "|划分|张数|均值 ± 标准差|P10 / P50 / P90|四档占比|跨组涉及图数（去重）|",
        "|---|---:|---:|---:|---:|---:|"]
    for k,x in dist.items():
        b=x["brightness"]
        q=" / ".join(num(v,1) for v in b["p10_p50_p90"])
        h=" / ".join(f"{v:.1%}" for v in b["proportions"])
        lines.append(f"|{k}|{x['images']}|{b['mean']:.1f} ± {b['sd']:.1f}|{q}|{h}|{t['affected_unique'][k]['images']}|")
    lines += ["","每格为含该类图片占比 / 该类框占比。末列为跨划分候选涉及的去重图数，按 train、val、test 排列。多标签图片可计入多个类。缺标签显示 —。","",
              "|类别|train|val|test|跨组涉及图数|","|---|---:|---:|---:|---:|"]
    for name in r["names"]:
        vals, n = [], []
        for k,x in dist.items():
            cl = x["classes"]
            if cl is None:
                vals.append("—")
                n.append("—")
            else:
                a = cl[name]
                share = "—" if a["box_share"] is None else f"{a['box_share']:.2%}"
                vals.append(f"{a['prevalence']:.2%} / {share}")
                n.append(str(t["affected_unique"][k]["class_images"][name]))
        lines.append("|"+"|".join([esc(name),*vals," / ".join(n)])+"|")
    lines += ["","|组合（右减左）|平均亮度差|亮度四档 TV|框占比 TV|最大绝对出现率差对应类及有符号差值|","|---|---:|---:|---:|---:|"]
    for k,x in diff.items():
        delta=x["prevalence_delta_pp"]
        largest="—"
        if delta:
            label=max(delta,key=lambda n:abs(delta[n]))
            largest=f"{label} {delta[label]:+.2f} 个百分点"
        lines.append(f"|{k}|{x['brightness_mean_delta']:+.2f}|{num(x['brightness_hist_tv'],4)}|{num(x['box_share_tv'],4)}|{largest}|")
    lines += ["","TV 为各比例差绝对值之和的一半，取值 0–1，越小表示在该分箱下越接近。",
              "", "## 跨划分候选（最多 20 对）","",
              "三种组合轮流取样，优先展示 RGB 完全相同及距离较小的候选。类名来自整图标签，不能证明为同一目标。",
              "", "|组合|左图 / 类别|右图 / 类别|d / p / MAE|备注|","|---|---|---|---:|---|"]
    for ex in r["cross_examples"]:
        l,rr=ex["left"],ex["right"]
        remark="像素相同" if ex["exact_rgb"] else "待核实"
        if l["low_texture"] or rr["low_texture"]:
            remark+="，低纹理"
        lines.append(f"|{ex['pair']}|{esc(l['file'])} / {esc(cat(l['classes']))}|{esc(rr['file'])} / {esc(cat(rr['classes']))}|"
                     f"{ex['dhash']} / {ex['phash']} / {ex['mae']:.2f}|{remark}|")
    if not r["cross_examples"]:
        lines.append("|无候选|—|—|—|—|")
    lines += ["","低纹理表示至少一张图的灰度标准差低于 8。相似背景、夜景和低纹理可能误匹配，"
        "裁剪、位移或曝光变化可能造成漏检。相似性不等于同一帧或已发生训练泄露。"
        "不使用这些统计重划数据、选择模型或调参。后续独立实验可按视频序列或场景分组验证。",
        "",f"划分 SHA256　{r['run']['split_sha256'] or '未提供'}",
        "", f"数据与类别计数摘要　{r['run']['image_and_label_digest']}",""]
    return "\n".join(lines)

def save(root, r):
    result = root/"outputs/results"
    need(not result.is_symlink(), "为防止误写，结果目录不能是符号链接")
    target = result.resolve()
    protected = [root/"outputs/data",*(root/"outputs/data/RGB/images"/s for s in SPLITS)]
    need(not any(target.is_relative_to(p.resolve()) for p in protected),"结果目录指向数据目录")
    result.mkdir(parents=True,exist_ok=True)
    bodies = {"near_duplicate.json":json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False)+"\n",
              "near_duplicate.md":markdown(r)}
    with tempfile.TemporaryDirectory(prefix=".e2-",dir=result) as folder:
        for name,body in bodies.items():
            need(not (result/name).is_symlink(),f"拒绝覆盖符号链接 {name}")
            (Path(folder)/name).write_text(body,encoding="utf8")
        for name in bodies:
            (Path(folder)/name).replace(result/name)

def self_test():
    """合成回归，不读取当前工程。"""
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        data = root/"outputs/data"
        im = data/"RGB/images"
        labels = data/"RGB/labels"
        spec = dict(train=["a","b","c"],val=["d","e"],test=["f","g"])
        for k,stems in spec.items():
            (im/k).mkdir(parents=True)
            (labels/k).mkdir(parents=True)
            for stem in stems:
                (labels/k/(stem+".txt")).write_text("0 .5 .5 .1 .2\n" if stem!="e" else "")
        (data/"split.json").write_text(json.dumps(spec))
        (data/"split.sha256").write_text(sha(data/"split.json"))
        rng = np.random.default_rng(42)
        a = rng.integers(20,201,(96,96,3),dtype=np.uint8)
        for stem in ["a","b"]:
            Image.fromarray(a).save(im/"train"/(stem+".png"))
        Image.fromarray(a+3).save(im/"train/c.png")
        (im/"val/d.png").symlink_to("../train/a.png")
        Image.new("L",(64,64),0).save(im/"val/e.png")
        Image.new("RGB",(64,64),"white").save(im/"test/f.png")
        Image.fromarray(a).save(im/"test/g.png")
        (data/"test_pairs.json").write_text(json.dumps([dict(stem=k,boxes=[[1,0,0,2,2]]) for k in spec["test"]]))
        r = audit(root,2,True)
        need(r["cross_total"]["exact_rgb_pairs"]==5,"跨组精确计数")
        need(r["pairs"]["train-train"]["exact_rgb_pairs"]==1,"同组非自对计数")
        need(r["pairs"]["train-train"]["counts"]["main"]==3,"近似计数")
        need(r["cross_total"]["counts"]["main"]==7,"跨组近似计数")
        need(r["cross_total"]["affected_unique"]["test"]["images"]==1,"跨组去重")
        need(r["splits"]["val"]["symlinks"]==1 and r["splits"]["val"]["empty_labels"]==1,"符号链接与空标签")
        need(r["differences"]["val-test"]["prevalence_delta_pp"]["Car"]==100.,"类别差值方向")
        save(root,r)
        out = root/"outputs/results"
        need(load(out/"near_duplicate.json")==r,"JSON 回读")
        need(len(r["cross_examples"])==7 and "低纹理" in (out/"near_duplicate.md").read_text(),"输出")
        # 让所有输入内容相同，检查例子上限、精确配对数和大簇去重。
        for k in SPLITS:
            for p in (im/k).glob("*.png"):
                if not p.is_symlink():
                    Image.fromarray(a).save(p)
        for i in range(3):
            (im/"val"/f"x{i}.png").symlink_to("../train/a.png")
            (labels/"val"/f"x{i}.txt").write_text("")
            spec["val"].append(f"x{i}")
        (data/"split.json").write_text(json.dumps(spec))
        (data/"split.sha256").write_text(sha(data/"split.json"))
        r = audit(root,1,True)
        need(len(r["cross_examples"])==20 and r["cross_total"]["counts"]["main"]==31,"跨组例子上限")
        need(sum(v["exact_rgb_pairs"] for v in r["pairs"].values())==45,"无序对全量核验")
        (im/"val/d.png").unlink()
        (im/"val/d.png").symlink_to("missing.png")
        try:
            audit(root,1,True)
        except ValueError as exc:
            need("无法读取" in str(exc),"断链诊断")
        else:
            raise AssertionError("未拦截损坏符号链接")
    print("E2 合成回归通过。")

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    here=Path(__file__).resolve().parent
    ap.add_argument("--root",type=Path,default=here.parent if here.name=="scripts" else Path.cwd(),
                    help="含 outputs/ 的 M3FD 工程根目录")
    ap.add_argument("--workers",type=int,default=2,choices=range(1,9),help="CPU 解码线程数，默认 2")
    ap.add_argument("--self-test",action="store_true",help="只做临时合成数据回归")
    args=ap.parse_args()
    if args.self_test:
        self_test()
        return
    root=args.root.resolve()
    report=audit(root,args.workers)
    save(root,report)
    for warning in report["warnings"]:
        print("提示",warning,file=sys.stderr)
    c=report["cross_total"]
    print(f"主阈值跨组 {c['counts']['main']} 对，含像素完全一致 {c['exact_rgb_pairs']} 对。用时 {report['run']['seconds']} s。")
    print(root/"outputs/results/near_duplicate.json")
    print(root/"outputs/results/near_duplicate.md")

if __name__=="__main__":
    try:
        main()
    except (OSError,ValueError,KeyError,TypeError,IndexError) as err:
        raise SystemExit(f"E2 审计失败，请勿引用旧结果。{err}") from err
