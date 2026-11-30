#!/usr/bin/env python3
"""Build a conservative, grouped COCO detection dataset from the two audited ZIPs.

Only Pillow is required. The source archives are opened read-only. Review decisions
are deliberately not inferred from ISO check digits or image similarity alone.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import random
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps


ROOT = Path(__file__).resolve().parent.parent
SOURCES = {
    "pranw-v7": ("pranw-v7-coco.zip", "fd088da838ab09e21cdb700c01b47d2bd906847f35cce3687d4c374d99053c8d", 1),
    "dasad-v1": ("dasad-v1-coco.zip", "533d08024c584421ba7d24b3446f6b3b2930c84264f048e6c011bd751cabec6e", 2),
}
SEED = 6346
DECISIONS_PATH = ROOT / "scripts/detection_decisions.json"
REVIEW_PRANW = {
    "1-130453001-OCR-AS-B01_jpg.rf.ed6b2dfe413830ea87a3580c65b083f3.jpg",
    "1-124957001-OCR-LB-C02_jpg.rf.8e29ed7cbe6ef8d6780698396c37c763.jpg",
    "1-145013001-OCR-AS-B01_jpg.rf.fe2e1504a61ee4b1ceea6745258d0f36.jpg",
    "1-143847001-OCR-AS-B01_jpg.rf.44c55d3610cfced28e942b5ea3311422.jpg",
    "1-134307001-OCR-LF-C01_jpg.rf.2ca111948dadd2fd4f476432694b45fd.jpg",
}
REVIEW_DASAD = {"0063-Copy_jpg.rf.337a829a3d88beab9fb39648f485a39b.jpg"}
CONFIRMED_ALIAS = (
    ("pranw-v7", "train", "1-123622001-OCR-AS-B01_jpg.rf.1fa9f772223d469fc3e5d8b159096561.jpg"),
    ("dasad-v1", "train", "1_jpg.rf.2f28851a02862aec859a63bfc4a46c26.jpg"),
)
COPY_SUFFIX = re.compile(r"(?:-Copy)+(?=\.[^.]+$)", re.I)
STRUCTURED_NAME = re.compile(r"^1-\d{9}-OCR-[A-Z]{2}-[A-Z]\d{2}\.[^.]+$", re.I)
VIDEO_MINUTE = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}_\d{2})_\d{2}[._]\d+", re.I)
FILENAME_CODE = re.compile(r"(?<![A-Z0-9])([A-Z]{3}[UJZ]\d{7})(?!\d)", re.I)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def phashes(image: Image.Image):
    gray = ImageOps.grayscale(image)
    a = list(gray.resize((8, 8), Image.Resampling.BILINEAR).getdata())
    mean = sum(a) / 64
    ahash = sum((v >= mean) << i for i, v in enumerate(a))
    d = list(gray.resize((9, 8), Image.Resampling.BILINEAR).getdata())
    dhash = sum((d[y * 9 + x] > d[y * 9 + x + 1]) << (y * 8 + x) for y in range(8) for x in range(8))
    thumb = bytes(gray.resize((16, 16), Image.Resampling.BILINEAR).getdata())
    return ahash, dhash, thumb


def overlap_of_smaller(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    common = max(0, min(ax + aw, bx + bw) - max(ax, bx)) * max(0, min(ay + ah, by + bh) - max(ay, by))
    return common / min(aw * ah, bw * bh)


class Groups:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def join(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)


def read_archives(raw: Path):
    records = []
    zips = {}
    for source, (filename, expected, target_class) in SOURCES.items():
        path = raw / filename
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(f"Archive hash mismatch: {path}: {actual}")
        z = zipfile.ZipFile(path)
        zips[source] = z
        members = set(z.namelist())
        for split in ("train", "valid", "test"):
            ann_path = f"{split}/_annotations.coco.json"
            if ann_path not in members:
                continue
            coco = json.loads(z.read(ann_path))
            by_id = defaultdict(list)
            for a in coco["annotations"]:
                if a["category_id"] == target_class:
                    by_id[a["image_id"]].append(a)
            for image in coco["images"]:
                original = f"{split}/{image['file_name']}"
                if original not in members:
                    raise ValueError(f"Missing image: {source}:{original}")
                blob = z.read(original)
                try:
                    with Image.open(io.BytesIO(blob)) as im:
                        im.load()
                        if im.size != (image["width"], image["height"]):
                            raise ValueError(f"COCO size mismatch: {source}:{original}")
                        ahash, dhash, thumb = phashes(im)
                except Exception as exc:
                    raise ValueError(f"Unreadable image: {source}:{original}") from exc
                name = image.get("extra", {}).get("name") or image["file_name"]
                normalized = COPY_SUFFIX.sub("", name)
                annotations = by_id[image["id"]]
                reasons = []
                if not annotations:
                    reasons.append("no_id_box")
                for a in annotations:
                    box = a.get("bbox", [])
                    if len(box) != 4 or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in box):
                        reasons.append("invalid_box")
                        continue
                    x, y, w, h = box
                    if w <= 0 or h <= 0 or x < -0.01 or y < -0.01 or x + w > image["width"] + 0.01 or y + h > image["height"] + 0.01:
                        reasons.append("invalid_box")
                    if source == "dasad-v1" and w * h < 500:
                        reasons.append("tiny_box_review")
                    if x < 0.5 or y < 0.5 or x + w > image["width"] - 0.5 or y + h > image["height"] - 0.5:
                        reasons.append("border_box_review")
                valid_boxes = [a["bbox"] for a in annotations if len(a.get("bbox", [])) == 4 and a["bbox"][2] > 0 and a["bbox"][3] > 0]
                if any(overlap_of_smaller(a, b) > 0.30 for i, a in enumerate(valid_boxes) for b in valid_boxes[i + 1:]):
                    reasons.append("overlapping_id_boxes_review")
                if source == "pranw-v7" and image["file_name"] in REVIEW_PRANW:
                    reasons.append("prior_visual_review")
                if source == "dasad-v1" and image["file_name"] in REVIEW_DASAD:
                    reasons.append("prior_visual_review")
                records.append({
                    "source": source, "source_split": split, "source_image_id": image["id"],
                    "source_file": original, "source_name": name, "normalized_name": normalized,
                    "width": image["width"], "height": image["height"], "annotations": annotations,
                    "original_annotation_ids": [a["id"] for a in annotations],
                    "sha256": hashlib.sha256(blob).hexdigest(), "ahash": ahash, "dhash": dhash,
                    "thumb": thumb, "reasons": sorted(set(reasons)),
                })
    return records, zips


def link_groups(records, pair_decisions=None):
    groups = Groups(len(records))
    source_names, exacts, video_minutes, filename_codes = {}, {}, {}, {}
    by_key = {(r["source"], r["source_split"], r["source_file"].split("/", 1)[1]): i for i, r in enumerate(records)}
    for i, r in enumerate(records):
        # Cross-dataset name matching is limited to the distinctive OCR camera naming scheme.
        key = (("cross" if STRUCTURED_NAME.fullmatch(r["normalized_name"]) else r["source"]), r["normalized_name"].lower())
        if key in source_names:
            groups.join(i, source_names[key])
        else:
            source_names[key] = i
        if r["sha256"] in exacts:
            groups.join(i, exacts[r["sha256"]])
        else:
            exacts[r["sha256"]] = i
        minute = VIDEO_MINUTE.match(r["normalized_name"])
        if r["source"] == "dasad-v1" and minute:
            key_minute = minute.group(1)
            if key_minute in video_minutes:
                groups.join(i, video_minutes[key_minute])
            else:
                video_minutes[key_minute] = i
        # Candidate text is only a split key. It is never exported as OCR ground truth.
        code = FILENAME_CODE.search(r["source_name"])
        if r["source"] == "dasad-v1" and code:
            key_code = code.group(1).upper()
            if key_code in filename_codes:
                groups.join(i, filename_codes[key_code])
            else:
                filename_codes[key_code] = i
    if CONFIRMED_ALIAS[0] in by_key and CONFIRMED_ALIAS[1] in by_key:
        groups.join(by_key[CONFIRMED_ALIAS[0]], by_key[CONFIRMED_ALIAS[1]])
    near = []
    # The loose perceptual screen generates candidates only. Very close pairs are
    # linked conservatively for split safety, never declared identical or deleted.
    for i, a in enumerate(records):
        for j in range(i + 1, len(records)):
            b = records[j]
            hd = (a["dhash"] ^ b["dhash"]).bit_count()
            if hd > 4:
                continue
            ha = (a["ahash"] ^ b["ahash"]).bit_count()
            if ha > 6:
                continue
            mad = sum(abs(x - y) for x, y in zip(a["thumb"], b["thumb"])) / 256
            if mad <= 14:
                strict = mad <= 1 and hd <= 4 and ha <= 6
                if strict:
                    groups.join(i, j)
                near.append((i, j, hd, ha, round(mad, 3), strict))
    if pair_decisions:
        keys = {f"{r['source']}:{r['source_file']}": i for i, r in enumerate(records)}
        seen = set()
        for pair in pair_decisions:
            pair_key = tuple(sorted((pair["a"], pair["b"])))
            if pair_key in seen or pair["a"] not in keys or pair["b"] not in keys:
                raise ValueError(f"Invalid or repeated pair decision: {pair_key}")
            seen.add(pair_key)
            if pair["relationship"] not in ("background_only", "same_source", "same_container", "uncertain_grouped"):
                raise ValueError(f"Invalid pair relationship: {pair_key}")
            if pair["relationship"] in ("same_source", "same_container", "uncertain_grouped"):
                groups.join(keys[pair["a"]], keys[pair["b"]])
    return groups, near


def apply_review_decisions(records, path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload["archive_sha256"] != {s: v[1] for s, v in SOURCES.items()}:
        raise ValueError("Decision file is bound to different source archives")
    entries = payload["review"]
    expected = {f"{r['source']}:{r['source_file']}" for r in records if r["reasons"]}
    if set(entries) != expected:
        raise ValueError(f"Decision coverage mismatch: missing={len(expected-set(entries))}, extra={len(set(entries)-expected)}")
    for r in records:
        if not r["reasons"]:
            r["review_action"] = "AUTO_KEEP"
            continue
        entry = entries[f"{r['source']}:{r['source_file']}"]
        if entry["image_sha256"] != r["sha256"]:
            raise ValueError(f"Review image hash mismatch: {r['source_file']}")
        action = entry["action"]
        if action not in ("KEEP", "FIX", "DROP", "NEGATIVE", "PENDING"):
            raise ValueError(f"Invalid review action: {action}")
        if action == "FIX":
            keep_ids = set(entry["keep_annotation_ids"])
            original_ids = {a["id"] for a in r["annotations"]}
            if not keep_ids or not keep_ids.issubset(original_ids) or keep_ids == original_ids:
                raise ValueError(f"Invalid FIX annotation IDs: {r['source_file']}")
            r["annotations"] = [a for a in r["annotations"] if a["id"] in keep_ids]
        if action == "NEGATIVE":
            if r["annotations"]:
                raise ValueError(f"NEGATIVE has boxes: {r['source_file']}")
        r["review_action"] = action
        r["review_reason"] = entry["reason"]
    return payload


def assign_splits(records, groups):
    by_group = defaultdict(list)
    for i, r in enumerate(records):
        by_group[groups.find(i)].append(i)
    # Source train augmentations are never put into validation/test. Dasad's
    # -Copy suffix is a clue, not proof, so holdout keeps one non-Copy member.
    eligible = {}
    for root, ids in by_group.items():
        clean = [i for i in ids if records[i]["review_action"] not in ("DROP", "PENDING")]
        candidates = [i for i in clean if (records[i]["source"] == "pranw-v7" and records[i]["source_split"] in ("valid", "test")) or (records[i]["source"] == "dasad-v1" and "-Copy" not in records[i]["source_name"])]
        if candidates:
            eligible[root] = sorted(candidates, key=lambda i: (records[i]["source"], records[i]["source_name"], records[i]["sha256"]))[0]
    active = [i for i, r in enumerate(records) if r["review_action"] not in ("DROP", "PENDING")]
    target = round(len(active) * 0.1)
    rng = random.Random(SEED)
    roots = list(eligible)
    rng.shuffle(roots)
    # A source-stratified held-out selection improves representation of both datasets.
    chosen = {"valid": set(), "test": set()}
    count = {"valid": Counter(), "test": Counter()}
    overall = Counter(records[i]["source"] for i in active)
    targets = {s: round(target * overall[s] / len(active)) for s in SOURCES}
    eligible_count = Counter(records[i]["source"] for i in eligible.values())
    # PranW has fewer original (non-training-augmentation) families than its
    # proportional target needs for two held-out splits. Move that shortfall
    # to Dasad while keeping each held-out split near 10% of usable inputs.
    pranw_cap = eligible_count["pranw-v7"] // 2
    targets["pranw-v7"] = min(targets["pranw-v7"], pranw_cap)
    targets["dasad-v1"] = target - targets["pranw-v7"]
    for split in ("valid", "test"):
        for source in SOURCES:
            for root in roots:
                if root in chosen["valid"] or root in chosen["test"]:
                    continue
                if records[eligible[root]]["source"] != source:
                    continue
                if count[split][source] >= targets[source]:
                    break
                chosen[split].add(root)
                count[split][source] += 1
    decisions = []
    for i, r in enumerate(records):
        root = groups.find(i)
        if r["review_action"] == "PENDING":
            decisions.append(("review", r["review_reason"]))
        elif r["review_action"] == "DROP":
            decisions.append(("excluded", "visual_drop:" + r["review_reason"]))
        elif root in chosen["valid"] or root in chosen["test"]:
            split = "valid" if root in chosen["valid"] else "test"
            if i == eligible[root]:
                decisions.append((split, ""))
            else:
                decisions.append(("excluded", "heldout_related_variant"))
        else:
            decisions.append(("train", ""))
    return decisions, by_group, eligible, targets


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)


def verify_for_freeze(output, manifest, coco, candidate_rows):
    """Check the exported bytes and split constraints before marking a version frozen."""
    split_names = set(coco)
    hashes = set()
    group_splits = defaultdict(set)
    output_rows = defaultdict(list)
    for row in manifest:
        split = row["decision"]
        if split not in split_names:
            continue
        group_splits[row["source_group"]].add(split)
        output_rows[split].append(row)
        path = output / row["output_file"]
        if not path.is_file() or sha256_file(path) != row["image_sha256"]:
            raise ValueError(f"Exported image missing or hash mismatch: {path}")
        if row["image_sha256"] in hashes:
            raise ValueError(f"Duplicate exported image bytes: {path}")
        hashes.add(row["image_sha256"])
    if any(len(splits) != 1 for splits in group_splits.values()):
        raise ValueError("A source group crosses train/validation/test")
    for split, data in coco.items():
        if len(data["images"]) != len(output_rows[split]):
            raise ValueError(f"Image count mismatch: {split}")
        images = {im["id"]: im for im in data["images"]}
        if len(images) != len(data["images"]):
            raise ValueError(f"Duplicate COCO image ID: {split}")
        box_counts = Counter()
        for a in data["annotations"]:
            im = images.get(a["image_id"])
            if im is None or a["category_id"] != 1:
                raise ValueError(f"Invalid COCO reference or class: {split}")
            x, y, w, h = a["bbox"]
            if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > im["width"] + 0.01 or y + h > im["height"] + 0.01 or not math.isclose(a["area"], w * h, abs_tol=1e-5):
                raise ValueError(f"Invalid exported box: {split}:{a['id']}")
            box_counts[a["image_id"]] += 1
        for im, row in zip(data["images"], output_rows[split]):
            if box_counts[im["id"]] != row["bbox_count"] or (output / split / im["file_name"]) != (output / row["output_file"]):
                raise ValueError(f"COCO/manifest mismatch: {split}:{im['id']}")
    for row in candidate_rows:
        if row["output_split_a"] in split_names and row["output_split_b"] in split_names and row["output_split_a"] != row["output_split_b"]:
            if not row["visual_relationship"] or row["visual_relationship"] != "background_only":
                raise ValueError(f"Unresolved or related near pair crosses splits: {row['a']} | {row['b']}")
    return {"exported_image_hashes_unique": len(hashes), "exported_source_groups": len(group_splits), "cross_split_source_groups": 0}


def previews(output, records, decisions, zips, near):
    rng = random.Random(SEED)
    for split in ("train", "valid", "test"):
        selected = []
        for source in SOURCES:
            ids = [i for i, (d, _) in enumerate(decisions) if d == split and records[i]["source"] == source]
            selected.extend(rng.sample(ids, min(6, len(ids))))
        tiles = []
        for i in selected:
            r = records[i]
            with Image.open(io.BytesIO(zips[r["source"]].read(r["source_file"]))) as im:
                canvas = im.convert("RGB").copy()
            draw = ImageDraw.Draw(canvas)
            for a in r["annotations"]:
                x, y, w, h = a["bbox"]
                draw.rectangle((x, y, x + w, y + h), outline="#ff3333", width=max(2, round(min(canvas.size) / 250)))
            canvas.thumbnail((400, 220))
            tile = Image.new("RGB", (420, 255), "white")
            tile.paste(canvas, ((420 - canvas.width) // 2, 5))
            ImageDraw.Draw(tile).text((7, 230), f"{r['source']} | {r['source_file'].split('/',1)[1][:44]}", fill="black")
            tiles.append(tile)
        if tiles:
            sheet = Image.new("RGB", (420 * 3, 255 * math.ceil(len(tiles) / 3)), "#dddddd")
            for k, tile in enumerate(tiles):
                sheet.paste(tile, ((k % 3) * 420, (k // 3) * 255))
            sheet.save(output / f"bbox_preview_{split}.jpg", quality=88)
    remaining = [(i, j, mad) for i, j, _, _, mad, _ in near if decisions[i][0] in ("train", "valid", "test") and decisions[j][0] in ("train", "valid", "test") and decisions[i][0] != decisions[j][0]]
    remaining.sort(key=lambda row: row[2])
    remaining = remaining[:24]
    if remaining:
        sheet = Image.new("RGB", (1000, 210 * len(remaining)), "white")
        draw = ImageDraw.Draw(sheet)
        for row, (i, j, mad) in enumerate(remaining):
            for column, index in enumerate((i, j)):
                r = records[index]
                with Image.open(io.BytesIO(zips[r["source"]].read(r["source_file"]))) as image:
                    thumb = image.convert("RGB")
                    thumb.thumbnail((490, 170))
                    sheet.paste(thumb, (column * 500 + (500 - thumb.width) // 2, row * 210 + 3))
            draw.text((5, row * 210 + 179), f"{row + 1} MAD={mad}: {records[i]['source']} {records[i]['source_name'][:32]} | {records[j]['source_name'][:32]}", fill="black")
        sheet.save(output / "near_cross_split_review.jpg", quality=88)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/detection")
    parser.add_argument("--decisions", type=Path, default=DECISIONS_PATH)
    parser.add_argument("--freeze", action="store_true", help="Verify export and mark Detection Dataset v1.0 frozen")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit(f"Output exists and is nonempty: {args.output}. Move it aside before rerunning.")
    records, zips = read_archives(args.raw)
    review_payload = apply_review_decisions(records, args.decisions)
    groups, near = link_groups(records, review_payload["pairs"])
    decisions, by_group, eligible, targets = assign_splits(records, groups)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    manifest = []
    coco = {s: {"info": {"description": "ContainerVision M1 detection, grouped split, source pixels retained", "seed": SEED}, "licenses": [{"id": 1, "name": "CC BY 4.0 (as declared in source archives)", "url": "https://creativecommons.org/licenses/by/4.0/"}], "categories": [{"id": 1, "name": "container_number", "supercategory": "text"}], "images": [], "annotations": []} for s in ("train", "valid", "test")}
    output_sha = {}
    for i, r in enumerate(records):
        split, reason = decisions[i]
        dest = ""
        if split in coco:
            data = coco[split]
            blob = zips[r["source"]].read(r["source_file"])
            if r["sha256"] in output_sha:
                # Keep only one byte-identical image; remaining variants stay in manifest.
                split, reason = "excluded", "exact_duplicate"
            else:
                output_sha[r["sha256"]] = split
                suffix = Path(r["source_file"]).suffix.lower()
                filename = f"{r['source']}_{r['source_split']}_{r['source_image_id']}_{r['sha256'][:12]}{suffix}"
                path = output / split / "images" / filename
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(blob)
                dest = str(path.relative_to(output))
                image_id = len(data["images"]) + 1
                data["images"].append({"id": image_id, "file_name": f"images/{filename}", "width": r["width"], "height": r["height"], "license": 1, "source": r["source"]})
                for a in r["annotations"]:
                    data["annotations"].append({"id": len(data["annotations"]) + 1, "image_id": image_id, "category_id": 1, "bbox": a["bbox"], "area": a["bbox"][2] * a["bbox"][3], "iscrowd": 0, "segmentation": []})
        manifest.append({
            "source": r["source"], "source_archive": SOURCES[r["source"]][0], "archive_sha256": SOURCES[r["source"]][1],
            "source_split": r["source_split"], "source_file": r["source_file"], "source_name": r["source_name"],
            "source_image_id": r["source_image_id"], "source_annotation_ids": ";".join(str(a) for a in r["original_annotation_ids"]),
            "retained_annotation_ids": ";".join(str(a["id"]) for a in r["annotations"]),
            "review_action": r["review_action"], "review_reason": r.get("review_reason", ""),
            "image_sha256": r["sha256"], "source_group": groups.find(i), "decision": split, "reason": reason,
            "output_file": dest, "width": r["width"], "height": r["height"], "bbox_count": len(r["annotations"]),
        })
        decisions[i] = (split, reason)
    for split, data in coco.items():
        directory = output / split
        directory.mkdir(exist_ok=True)
        (directory / "_annotations.coco.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    write_csv(output / "manifest.csv", manifest, list(manifest[0]))
    write_csv(output / "review.csv", [m for m in manifest if m["decision"] == "review"], list(manifest[0]))
    candidate_rows = []
    pair_relationships = {tuple(sorted((p["a"], p["b"]))): p["relationship"] for p in review_payload["pairs"]}
    for i, j, hd, ha, mad, strict in near:
        a, b = records[i], records[j]
        pair_key = tuple(sorted((f"{a['source']}:{a['source_file']}", f"{b['source']}:{b['source_file']}")))
        candidate_rows.append({"a": f"{a['source']}:{a['source_file']}", "b": f"{b['source']}:{b['source_file']}", "dhash_distance": hd, "ahash_distance": ha, "thumbnail_mad": mad, "strict_grouped": strict, "same_source_group": groups.find(i) == groups.find(j), "output_split_a": decisions[i][0], "output_split_b": decisions[j][0], "visual_relationship": pair_relationships.get(pair_key, "")})
    write_csv(output / "near_candidates.csv", candidate_rows, ["a", "b", "dhash_distance", "ahash_distance", "thumbnail_mad", "strict_grouped", "same_source_group", "output_split_a", "output_split_b", "visual_relationship"])
    previews(output, records, decisions, zips, near)
    cross_rows = [r for r in candidate_rows if r["output_split_a"] in coco and r["output_split_b"] in coco and r["output_split_a"] != r["output_split_b"]]
    unreviewed_cross = sum(not r["visual_relationship"] for r in cross_rows)
    pending = any(r["review_action"] == "PENDING" for r in records)
    if args.freeze and (pending or unreviewed_cross):
        raise ValueError(f"Cannot freeze: pending review={pending}, unreviewed cross-split pairs={unreviewed_cross}")
    freeze_checks = verify_for_freeze(output, manifest, coco, candidate_rows) if args.freeze else None
    artifact_sha256 = {str(p.relative_to(output)): sha256_file(p) for p in [output / "manifest.csv", output / "near_candidates.csv", *(output / split / "_annotations.coco.json" for split in coco)]}
    script_sha256 = sha256_file(Path(__file__))
    decision_sha256 = sha256_file(args.decisions)
    identity = {"version": "detection_v1.0", "seed": SEED, "archive_sha256": {s: v[1] for s, v in SOURCES.items()}, "decision_sha256": decision_sha256, "script_sha256": script_sha256, "artifact_sha256": artifact_sha256}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    summary = {
        "seed": SEED, "archive_sha256": {s: v[1] for s, v in SOURCES.items()}, "input_images": len(records),
        "decision_sha256": decision_sha256, "script_sha256": script_sha256, "dataset_fingerprint_sha256": fingerprint,
        "version_status": "frozen_v1.0" if args.freeze else "candidate_pending_user_review" if pending else "candidate_unreviewed_pairs" if unreviewed_cross else "ready_for_freeze_verification",
        "freeze_checks": freeze_checks,
        "review_actions": dict(Counter(r["review_action"] for r in records if r["reasons"])),
        "input_by_source": dict(Counter(r["source"] for r in records)), "group_count": len(by_group),
        "holdout_target_per_split": targets,
        "output_by_split": {s: {"images": len(coco[s]["images"]), "boxes": len(coco[s]["annotations"]), "source_images": dict(Counter(im["source"] for im in coco[s]["images"]))} for s in coco},
        "decisions": dict(Counter(d for d, _ in decisions)),
        "review_reasons": dict(Counter(reason for r in records for reason in r["reasons"])),
        "exclusion_reasons": dict(Counter(reason for d, reason in decisions if d == "excluded")),
        "near_candidate_pairs": len(near), "strict_grouped_pairs": sum(x[5] for x in near),
        "loose_cross_split_candidates": sum(decisions[i][0] in coco and decisions[j][0] in coco and decisions[i][0] != decisions[j][0] for i, j, *_ in near),
        "visually_classified_cross_split_candidates": len(cross_rows) - unreviewed_cross,
        "unreviewed_cross_split_candidates": unreviewed_cross,
        "artifact_sha256": artifact_sha256,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
