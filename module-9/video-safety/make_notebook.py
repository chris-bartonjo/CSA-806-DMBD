"""Write and run video_safety.ipynb (CSA 806 Module 9 mini-project 41740).

Video analytics for public safety. Two open sample clips stand in for CCTV in a Kenyan city: a pedestrian
walkway and a car park with people, bicycles and cars. The notebook segments each video in time (scene cuts and
activity levels from background subtraction), detects and tracks people and vehicles with the latest Ultralytics
YOLO model, and turns the tracks into safety measures (crowding, lingering, hot spots and close passes between
people and vehicles). Figures and results are saved for the report.
Run:  python make_notebook.py yolo26m.pt   (the clips must be in data/, see README.md)
"""
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent
NB = HERE / "video_safety.ipynb"
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Video Analytics for Public Safety in Kenyan Cities

CSA 806 Data Mining and Big Data, Module 9, mini-project 41740.

**Task.** Collect or simulate video data from public spaces, implement video segmentation and object detection,
and propose actionable strategies to improve urban safety.

**Data.** No open CCTV footage of Kenyan streets was found, so two open sample clips are used to simulate city
cameras:

* **Walkway** (`vtest.avi`, OpenCV sample data). A fixed camera over a busy pedestrian walkway, like a footbridge
  or a pavement in Nairobi CBD.
* **Car park** (`person-bicycle-car-detection.mp4`, Intel IoT DevKit sample videos, CC BY 4.0). A fixed camera
  over a car park with a footpath, used by pedestrians, cyclists and cars, like a mall car park or a bus stage.

**Methods.**

1. **Video segmentation.** In time, scene cuts are found from colour histogram changes between frames, and
   activity segments from the share of moving pixels found by background subtraction (OpenCV MOG2). In space,
   MOG2 separates moving foreground from the still background, and YOLO instance segmentation outlines each
   person and vehicle pixel by pixel.
2. **Object detection and tracking.** The latest Ultralytics YOLO model (pretrained on COCO) detects people,
   bicycles, motorcycles, cars, buses and trucks. ByteTrack links detections across frames so each object keeps
   one ID.
3. **Safety measures.** People per frame (crowding), how long each person stays and how far they move
   (lingering), where people gather (heat maps) and how close people come to moving vehicles (close passes).
""")

code("""
import json, platform, time
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
import torch, ultralytics
from ultralytics import YOLO

FIG = Path("figures"); FIG.mkdir(exist_ok=True)
DATA = Path("data")
CLIPS = {"Walkway": DATA / "vtest.avi", "Car park": DATA / "person-bicycle-car-detection.mp4"}
MODEL = "__MODEL__"
SEG_MODEL = MODEL.replace(".pt", "-seg.pt")
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 10})
print("Python", platform.python_version(), "| OpenCV", cv2.__version__, "| Ultralytics", ultralytics.__version__,
      "| PyTorch", torch.__version__, "| device", DEVICE, "| models", MODEL, SEG_MODEL)
""")

md("""
## 1. Load the videos

Every frame is read once and kept in memory (both clips are short). Frame rate, size and length are listed.
""")

code("""
def read_frames(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames, fps

VID = {}
for name, path in CLIPS.items():
    frames, fps = read_frames(path)
    VID[name] = {"frames": frames, "fps": fps}
meta = pd.DataFrame([{"clip": n, "file": CLIPS[n].name, "frames": len(v["frames"]), "fps": round(v["fps"], 2),
                      "width": v["frames"][0].shape[1], "height": v["frames"][0].shape[0],
                      "seconds": round(len(v["frames"]) / v["fps"], 1)} for n, v in VID.items()])
meta
""")

md("""
## 2. Temporal segmentation

**2a. Scene cuts.** Each frame is turned into a hue and saturation histogram. The Bhattacharyya distance
between neighbouring frames is near 0 when the scene stays the same and jumps at a cut (a camera switch). A cut
is marked when the distance is above 0.35.

**2b. Activity segments.** OpenCV's MOG2 background subtractor learns the still background and marks moving
pixels in each frame. Shadows (grey in the mask) are dropped and small specks are cleaned with a morphological
opening. The share of moving pixels is a simple measure of activity. It is averaged over 2-second windows, each
window is labelled low, normal or high (lower third, middle third, upper third for that clip), and neighbouring
windows with the same label are joined into one segment.
""")

code("""
CUT = 0.35
WIN = 2.0
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

def hist_hs(f):
    hsv = cv2.cvtColor(cv2.resize(f, (320, 180)), cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
    return cv2.normalize(h, h).flatten()

for name, v in VID.items():
    hs = [hist_hs(f) for f in v["frames"]]
    v["hdiff"] = np.array([0.0] + [cv2.compareHist(hs[i - 1], hs[i], cv2.HISTCMP_BHATTACHARYYA)
                                   for i in range(1, len(hs))])
    v["cuts"] = [int(i) for i in np.where(v["hdiff"] > CUT)[0]]
    mog = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=32, detectShadows=True)
    share, masks = [], {}
    for i, f in enumerate(v["frames"]):
        m = mog.apply(f)
        m = cv2.morphologyEx((m == 255).astype(np.uint8) * 255, cv2.MORPH_OPEN, kernel)
        share.append(m.mean() / 255)
        masks[i] = m if i % 25 == 0 else None
    v["motion"] = np.array(share)
    v["masks"] = {k: m for k, m in masks.items() if m is not None}

    w = max(1, int(round(WIN * v["fps"])))
    n_win = len(share) // w
    win = pd.DataFrame({"start_s": np.arange(n_win) * WIN,
                        "motion": [v["motion"][k * w:(k + 1) * w].mean() for k in range(n_win)]})
    win = win.iloc[1:].copy()   # the first window is used by MOG2 to learn the background
    q1, q2 = win.motion.quantile([1 / 3, 2 / 3])
    win["level"] = np.where(win.motion <= q1, "low", np.where(win.motion <= q2, "normal", "high"))
    seg = (win.level != win.level.shift()).cumsum()
    v["segments"] = (win.groupby(seg).agg(start_s=("start_s", "first"), end_s=("start_s", "last"),
                                         level=("level", "first"), motion=("motion", "mean"))
                        .assign(end_s=lambda d: d.end_s + WIN).reset_index(drop=True))
    print(f"{name}: {len(v['cuts'])} scene cuts (max histogram distance {v['hdiff'][1:].max():.3f}), "
          f"{len(v['segments'])} activity segments, moving pixels {100 * v['motion'][w:].mean():.2f}% on average")
""")

code("""
for name, v in VID.items():
    print(name)
    print(v["segments"].assign(motion=lambda d: (100 * d.motion).round(2)).to_string(index=False))
""")

md("""
## 3. Object detection and tracking with YOLO

The model runs on every frame with ByteTrack tracking. Only road-user classes from COCO are kept: person (0),
bicycle (1), car (2), motorcycle (3), bus (5) and truck (7). Detections below 0.30 confidence are dropped.
Each detection is stored with its frame number, track ID, class, confidence and box.
""")

code("""
KEEP = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
model = YOLO(MODEL)

for name, v in VID.items():
    model.predictor = None          # fresh tracker for each clip
    rows, t0 = [], time.perf_counter()
    for i, r in enumerate(model.track(source=str(CLIPS[name]), stream=True, persist=True, tracker="bytetrack.yaml",
                                      classes=list(KEEP), conf=0.30, device=DEVICE, verbose=False)):
        b = r.boxes
        if b is None or len(b) == 0:
            continue
        ids = b.id.int().tolist() if b.id is not None else [-1] * len(b)
        for tid, c, p, (x1, y1, x2, y2) in zip(ids, b.cls.int().tolist(), b.conf.tolist(), b.xyxy.tolist()):
            rows.append((i, tid, KEEP[c], p, x1, y1, x2, y2))
    secs = time.perf_counter() - t0
    det = pd.DataFrame(rows, columns=["frame", "track", "cls", "conf", "x1", "y1", "x2", "y2"])
    det["cx"], det["fy"] = (det.x1 + det.x2) / 2, det.y2      # centre x and foot point y
    v["det"], v["speed_fps"] = det, len(v["frames"]) / secs
    print(f"{name}: {len(det):,} detections in {secs:.1f} s ({v['speed_fps']:.1f} frames per second), "
          f"mean confidence {det.conf.mean():.2f}")
    print("   detections by class:", det.cls.value_counts().to_dict())
    print("   unique tracks by class:", det[det.track >= 0].groupby("cls").track.nunique().to_dict())
""")

md("""
## 4. Safety measures from the tracks

* **Crowding.** People detected in each frame. The peak and the average are reported, and the average for each
  activity segment from section 2.
* **Lingering.** For each tracked person, the time on camera and the straight-line distance between where the
  track starts and ends. A person seen for at least 8 seconds who moves less than 15% of the frame width is
  flagged as lingering. At a bus stage this can be someone waiting; at an ATM or a dark corner it may need a
  second look by an operator.
* **Hot spots.** The foot point (bottom centre of each person box) of every detection is counted on a grid and
  shown over the median frame (the empty background).
* **Parked or moving vehicles.** A vehicle track that moves less than 5% of the frame width from start to end is
  parked. Only moving vehicles count as a danger to people on foot.
* **Close passes (car park clip).** In each frame the distance from each person's foot point to the nearest edge
  of each moving vehicle box is measured. A pair closer than 4% of the frame height counts as a close pass. Pairs
  of track IDs are counted once, and the closest gap seen in the whole clip is kept.
""")

code("""
LINGER_S, LINGER_MOVE, CLOSE = 8.0, 0.15, 0.04

def per_frame_counts(v):
    d = v["det"]
    n = len(v["frames"])
    c = d.groupby(["frame", "cls"]).size().unstack(fill_value=0).reindex(range(n), fill_value=0)
    return c

summary = {}
for name, v in VID.items():
    d, fps, W = v["det"], v["fps"], v["frames"][0].shape[1]
    cnt = per_frame_counts(v)
    v["counts"] = cnt
    people = cnt["person"] if "person" in cnt else pd.Series(0, index=cnt.index)
    t = cnt.index / fps
    seg = v["segments"].copy()
    seg["people_mean"] = [people[(t >= a) & (t < b)].mean() for a, b in zip(seg.start_s, seg.end_s)]
    v["segments"] = seg
    p = d[(d.cls == "person") & (d.track >= 0)]
    tr = p.groupby("track").agg(first=("frame", "min"), last=("frame", "max"), n=("frame", "size"),
                                x0=("cx", "first"), y0=("fy", "first"), x1=("cx", "last"), y1=("fy", "last"))
    tr["seconds"] = (tr["last"] - tr["first"] + 1) / fps
    tr["moved"] = np.hypot(tr.x1 - tr.x0, tr.y1 - tr.y0) / W
    tr["linger"] = (tr.seconds >= LINGER_S) & (tr.moved < LINGER_MOVE)
    v["tracks"] = tr
    vt = d[(d.cls != "person") & (d.track >= 0)].groupby("track").agg(
        cls=("cls", lambda c: c.mode()[0]), first=("frame", "min"), last=("frame", "max"),
        x0=("cx", "first"), y0=("fy", "first"), x1=("cx", "last"), y1=("fy", "last"))
    vt["moved"] = np.hypot(vt.x1 - vt.x0, vt.y1 - vt.y0) / W
    vt["state"] = np.where(vt.moved >= 0.05, "moving", "parked")
    v["vtracks"] = vt
    moving_ids = set(vt.index[vt.state == "moving"])
    v["moving_ids"] = moving_ids
    summary[name] = {"people_peak": int(people.max()), "people_mean": round(float(people.mean()), 2),
                     "person_tracks": int(len(tr)), "median_seconds": round(float(tr.seconds.median()), 1),
                     "lingering": int(tr.linger.sum()),
                     "linger_tracks": tr[tr.linger][["seconds", "moved", "x1", "y1"]].round(2).reset_index().to_dict("records"),
                     "vehicle_tracks": vt.groupby(["state", "cls"]).size().rename("n").reset_index().to_dict("records"),
                     "segments": seg.assign(motion=lambda s: (100 * s.motion).round(2),
                                            people_mean=lambda s: s.people_mean.round(1)).to_dict("records")}
    print(f"{name}: peak {summary[name]['people_peak']} people in one frame, mean {summary[name]['people_mean']}, "
          f"{len(tr)} person tracks, median {summary[name]['median_seconds']} s on camera, "
          f"{summary[name]['lingering']} flagged as lingering")
    print("   vehicle tracks:", vt.groupby(["state", "cls"]).size().to_dict())
    print(seg.assign(motion=lambda s: (100 * s.motion).round(2), people_mean=lambda s: s.people_mean.round(1))
             .to_string(index=False))
""")

code("""
def edge_gap(px, py, b):
    dx = max(b.x1 - px, 0, px - b.x2)
    dy = max(b.y1 - py, 0, py - b.y2)
    return np.hypot(dx, dy)

v = VID["Car park"]
d, H, fps = v["det"], v["frames"][0].shape[0], v["fps"]
veh = d[d.cls.isin(["car", "bus", "truck", "motorcycle"]) & d.track.isin(v["moving_ids"])]
ppl = d[(d.cls == "person") & (d.track >= 0)]
events, gaps = [], []
for f, pf in ppl.groupby("frame"):
    vf = veh[veh.frame == f]
    for _, a in pf.iterrows():
        for _, b in vf.iterrows():
            # a person inside a car box is the driver or a passenger, not a pedestrian
            if b.x1 <= a.cx <= b.x2 and b.y1 <= a.fy <= b.y2 and (a.y2 - a.y1) < (b.y2 - b.y1):
                continue
            g = edge_gap(a.cx, a.fy, b) / H
            gaps.append((f, g))
            if g < CLOSE:
                events.append((f, int(a.track), int(b.track), b.cls, g))
ev = pd.DataFrame(events, columns=["frame", "person", "vehicle", "vehicle_cls", "gap"])
pairs = ev.groupby(["person", "vehicle"]).agg(vehicle_cls=("vehicle_cls", "first"), first_s=("frame", "min"),
                                              frames=("frame", "size"), min_gap=("gap", "min"))
pairs["first_s"] = (pairs.first_s / fps).round(1)
S = summary["Car park"]
S["close_pass_pairs"] = int(len(pairs))
S["close_pass_frames"] = int(ev.frame.nunique()) if len(ev) else 0
S["frames_person_and_moving_vehicle"] = int(len({f for f, _ in gaps}))
S["closest_gap_share_of_height"] = round(float(min(g for _, g in gaps)), 3) if gaps else None
S["closest_gap_s"] = round(min(gaps, key=lambda x: x[1])[0] / fps, 1) if gaps else None
print(f"Frames with a person and a moving vehicle together: {S['frames_person_and_moving_vehicle']}")
print(f"Closest gap: {S['closest_gap_share_of_height']} of frame height at {S['closest_gap_s']} s")
print(f"Close passes (gap under {CLOSE:.0%} of height): {len(pairs)} person-vehicle pairs in {S['close_pass_frames']} frames")
pairs.sort_values("min_gap").head(10)
""")

md("""
## 5. Figures
""")

code("""
fig, axes = plt.subplots(2, 1, figsize=(10, 5.2), sharex=False)
LVL = {"low": "#d6eaf8", "normal": "#fdebd0", "high": "#f5b7b1"}
for ax, (name, v) in zip(axes, VID.items()):
    t = np.arange(len(v["motion"])) / v["fps"]
    for _, s in v["segments"].iterrows():
        ax.axvspan(s.start_s, s.end_s, color=LVL[s.level], lw=0)
    ax.plot(t, 100 * v["motion"], color="#34495e", lw=1, label="moving pixels (%)")
    ax2 = ax.twinx()
    ax2.plot(t, v["hdiff"], color="#8e44ad", lw=0.8, alpha=0.7, label="histogram distance")
    ax2.axhline(CUT, color="#8e44ad", ls=":", lw=0.8)
    ax2.set_ylim(0, 0.6); ax2.set_ylabel("histogram\\ndistance", color="#8e44ad"); ax2.grid(False)
    ax.set_ylabel("moving pixels (%)"); ax.set_title(f"{name}: activity segments (blue low, orange normal, red high)")
axes[-1].set_xlabel("seconds")
plt.tight_layout(); plt.savefig(FIG / "fig1_segmentation.png", dpi=150); plt.show()
""")

code("""
COLS = {"person": (46, 204, 113), "bicycle": (241, 196, 15), "car": (231, 76, 60), "motorcycle": (230, 126, 34),
        "bus": (155, 89, 182), "truck": (52, 152, 219)}

def annotate(name, i):
    v = VID[name]
    img = v["frames"][i].copy()
    for _, r in v["det"][v["det"].frame == i].iterrows():
        c = COLS[r.cls][::-1]
        cv2.rectangle(img, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), c, 2)
        lab = f"{r.cls} {int(r.track)}" if r.track >= 0 else r.cls
        cv2.putText(img, lab, (int(r.x1), max(12, int(r.y1) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1, cv2.LINE_AA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def mask_at(name, i):
    ks = sorted(VID[name]["masks"])
    return VID[name]["masks"][min(ks, key=lambda k: abs(k - i))]

pick = {}
for name, v in VID.items():
    c = v["counts"].sum(axis=1)
    pick[name] = int(c.idxmax())
seg_model = YOLO(SEG_MODEL)

def instance_masks(name, i):
    r = seg_model.predict(VID[name]["frames"][i], classes=list(KEEP), conf=0.30, device=DEVICE, verbose=False)[0]
    img = cv2.cvtColor(VID[name]["frames"][i], cv2.COLOR_BGR2RGB).astype(float) * 0.45
    n = 0
    if r.masks is not None:
        for m, c in zip(r.masks.data.cpu().numpy(), r.boxes.cls.int().tolist()):
            m = cv2.resize(m, (img.shape[1], img.shape[0])) > 0.5
            img[m] = 0.35 * img[m] + 0.65 * np.array(COLS[KEEP[c]])
            n += 1
    return img.astype(np.uint8), n

fig, axes = plt.subplots(2, 3, figsize=(13, 6.0))
for row, name in zip(axes, VID):
    i = pick[name]
    row[0].imshow(annotate(name, i)); row[0].set_title(f"{name}, frame {i}: detections and track IDs", fontsize=9)
    row[1].imshow(mask_at(name, i), cmap="gray"); row[1].set_title(f"{name}: MOG2 moving pixels", fontsize=9)
    im, n = instance_masks(name, i)
    row[2].imshow(im); row[2].set_title(f"{name}: instance segmentation ({n} objects)", fontsize=9)
    for a in row:
        a.axis("off")
plt.tight_layout(); plt.savefig(FIG / "fig2_detections.png", dpi=150); plt.show()
""")

code("""
fig, axes = plt.subplots(2, 1, figsize=(10, 5))
for ax, (name, v) in zip(axes, VID.items()):
    d = v["det"]
    keep = d[(d.cls == "person") | (d.cls == "bicycle") | d.track.isin(v["moving_ids"])]
    cnt = keep.groupby(["frame", "cls"]).size().unstack(fill_value=0).reindex(range(len(v["frames"])), fill_value=0)
    t = cnt.index / v["fps"]
    for cls in ["person", "car", "bicycle", "motorcycle", "bus", "truck"]:
        if cls in cnt and cnt[cls].sum() > 0:
            lab = cls if cls in ("person", "bicycle") else f"{cls} (moving)"
            ax.plot(t, cnt[cls].rolling(5, min_periods=1).mean(), lw=1.3, label=lab,
                    color=np.array(COLS[cls]) / 255)
    for _, sg in v["segments"][v["segments"].level == "high"].iterrows():
        ax.axvspan(sg.start_s, sg.end_s, color="#f5b7b1", alpha=0.35, lw=0)
    ax.set_title(f"{name}: people and moving vehicles per frame (5-frame average, red bands = high activity)")
    ax.set_ylabel("count")
    ax.legend(loc="upper right", ncol=3, fontsize=8, frameon=False)
axes[-1].set_xlabel("seconds")
plt.tight_layout(); plt.savefig(FIG / "fig3_counts.png", dpi=150); plt.show()
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
for ax, (name, v) in zip(axes, VID.items()):
    bg = np.median(np.stack(v["frames"][::10]), axis=0).astype(np.uint8)
    H, W = bg.shape[:2]
    p = v["det"][v["det"].cls == "person"]
    hm, _, _ = np.histogram2d(p.fy, p.cx, bins=[H // 6, W // 6], range=[[0, H], [0, W]])
    hm = cv2.GaussianBlur(hm, (0, 0), 2.5)
    ax.imshow(cv2.cvtColor(bg, cv2.COLOR_BGR2RGB))
    ax.imshow(np.ma.masked_less(hm, hm.max() * 0.12), cmap="inferno", alpha=0.6, extent=(0, W, H, 0))
    lg = v["tracks"][v["tracks"].linger]
    ax.scatter(lg.x1, lg.y1, s=60, facecolors="none", edgecolors="cyan", lw=1.5, label="lingering person (end point)")
    ax.set_title(f"{name}: where people stand and walk"); ax.axis("off")
    if len(lg):
        ax.legend(loc="lower left", fontsize=8, frameon=True)
plt.tight_layout(); plt.savefig(FIG / "fig4_heatmap.png", dpi=150); plt.show()
""")

md("""
## 6. Save the results
""")

code("""
res = {"model": MODEL, "seg_model": SEG_MODEL, "device": DEVICE, "ultralytics": ultralytics.__version__, "opencv": cv2.__version__,
       "meta": meta.to_dict("records"),
       "scene_cuts": {n: v["cuts"] for n, v in VID.items()},
       "max_hist_distance": {n: round(float(v["hdiff"][1:].max()), 3) for n, v in VID.items()},
       "speed_fps": {n: round(v["speed_fps"], 1) for n, v in VID.items()},
       "detections": {n: v["det"].cls.value_counts().to_dict() for n, v in VID.items()},
       "tracks": {n: v["det"][v["det"].track >= 0].groupby("cls").track.nunique().to_dict() for n, v in VID.items()},
       "mean_conf": {n: round(float(v["det"].conf.mean()), 3) for n, v in VID.items()},
       "summary": summary,
       "close_pass_examples": pairs.sort_values("min_gap").head(10).reset_index().to_dict("records")}
Path("results_video_safety.json").write_text(json.dumps(res, indent=2, default=float))
print(json.dumps({k: res[k] for k in ["speed_fps", "tracks", "mean_conf"]}, indent=1))
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
if __name__ == "__main__":
    import sys
    model = sys.argv[1] if len(sys.argv) > 1 else "yolo26m.pt"
    for c in nb.cells:
        c.source = c.source.replace("__MODEL__", model)
    NotebookClient(nb, timeout=1800, resources={"metadata": {"path": str(HERE)}}).execute()
    nbf.write(nb, NB)
    print("wrote", NB)
