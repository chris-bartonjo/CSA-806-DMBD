# Module 9 Mini-Project: Video Analytics for Public Safety

Two open fixed-camera clips stand in for CCTV in a Kenyan city. Each video is segmented in time and space, people and vehicles are detected and tracked with Ultralytics YOLO26, and the tracks are turned into safety measures: crowding, lingering, hot spots and close passes between people and moving vehicles.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
mkdir -p data
curl -L -o data/vtest.avi https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi
curl -L -o data/person-bicycle-car-detection.mp4 https://github.com/intel-iot-devkit/sample-videos/raw/master/person-bicycle-car-detection.mp4
python make_notebook.py yolo26m.pt   # writes and runs video_safety.ipynb; the YOLO26 weights download on first use
```

## Data

| Clip | Source | Scene | Frames | fps | Size |
|---|---|---|---:|---:|---|
| Walkway | `vtest.avi`, OpenCV sample data | busy pedestrian walkway, like a CBD pavement | 795 | 10 | 768x576 |
| Car park | `person-bicycle-car-detection.mp4`, [Intel IoT DevKit sample videos](https://github.com/intel-iot-devkit/sample-videos) (CC BY 4.0) | car park with a footpath, like a mall car park or bus stage | 647 | 12 | 768x432 |

No open CCTV footage of Kenyan streets was found, so these clips are used as a simulation.

## Methods

* **Segmentation in time.** Scene cuts from HSV colour histogram changes (Bhattacharyya distance, cut at 0.35). Activity segments from the share of moving pixels found by OpenCV MOG2 background subtraction, in 2 second windows labelled low, normal or high by tertile.
* **Segmentation in space.** The MOG2 foreground mask, and YOLO26m-seg instance masks that outline each person and vehicle.
* **Detection and tracking.** YOLO26m (COCO classes person, bicycle, car, motorcycle, bus, truck, confidence 0.30) with ByteTrack, run on the Apple GPU (MPS) or CPU.
* **Safety measures.** People per frame, time on camera, lingering (8 s or more while moving less than 15% of the frame width), heat maps of foot points, parked against moving vehicles (moved 5% of the width or more) and close passes (gap under 4% of the frame height between a person and a moving vehicle).

## Results

![detections](figures/fig2_detections.png)

* **No scene cuts** in either clip, as expected for fixed cameras (largest histogram distance 0.10 and 0.27).
* **Walkway.** 35 person tracks, up to 9 people at once (mean 5.9), median 10.7 s on camera. The high activity segment from 50 to 76 s has 2.4% moving pixels and 6.5 people on average. 8 people lingered, 5 of them at the right edge of the view, which points to a blind spot. The 5 vehicle tracks are parked.
* **Car park.** 8 person tracks, 2 bicycles and 2 cars, all moving. The high activity segments (14 to 20 s and 42 to 50 s) match the times a car drives through. People and a moving vehicle were in view together in 61 frames, but there were no close passes (closest gap 25% of the frame height).
* **Speed.** About 30 and 38 frames per second on an Apple silicon laptop, fast enough for live use.

![heat map](figures/fig4_heatmap.png)

## Files

| File | What it is |
|---|---|
| `video_safety.ipynb` | The analysis, with outputs |
| `make_notebook.py` | Writes and runs the notebook |
| `results_video_safety.json` | Segments, track counts, lingering tracks, close pass checks and speed |
| `figures/` | Segmentation, detections and masks, counts over time, heat maps |
