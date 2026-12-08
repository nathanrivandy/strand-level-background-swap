# Green-Screen-Free Video Matting: MatAnyone 2 vs rembg

Individual project for a Computer Vision course. I test **MatAnyone 2** (CVPR 2026), a video matting model, on stock footage and compare it with **rembg**, a popular tool that removes the background from each frame separately.

This repo does not train any model. It contains an evaluation notebook (Google Colab, T4 GPU), the results, and the demo video.

![Side-by-side frame: original, rembg, MatAnyone 2](results/samples/frame_0150.jpg)

Demo video: [`results/demo_side_by_side.mp4`](results/demo_side_by_side.mp4) (Original | rembg | MatAnyone 2)

## Paper

> Peiqing Yang, Shangchen Zhou, Kai Hao, Qingyi Tao. **MatAnyone 2: Scaling Video Matting via a Learned Quality Evaluator.** CVPR 2026.
> Paper: https://arxiv.org/abs/2512.11782 · Code: https://github.com/pq-yang/MatAnyone2

## How the pipeline works

1. **First-frame mask.** rembg (`u2net_human_seg`) cuts out the person in frame 0. The notebook thresholds that mask to 0/255, because MatAnyone 2's mask erosion treats only pixels equal to 255 as foreground.
2. **MatAnyone 2.** It takes that single mask and follows the person through the rest of the clip with a memory of earlier frames. The notebook loads the model with `MatAnyone2.from_pretrained("PeiqingYang/MatAnyone2")` and runs the same loop as the repo's `InferenceCore.process_video()`: 10 warm-up frames, mask dilate/erode, `step()`, and `output_prob_to_mask()`. It reads frames with OpenCV instead of loading the whole video into RAM.
3. **Baseline.** rembg processes every frame separately.
4. **Composite.** The notebook blends both alpha mattes onto a new background and writes the three panels into one video with FPS labels.

## Results (Colab T4)

### Main clip: 300 frames, long hair blowing in the wind

| Method | ms/frame | FPS | Mean flicker (lower is better) | Flicker p95 | % soft-edge pixels |
|---|---|---|---|---|---|
| rembg (u2net_human_seg) | 72.7 | 13.8 | 8.06 | 17.14 | 2.93 |
| MatAnyone 2 | 125.0 | 8.0 | 5.51 | 9.20 | 4.38 |

- **Flicker** is the mean absolute change of the alpha matte between consecutive frames, on a 0–255 scale. Real motion also raises it, so compare the two methods on the same clip instead of reading it as an absolute score. The gap was largest while the hair whipped around (frames 0–90). When the subject held still, both methods scored the same.
- **% soft-edge pixels** is the share of pixels with alpha between 5% and 95%, such as fine hair. It describes the matte and is not a quality score on its own.

![Time per frame and flicker per frame](results/time_and_flicker.png)

**Visual check.** rembg leaves a teal halo of the old sky around the hair. MatAnyone 2 keeps separate strands and lets the new background show through them. I checked the sample frames by hand and preferred MatAnyone 2 in every one, with far less old background leaking in. A few of the thinnest strands fade out.

![Hair close-up: rembg (left) vs MatAnyone 2 (right)](results/samples/zoom_0150.jpg)

### Accuracy test: 150 frames of a green-screen clip

The main clip has no ground truth. To get one, I:
1. keyed out the green of a green-screen stock clip with an HSV chroma key, which gives a rough ground-truth alpha;
2. placed the person on a new background, so the test video no longer contains any green;
3. ran both methods on that composite and compared their alpha mattes with the ground truth.

| Method | Mean alpha error (MAD %, lower is better) | Mask IoU (higher is better) | Flicker |
|---|---|---|---|
| rembg | 0.440 | 0.989 | 1.40 |
| MatAnyone 2 | 0.072 | 0.998 | 1.43 |

MatAnyone 2 had a lower error on all 150 frames. rembg's IoU dipped to 0.93 on a few frames, while MatAnyone 2 stayed above 0.996.

![Per-frame MAD and IoU](results/accuracy_per_frame.png)

## Limitations

- MatAnyone 2 runs 1.7x slower than rembg here (8 FPS on a T4), so it cannot run live.
- It depends on a correct first-frame mask. A wrong mask carries through the whole video.
- The chroma-key ground truth is rough around fine hair. The plain background also keeps the error numbers small for both methods.
- I tested two clips. Treat this as a demo, not a benchmark; the paper reports the full evaluation.
- The two methods may not run on the same device. The notebook prints whether rembg used `CUDAExecutionProvider` (GPU) or the CPU.

## How to run

1. Open `matanyone2_vs_rembg.ipynb` in Google Colab and select **Runtime → Change runtime type → T4 GPU**.
2. Run the cells in order. The notebook clones the MatAnyone 2 repo and downloads the weights from Hugging Face by itself.
3. Upload a video of one person (about 10 s) and, optionally, a background photo.
4. Optional: upload a green-screen clip for the accuracy test (section 11).
5. The last cell downloads everything as `results.zip`, using the same file names as the `results/` folder below.

The notebook's explanations are in Indonesian. The code is plain Python.

## Repository contents

```
greenscreen-free-video-matting/
├── README.md
├── matanyone2_vs_rembg.ipynb        Colab notebook with every step
└── results/
    ├── demo_side_by_side.mp4        demo video: Original | rembg | MatAnyone 2
    ├── single_frame_test.jpg        single-frame test: first-frame mask, both alpha mattes, result
    ├── main_clip_summary.csv        main clip: speed, flicker, soft-edge pixels per method
    ├── main_clip_per_frame.csv      the same metrics for every frame
    ├── time_and_flicker.png         chart of time per frame and flicker per frame
    ├── accuracy_summary.csv         green-screen test: MAD, IoU, flicker per method
    ├── accuracy_per_frame.csv       green-screen test: MAD and IoU for every frame
    ├── accuracy_per_frame.png       chart of MAD and IoU per frame
    └── samples/
        ├── frame_0000.jpg, frame_0150.jpg, frame_0270.jpg   side-by-side frames
        └── zoom_0000.jpg, zoom_0150.jpg, zoom_0270.jpg      hair close-ups (left: rembg, right: MatAnyone 2)
```

This repo leaves out the MatAnyone 2 weights, which the notebook downloads from Hugging Face (NTU S-Lab License 1.0, non-commercial), and the original stock files, which are linked under Credits.

## Credits

- **MatAnyone 2** by Yang et al., NTU S-Lab License 1.0 (non-commercial use).
- **rembg** by Daniel Gatis (https://github.com/danielgatis/rembg), MIT License.
- Stock footage from Pexels (Pexels License):
  - "Woman in red dress outdoors on a windy day" by Zulfugar Karimov: https://www.pexels.com/video/woman-in-red-dress-outdoors-on-a-windy-day-34528666/
  - Green-screen clip by [Hrutik Tidke: https://www.pexels.com/video/young-man-expressively-speaking-on-green-screen-30400393/ OR SERGEY ZIMA: https://www.pexels.com/video/a-woman-dancing-with-headphones-over-a-green-background-6905125/]
  - Beach background photo by Zukiman Mohamad: https://www.pexels.com/photo/view-of-beach-338533/
