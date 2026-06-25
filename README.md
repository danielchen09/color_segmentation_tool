# HSV Color Segmentation Tool

A local Streamlit app for interactively building HSV color segmentation masks from an uploaded image. Add include samples for colors you want to keep, add exclude samples for colors you want to watch, and tune the HSV bounds until the mask looks right.

## Setup

```bash
conda create -n hsv-seg python=3.10
conda activate hsv-seg
pip install -r requirements.txt
```

You can also use any existing conda environment with Python 3.10 or newer.

## Run

```bash
conda activate hsv-seg
streamlit run app.py
```

Open the local URL printed by Streamlit in your browser.

## How To Use

1. Upload a PNG, JPG, or JPEG image from the sidebar.
2. Choose a click mode:
   - **Add include point** samples colors that should be included in the mask.
   - **Add exclude point** marks colors that should ideally stay outside the mask.
   - **Remove nearest point** removes the nearest include or exclude point within the sidebar radius.
3. Tune sampling radius, percentiles, HSV tolerances, and optional morphology.
4. Enable circle detection if you want to find circular objects in the mask or grayscale image.
5. Download the config JSON, mask PNG, segmented PNG, overlay PNG, or circle detection PNG.

Include points define the HSV range. Each point samples a circular patch around the clicked pixel. Exclude points do not train a separate classifier in this version; they report how many exclude-sampled pixels currently fall inside the include mask.

## Circle Detection

Circle detection uses OpenCV's Hough circle transform. It can run on either:

- `mask`: best when HSV segmentation already isolates the circular object.
- `image`: best when the original grayscale edges are clearer than the mask.

Tune min/max radius first, then adjust accumulator threshold. Lower accumulator values detect more circles but can create false positives.

## HSV Ranges

OpenCV uses HSV with hue in the range `0..179`, not `0..360`. Saturation and value use `0..255`.

Hue is circular, so red-like colors can appear near both `0` and `179`. The app uses a largest-gap method to find the smallest hue interval containing the selected samples. If that interval crosses zero, the exported config contains two HSV ranges that should be OR'd together.

## Known Limitations

- Exclude points only report conflicts; they do not automatically subtract or learn a complex decision boundary.
- Lighting changes and shadows can require multiple include points and careful value tolerance.
- Highly textured objects may need larger sampling patches or morphology cleanup.
- Hough circle detection is sensitive to radius limits, edge quality, and threshold settings.

## Future Improvements

- Optional exclude-mask subtraction.
- Region brushing instead of point-only sampling.
- Saved projects with source-image metadata.
- More segmentation models beyond HSV thresholding.
