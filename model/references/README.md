# Genuine reference images

Put clear, front-facing images of known genuine notes here, one file per denomination/design, for example:

```text
100_front.jpg
500_front.jpg
```

The local API compares an uploaded image with these references using ORB feature matching. Use images taken under similar lighting and framing, then calibrate the decision threshold using labelled genuine and counterfeit validation images. Do not use downloaded or unknown-origin images as a reference.
