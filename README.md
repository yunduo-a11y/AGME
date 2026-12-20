
## Comparison between FPN and CE-FPN

<p align="center">
  <img src="./doc/fpn.png" width="45%" alt="Traditional FPN">
  <img src="./doc/ce-fpn.png" width="45%" alt="Proposed CE-FPN">
</p>

<p align="center">
  <b>(a) Traditional FPN</b>
  &emsp;&emsp;&emsp;&emsp;
  <b>(b) Proposed CE-FPN</b>
</p>

Traditional FPN integrates hierarchical semantic and spatial information through progressive feature fusion and lateral connections. However, its interactions primarily occur between adjacent feature levels, limiting explicit modeling of global cross-scale dependencies.

In contrast, CE-FPN introduces a global cross-scale interaction mechanism based on linear attention. By jointly modeling features from different scales, CE-FPN establishes dependencies between multi-scale spatial structures, thereby enhancing geographic discriminability and robustness to scale variations.
