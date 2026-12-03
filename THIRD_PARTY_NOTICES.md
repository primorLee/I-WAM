# Third-party notices

This repository adapts small parts of the following projects and uses others at runtime. Upstream attribution headers are kept in the adapted files.

## VACE (Apache License 2.0)

`scripts/wan5b_vace_control.py` follows the copied-block control design with zero-initialised input/output projections of Alibaba VACE:
<https://github.com/ali-vilab/VACE/blob/main/vace/models/wan/modules/model.py>

The file is a local re-implementation on the Wan2.2-TI2V-5B transformer from Diffusers. No VACE weights are included. VACE is distributed under the Apache License 2.0: <https://www.apache.org/licenses/LICENSE-2.0>.

## HOST (MIT License)

`scripts/host_demo_window.py` adapts the window-centering logic of `_frame_to_window_center_impl` from HOST, pinned source:
<https://github.com/CGuangyan-BIT/HOST/blob/9f3bba57792aa5053ac600b1b7a4625f96ea6662/policy_training/eval/real_openloop/self_grounded_predictor_eval.py>

`aligner/offline_progress_aligner/vendor/host_smooth_dtw.py` is HOST's SmoothDTW implementation, unmodified, used only by the aligner's training objective (inference uses the aligner's own hard DTW). Pinned source:
<https://github.com/CGuangyan-BIT/HOST/blob/9f3bba57792aa5053ac600b1b7a4625f96ea6662/alignment/tcc/smooth_dtw.py>. Its file header credits D2TW (Hadji et al., 2021) and the original TensorFlow reference; that header is kept. The license text is also next to it, in `aligner/offline_progress_aligner/vendor/HOST-MIT.txt`.

License source: <https://github.com/CGuangyan-BIT/HOST/blob/9f3bba57792aa5053ac600b1b7a4625f96ea6662/policy_training/LICENSE>. The license text is reproduced verbatim below and in [licenses/HOST-MIT.txt](licenses/HOST-MIT.txt):

```text
MIT License

Copyright (c) 2026 The FastWAM Authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

Except for third-party code and files that retain their original license
headers, this repository is released under the MIT License.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Wan2.2 (Apache License 2.0)

The frozen video world model is Wan2.2-TI2V-5B (<https://github.com/Wan-Video/Wan2.2>). Its weights and its `wan` source package (native VAE and T5 text encoder) are loaded at runtime from user-provided locations and are not redistributed here. `configs/wan5b_diffusers_transformer.json` is the Diffusers model configuration of that transformer. Wan2.2 is distributed under the Apache License 2.0.

## Diffusers (Apache License 2.0)

`WanTransformer3DModel`, its blocks and `convert_wan_transformer_to_diffusers` from Hugging Face Diffusers (<https://github.com/huggingface/diffusers>) are used as a library dependency (`scripts/wan5b_native_weights.py`, `scripts/wan5b_vace_control.py`). No Diffusers source is copied into this repository.

## DiffSynth-Studio (Apache License 2.0)

The flow-matching noise scheduler (`FlowMatchScheduler`) is loaded at runtime from a file the user provides (`IWAM_FLOW_MATCH`, taken from `diffsynth/schedulers/flow_match.py` of <https://github.com/modelscope/DiffSynth-Studio>). No DiffSynth-Studio code is included or derived in this repository.

## Other runtime components (not redistributed)

- RelateAnything (`relsgg`), for frozen 512-D relation features: obtain it and its checkpoint from the upstream project and follow its license.
- SAM2 (Apache License 2.0), only for optional actor-mask recovery.
- Datasets (H&R / Human2Robot, RH20T) are not included; obtain them from their publishers under their terms.
  The aligner weights in `aligner/weights/` were trained on H&R and RH20T, including RH20T-NC scenes; RH20T's
  publisher does not allow commercial use of that subset or of models trained on it, so these weights are released
  under CC BY-NC 4.0 (`aligner/weights/LICENSE.md`). See also `aligner/THIRD_PARTY_NOTICES.md`.
