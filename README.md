<p align="center">
  <img src="assets/iwam_logo.png" height="90" alt="I-WAM">
</p>

<h2 align="center">I-WAM: Data-Efficient In-Context Learning from Human Videos with Supervised Interaction Tokens</h2>

<p align="center">
  Wenzhen Li<sup>1,*</sup> · Haojian Huang<sup>2,*</sup> · Chenxu Zhang<sup>3</sup> · Xiaofang Wu<sup>4</sup> ·
  Pingrui Zhang<sup>5</sup> · Yanrui Liu<sup>6</sup> · Li Zhang<sup>7,†</sup> · Dongfu Yin<sup>8,†</sup>
</p>

<p align="center">
  <sup>1</sup>University of Macau · <sup>2</sup>The University of Hong Kong · <sup>3</sup>Imperial College London ·
  <sup>4</sup>Hunan University · <sup>5</sup>Fudan University · <sup>6</sup>Southern University of Science and Technology ·
  <sup>7</sup>The Hong Kong Polytechnic University · <sup>8</sup>Guangdong Laboratory of Artificial Intelligence and Digital Economy (SZ)
  <br>
  <sup>*</sup>Equal contribution · <sup>†</sup>Corresponding author · Project lead: Haojian Huang
</p>

<p align="center">
  <a href="https://primorlee.github.io/I-WAM/"><b>Project Page</b></a> ·
  <b>arXiv</b> (coming soon) ·
  <a href="https://huggingface.co/wenqqqq/I-WAM"><b>Weights</b></a> ·
  <a href="https://huggingface.co/datasets/wenqqqq/I-WAM"><b>Data</b></a>
</p>

<p align="center">
  <img src="assets/teaser.jpg" width="100%" alt="Overview of I-WAM">
</p>

Given a single human RGB demonstration video, **I-WAM** extracts explicitly supervised interaction tokens
(**region**, **state**, and **relation**) to condition a frozen video world action model, enabling closed-loop
robot execution in novel scenes with fixed parameters. Its main training uses only ~4.4K paired human-robot videos.
I-WAM reaches 51.7% success on seven unseen RoboTwin 2.0 tasks and 57.4% average success across ten unseen
real-robot tasks.

## Release plan

- [x] Project page
- [ ] arXiv paper
- [ ] Training and inference code
- [ ] Model weights
- [ ] Data

## Citation

```bibtex
@article{li2026iwam,
  title   = {I-WAM: Data-Efficient In-Context Learning from Human Videos
             with Supervised Interaction Tokens},
  author  = {Li, Wenzhen and Huang, Haojian and Zhang, Chenxu and Wu, Xiaofang
             and Zhang, Pingrui and Liu, Yanrui and Zhang, Li and Yin, Dongfu},
  journal = {arXiv preprint},
  year    = {2026}
}
```
