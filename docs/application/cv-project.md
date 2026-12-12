# CV project section

**Language-Conditioned Imitation Learning for Highway Driving**

Python · PyTorch · HighwayEnv · Google Colab

[GitHub](https://github.com/hana200804/highway-imitation) · [CPU demo](https://colab.research.google.com/github/hana200804/highway-imitation/blob/v1.0/notebooks/demo_colab.ipynb) · [v1.0 release](https://github.com/hana200804/highway-imitation/releases/tag/v1.0)

- Built a PyTorch imitation learning pipeline from IDM/MOBIL demonstrations with episode-level splits, train-only normalization, and future-frame leakage tests. A five-frame causal Transformer averaged 0.1332 m held-out waypoint ADE across three training seeds, compared with 0.2199 m for constant velocity.
- Compared Behavior Cloning and DAgger round 3 on 100 paired simulator scenarios per density and training seed. Across three training seeds, mean collision rates fell from 32.33% to 28.33% in normal traffic and rose from 68.33% to 78.67% in dense traffic.
- Trained a Pixel CNN on synthetic grayscale frames, ego speed, and rule-normalized instructions. In paired four-second tests on one checkpoint, it completed 32/80 maneuvers with correct instructions, 19/80 with randomized instructions, and 21/80 with empty instructions.
- Packaged v1.0 CPU inference with weights, preprocessing statistics, configuration, and a language-policy tokenizer. Tested stale-input rejection and waypoint-to-control conversion. Measured 1.982 ms p95 for the fp32 Behavior Cloning Predictor with command generation, batch size 1, and one thread on an Intel Core i5-11400H.
