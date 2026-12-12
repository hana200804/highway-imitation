# CV project section

**Language-Conditioned Imitation Learning for Highway Driving**

Python · PyTorch · HighwayEnv · Google Colab

[GitHub](https://github.com/hana200804/highway-imitation) · [CPU demo](https://colab.research.google.com/github/hana200804/highway-imitation/blob/v1.0/notebooks/demo_colab.ipynb) · [v1.0 release](https://github.com/hana200804/highway-imitation/releases/tag/v1.0)

- Built an imitation learning pipeline from IDM/MOBIL demonstrations with episode-level data splits, training-only normalization, and tests for future-frame leakage. Achieved 0.1332 m held-out waypoint ADE with a five-frame causal Transformer versus 0.2199 m for a constant-velocity baseline.
- Evaluated Behavior Cloning and DAgger on paired simulator scenarios. After three DAgger rounds, mean collisions fell from 32.33% to 28.33% in normal traffic and rose from 68.33% to 78.67% in dense traffic across three training seeds.
- Trained a Pixel CNN on synthetic grayscale frames, ego speed, and rule-normalized instructions. In a paired evaluation of one checkpoint, the policy completed 32/80 maneuvers with correct instructions, 19/80 with randomized instructions, and 21/80 with empty instructions.
- Packaged v1.0 CPU inference with weights, preprocessing statistics, configuration, and a tokenizer for the language policy. Tested stale-input rejection and waypoint-to-control conversion. The fp32 BC Predictor measured 1.982 ms p95 with command generation, batch size 1, and one CPU thread on an Intel Core i5-11400H.
