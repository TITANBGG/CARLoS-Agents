Subject: CARLoS-Agents Characterization Findings & Questions on Paper Alignment / SEMBAS Access

Dear [Advisor Name],

I have completed an initial characterization study (setup, determinism, physics/sensors, profiling, pre-trained checkpoint boundary maps, edge cases, and `sembas_api.py` inspection) on the public `AkbasLab/CARLoS-Agents` and `AkbasLab/SEMBAS-RL` repositories.

While running the characterization suite, I observed several structural differences between the public `CARLoS-Agents` code (`rlagent/carlos_gym_env.py`, `src/`) and the paper description—for example, a 12D unnormalized sensor observation (without speed or obstacle detection, max `120 ft` vs. `observation_space.high = 100`), `[0, 1]` throttle-only control (`0.008148 ft/s²` acceleration scaling), `200`-step episodes, discrete endpoint collision checks (`dt = 0.1 s` showing tunneling above `34–55 mph`), `97.89%` runtime in pure-Python raycasting, and `0%` pass rate across `1,575` dev-seed episodes on the public `300K`-step checkpoints (matching the `0.33%–6.00%` rates in the repo's `*_testing_result` logs). I have attached/summarized these observations in a short characterization report (`docs/system_characterization_report.md`).

Before moving to the next phase (reproduction / `AnchoredPPO` / `EWC` experiments), could you please clarify the following questions?

1. **Repository version vs. paper:** Is the public `AkbasLab/CARLoS-Agents` repository the exact version used in the paper? If there is a newer internal branch or environment code (including the speed dimension, 13D normalized observation, obstacle-aware sensors, and `600`-step episodes), could it be shared?
2. **Paper-specific components & baseline:** Could the `AnchoredPPO` implementation, grid evaluator, and the `2.5M`-step baseline checkpoint be shared?
3. **SEMBAS server access:** `src/sembas_api.py` is present in both repositories, while the SEMBAS server component is not. How can I obtain access to the SEMBAS server for integration testing?
4. **Compute resources:** Would I be able to use the lab's compute resources for multi-seed training and `1,050`-scenario grid evaluations?
5. **Reporting format:** How would you prefer me to report the differences and unexpected behaviors found during testing—as GitHub Issues, Pull Requests, or a written report?

Thank you very much for your time and guidance.

Best regards,  
Ali Nebi ER
