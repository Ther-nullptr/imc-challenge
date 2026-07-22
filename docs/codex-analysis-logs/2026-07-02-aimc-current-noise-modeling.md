# Project Analysis Log: AIMC Current Noise Modeling

- Date: 2026-07-02
- Owner: Codex
- Scope: `src/imc_challenge`, `scripts`, `report`

## Context
- User request: Check whether the current scripts model analog IMC current-like noise.
- Initial assumptions: The framework likely has equivalent activation/readout noise and ADC models, but may not have explicit conductance/current/shot-noise equations.

## Timeline

### 14:26 Step 1 - Start Audit
- Action: Created this analysis log before inspecting implementation details.
- Evidence (files/commands/output): `date '+%Y-%m-%d %H:%M:%S %Z'` returned `2026-07-02 14:26:21 CST`.
- Observation: Need current-state evidence from code, not prior memory.
- Adjustment: None.
- Rationale: User asked whether the scripts currently support a specific modeling class.
- Next: Inspect AIMC backends, CIM simulator, QAT wrapper, CLI parameters, and report language.

### 14:27 Step 2 - Inspect AIMC Implementations
- Action: Read AIMC backend, tile MVM simulator, QAT wrapper, CLI flags, and report references.
- Evidence (files/commands/output): `src/imc_challenge/backends.py:52-122`, `src/imc_challenge/cim_simulator.py:15-97`, `src/imc_challenge/qat.py:20-73`, `scripts/run_imagenet_qat.py:36-42`, `scripts/run_llm_ppl.py:27-35`, plus `rg` over `noise_std|gain_std|offset_std|drift_std|ir_drop|current|conductance|thermal|shot`.
- Observation: The code models equivalent AIMC nonidealities: cubic response, gain/offset/drift/read-noise style Gaussian perturbation, IR-drop attenuation, ADC quantization, and bit/code faults. It does not define explicit current, conductance, cell resistance, shot noise, thermal current noise, column capacitance, or bandwidth parameters.
- Adjustment: Interpret current implementation as behavioral/equivalent noise modeling rather than explicit current-domain circuit modeling.
- Rationale: Noise is injected directly on activation tensors or partial sums using tensor absmax scaling, not from `I=G*V` or device/circuit equations.
- Next: Answer with exact scope and limitations.

## Final Summary
- What was confirmed: Current scripts include analog-equivalent noise knobs (`noise_std`, `gain_std`, `offset_std`, `drift_std`, `ir_drop`, ADC modes), but not explicit current/conductance/thermal/shot-noise modeling.
- What changed from initial plan: No code change was needed for the question; this was an implementation audit.
- Open risks or unknowns: Existing `noise_std` can approximate read/current noise at a behavioral level, but it cannot support claims about measured current noise PSD, cell conductance variation, or temperature/bandwidth-dependent noise without adding a physical model.
- Recommended next actions: If current-domain fidelity is required, add a dedicated AIMC current model with conductance mapping, column current accumulation, thermal/shot noise, ADC conversion, and calibration parameters.
