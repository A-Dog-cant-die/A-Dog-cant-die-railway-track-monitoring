# Reproduce this no-label branch

Use the original isolated Python environment, NumPy/pandas/SciPy/h5py, and the exact v11 source/dependency tree. All paths are CLI inputs.

1. Run `src/qualification_delta.py --project-root PROJECT --prior-root V11 --output-root OUTPUT`. This refreshes small source anchors, not the raw-library payloads. Official metadata retrieval requires internet; PDF parsing uses the separate `.pdfdeps` pypdf6.1.3.
2. Run `src/regional_stress.py --project-root PROJECT --prior-root V11 --output-root OUTPUT/regional_stress`. Existing record caches are reused only after protocol, code and source SHA verification. This reads only36 frozen sources, performs no model fit, reads no new target labels, and never computes AP.
3. Run `src/finalize_generalization.py` with the same three root arguments. It reloads every saved matrix and frozen model, checks144 scores within1e-12, and rechecks input SHA.

The old Rail-VIVID results are reused references, not a new test. Confirmation remains `confirmation_inputs_missing`. The local stress cache is included; raw waveforms and public large datasets are not.
