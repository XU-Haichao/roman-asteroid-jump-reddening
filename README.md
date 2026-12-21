# Jump Detection Can Redden Asteroid Colors in Roman Commissioning Images

Letter-only data products and reproduction scripts for the ApJL Letter:

> **Jump Detection Can Redden Asteroid Colors in Roman Commissioning Images**  
> Haichao Xu & Beibei Liu (Institute for Astronomy, School of Physics, Zhejiang University)

## Quick Reproduction

Tested with Python 3.13.9. From the repository root:

```bash
python3 -m pip install -r requirements.txt
python3 scripts/p2_v49_letter.py
python3 scripts/verify.py
```

- `scripts/p2_v49_letter.py` reproduces Figures 1--4 (`apjl/f1.pdf` through `apjl/f4.pdf`), regenerates the shared-read summary and single-exposure omission tables in `data/v49/`, and prints the main numerical results from the supplied measurement and simulation tables.
- `scripts/verify.py` independently verifies all 650 single-exposure omissions, reconstructs the two-band color selection and illustrative spectroscopic target selection (71 securely matched asteroids; 62 vs. 4) from individual epochs, and checks the shared-read, read-averaging, co-exposed stationary-source, and pointing-jitter statistics.
- Verify file integrity before running with:

```bash
shasum -a 256 -c SHA256SUMS.txt
```

## Public Roman Observations

All underlying Level-1 (`_uncal.asdf`) and Level-2 (`_cal.asdf`) observations are publicly archived at [MAST](https://mast.stsci.edu/) under Nancy Grace Roman Space Telescope commissioning programs **1020** and **1083**, processed with `romancal` 1.2.0, `stcal` 1.21.0, and calibration context `roman_0104.pmap`. See `data/v49/DATA_DICTIONARY.md` for a complete file inventory.

## License

Code is licensed under the MIT License and measurement tables are released under CC-BY-4.0 (see `LICENSE`).
