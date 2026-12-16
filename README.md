# Diff-6S

**A differentiable GPU implementation of the 6S radiative transfer model.**

Diff-6S is a one-to-one differentiable reimplementation of the main state-dependent radiative transfer calculations of the Second Simulation of a Satellite Signal in the Solar Spectrum (6S) model. Discrete-ordinates multiple scattering, gas absorption, and aerosol scattering are reformulated as batched PyTorch tensor operations across pixels and spectral bands — no look-up tables and no separately trained surrogate networks — so that gradients of radiative closure residuals can be backpropagated through the physical forward model into a retrieval network.

Diff-6S provides the training-time radiative closure constraint for **MT-RCNet**, a multi-temporal learning-based retrieval of aerosol optical depth from Himawari-8/AHI geostationary observations (the associated manuscript is under review).

## Features

- One-to-one reimplementation of the 6S core modules (multiple scattering, transmittance, gas absorption, aerosol components, atmospheric profile)
- Fully differentiable: top-of-atmosphere reflectance is differentiable with respect to the aerosol and surface state
- GPU batched: six solar-reflective bands processed in parallel
- Verified against the original 6S model through Py6S

## Release plan

This repository currently hosts the project description only. The **complete code release** — the full Diff-6S source code, the MT-RCNet model configurations, the data-partition indices, and all evaluation scripts — **will be published in this repository upon acceptance of the associated manuscript**, as stated in the manuscript's data availability statement.

## License

The code will be released under the MIT License.
