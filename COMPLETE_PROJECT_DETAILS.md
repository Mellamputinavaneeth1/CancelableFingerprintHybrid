# CancelableFingerprintHybrid — Complete Technical Architecture, Technologies, Methods & Pipeline Guide

**Release Version:** `v2.5-Research-Release`  
**Repository:** [Mellamputinavaneeth1/CancelableFingerprintHybrid](https://github.com/Mellamputinavaneeth1/CancelableFingerprintHybrid)  
**Compliance & Evaluation Frameworks:** ISO/IEC 19795-1:2021, ISO/IEC 24745:2022, ISO/IEC 30136:2018, RFC 8439, RFC 5869  
**Automated Verification Status:** 231/231 `pytest` tests passing (29 test files) | 7/7 Master Reproduction Gates passing  

---

## Table of Contents

1. [Executive Summary & Dual Architectural Generations](#1-executive-summary--dual-architectural-generations)
2. [Complete Technology Stack & Dependencies](#2-complete-technology-stack--dependencies)
3. [Repository Architecture & Modular Service Design](#3-repository-architecture--modular-service-design)
4. [End-to-End Biometric Processing Pipelines](#4-end-to-end-biometric-processing-pipelines)
5. [Detailed Algorithms & Mathematical Formulations](#5-detailed-algorithms--mathematical-formulations)
   - [5.1 Capture Ingestion & ROI Segmentation](#51-capture-ingestion--roi-segmentation)
   - [5.2 Ridge Enhancement & Contextual Gabor Filtering](#52-ridge-enhancement--contextual-gabor-filtering)
   - [5.3 Minutiae Extraction: Classical vs. Deep ONNX (`MinutiaeNetV1`)](#53-minutiae-extraction-classical-vs-deep-onnx-minutiaenetv1)
   - [5.4 Generation 1 Feature Space: 9-D / 12-D Canonical Delaunay Descriptors](#54-generation-1-feature-space-9-d--12-d-canonical-delaunay-descriptors)
   - [5.5 Generation 2 Unary Tier: 256-D MCC, Dual Flip & Symmetrized ZCA](#55-generation-2-unary-tier-256-d-mcc-dual-flip--symmetrized-zca)
   - [5.6 Key Derivation, Counter-Mode PRF & Dual Orthonormal QR Projection](#56-key-derivation-counter-mode-prf--dual-orthonormal-qr-projection)
   - [5.7 Generation 2 Pairwise Tier: 7-D SE(2) Tensor & 128-bit Cosine-Phase RFF](#57-generation-2-pairwise-tier-7-d-se2-tensor--128-bit-cosine-phase-rff)
   - [5.8 Biometric Matching Engines](#58-biometric-matching-engines)
6. [Cryptographic Storage, Wire Framing & Trust Boundaries](#6-cryptographic-storage-wire-framing--trust-boundaries)
7. [Security, Privacy & Adversarial Attack Evaluation Methods](#7-security-privacy--adversarial-attack-evaluation-methods)
8. [Evaluation Protocols, Datasets & Empirical Benchmarks](#8-evaluation-protocols-datasets--empirical-benchmarks)
9. [How to Run, Test & Reproduce Everything](#9-how-to-run-test--reproduce-everything)

---

## 1. Executive Summary & Dual Architectural Generations

**CancelableFingerprintHybrid** is an end-to-end, research-validated, production-structured **cancelable fingerprint biometric recognition and template protection framework**. It transforms transient friction-ridge minutiae into revocable, non-invertible, unlinkable, and cryptographically authenticated credentials while guaranteeing **zero plaintext biometric template persistence** on disk or over the wire.

The codebase preserves and unifies **two architectural generations**:

| Dimension | Generation 1: Legacy Baseline (`feature_mode="delaunay"`, `v2.2-Hardened`) | Generation 2: Modern Primary (`feature_mode="mcc_spectral"`, `v2.5-Spectral`) |
|---|---|---|
| **Segmentation & Enhancement** | Block-wise variance ROI + CLAHE + block-wise orientation tensor | Adaptive variance & Sobel gradient energy + interior hole fill + continuous orientation + Hong-Wan-Jain 2D Gabor filter bank |
| **Minutiae Extractor** | Classical Zhang-Suen thinning + Crossing Number (or optional deep) | Dual engine: Classical (adaptive binarization + pore fill + spur pruning) OR Deep CPU CNN (`MinutiaeNetV1` ONNX) |
| **Local Representation** | Delaunay triangulation (`scipy.spatial.Delaunay`) $\to$ **9-D pure geometric** (or 12-D legacy ablation) cyclic canonical triangle descriptors | **256-D Minutia Cylinder-Code (MCC)** ($8 \times 8 \times 4$ grid) + $180^\circ$ axial dual descriptors + Set-B flip-symmetrized ZCA whitening + $L_2$ norm |
| **Keyed Projection** | **$32 \times 9$ column-orthonormal QR** ($W^\top W = I_9$) + 1-bit sign quantization | **$192 \times 256$ row-orthonormal QR** ($W W^\top = I_{192}$, 64-D orthogonal nullspace) + 1-bit sign quantization |
| **Higher-Order Structure** | Optional unkeyed 2-bit-packed Delaunay intersection matrix $A \in \{0,1,2,3\}^{N\times N}$ | **Keyed 128-bit RFF edge tokens** encoding 7-D SE(2)-invariant pairwise geometry (dense $N \times N$ or sparse `top_k=20`) |
| **Matcher Core** | Exact Augmented Hungarian bipartite assignment (`linear_sum_assignment` with $\tau/2$ slack) | **Deformable SE(2) Spectral Graph Consensus** (mutual top-$k$, LSS weighting, 18 power iterations, greedy 1-to-1 clique pruning) |
| **Wire Credential Size** | **944 Bytes** exact at $N=144$ ($64\,\text{B}$ header + $864\,\text{B}$ payload + $16\,\text{B}$ Poly1305 tag) | Dense: $58.4\,\text{KB}$ (Classical) / $85.2\,\text{KB}$ (Deep); **Compact Sparse (`HAS_SPARSE_EDGES`)**: **$22.6\,\text{KB}$** / **$28.4\,\text{KB}$** |
| **FVC2002 `DB1_A` Accuracy** | EER = **41.20%** (Primary) / **41.13%** (Independent), AUC = **0.6249** | Classical: EER = **5.18%** / **5.16%**, AUC = **0.9783**<br>Deep ONNX: EER = **5.07%** / **5.00%**, AUC = **0.9799** |

---

## 2. Complete Technology Stack & Dependencies

### 2.1 Core Runtime & Scientific Computing Stack
Verified baseline environment (`Gate 1`):
- **Language / Runtime:** Python `3.11.9` (Windows 10 AMD64, 16-core host)
- **NumPy (`2.4.6`, `requirements.txt: numpy>=1.24.0`):** Vectorized linear algebra, QR orthogonalization (`np.linalg.qr`), tensor contractions (`np.einsum`), bitwise template packing (`np.packbits`), hardware-accelerated XOR + population count (`np.bitwise_xor`, `np.bitwise_count`), ZCA whitening matrices, and pure-NumPy CNN forward/backward training (`sliding_window_view`).
- **SciPy (`1.17.1`, `requirements.txt: scipy>=1.10.0`):**
  - `scipy.spatial.Delaunay` — Delaunay triangulation over minutiae coordinates.
  - `scipy.optimize.linear_sum_assignment` — $O((N_q + N_e)^3)$ Kuhn-Munkres Hungarian bipartite solver.
  - `scipy.optimize.linprog` & `scipy.optimize.milp` (HiGHS solver) — Chebyshev center LP & Mixed-Integer Linear Programming pre-image inversion audits.
  - `scipy.optimize.minimize` (L-BFGS-B / SLSQP) — Non-convex Scenario-III coordinate recovery solver against RFF edge tokens.
  - `scipy.stats.gaussian_kde` & `scipy.stats.beta` — Silverman boundary-reflected KDE for unlinkability ($D_{\text{sys}}$) and exact Clopper-Pearson binomial confidence intervals.
- **OpenCV (`5.0.0`, `requirements.txt: opencv-python>=4.8.0`):**
  - Image I/O, grayscale conversion, intensity min-max normalization, CLAHE (`cv2.createCLAHE`), Gaussian blur, Sobel derivatives (`cv2.Sobel`), box filtering (`cv2.boxFilter`), affine patch warping (`cv2.warpAffine`), morphological structuring elements (`cv2.morphologyEx`), 2D convolution (`cv2.filter2D`) for Zhang-Suen thinning LUTs, `cv2.connectedComponentsWithStats`, `cv2.distanceTransform`, `cv2.dilate` (NMS), and optional OpenCL Transparent API GPU detection (`cv2.ocl`).

### 2.2 Deep Learning Inference & Zero-Dependency ONNX Export
- **ONNX Runtime (`onnxruntime`):** Lightweight CPU inference (`CPUExecutionProvider`, `ORT_ENABLE_ALL`, `intra_op_num_threads=2`) for `models/minutiae_net_v1.onnx` ($64,234\,\text{B}$). Gracefully falls back to contextual Gabor + classical extraction if `onnxruntime` or the model file is unavailable.
- **Google Protobuf (`google.protobuf`) Custom ONNX IR v8 Exporter (`src/minutiae/onnx_exporter.py`):** Serializes pure-NumPy U-Net parameters directly into standard **ONNX IR v8 / Opset 13** `ModelProto` binary files without requiring PyTorch, TensorFlow, or the `onnx` Python package.

### 2.3 Cryptography, Key Derivation & Security Isolation (Zero External Crypto Libraries)
All cryptographic primitives are implemented using Python standard library modules (`hashlib`, `hmac`, `secrets`, `struct`, `zlib`, `os`, `inspect`) with zero third-party crypto dependencies:
- **RFC 8439 ChaCha20-Poly1305 AEAD (`src/services/crypto_aead.py`):** 256-bit key, 96-bit nonce, 20-round ChaCha20 stream cipher + Poly1305 MAC over prime $p = 2^{130} - 5$ with Associated Authenticated Data (AAD) and constant-time tag verification (`hmac.compare_digest`).
- **RFC 5869 HKDF-SHA256 (`src/protection/kdf.py`):** Two-stage `HKDF-Extract` / `HKDF-Expand` deriving domain-separated keys per `subject_id`, `app_id`, `salt`, `purpose`, and `epoch`.
- **HMAC-SHA256 Counter-Mode PRF + Box-Muller (`src/protection/projection.py`):** Deterministic cryptographic Gaussian sampler mapping open-interval uniform draws $u = (v + 0.5) / 2^{32} \in (0, 1)$ via Box-Muller into standard normal matrices without $\log(0)$ singularities.
- **OS CSPRNG (`secrets.token_bytes`, `os.urandom`):** Cryptographically strong 256-bit master secrets and 96-bit nonces.
- **Runtime Trust-Boundary Guard (`src/services/key_service.py`):** Uses Python `inspect.currentframe()` call-stack inspection inside `__getattribute__` to block external object access to `_master_secret` (`MasterSecretAccessViolation`).

### 2.4 Persistence, Serialization, Config & Quality Assurance
- **SQLite 3 (`sqlite3` standard library, `src/services/sqlite_repository.py`):** Embedded ACID credential database configured with `PRAGMA journal_mode = WAL`, indexed `credentials`, `revocations`, and `seen_nonces` tables, and `threading.RLock()` synchronization.
- **Custom Binary Framing (`src/services/credential_serializer.py`):** Little-endian 64-byte header (`struct.pack("<4sHHBB2s16s16sI12sI")`), magic bytes `b"CFPB"`, `zlib.crc32` header checksum, flag bitfields for dense/sparse edge payloads, bit-packed descriptors, `float16` quality weights, and 16-byte Poly1305 authentication tag.
- **Configuration (`pyyaml>=6.0`):** Declarative YAML specs in `configs/dataset_config.yaml`, `configs/feature_config.yaml`, and `configs/protection_config.yaml`.
- **Testing, Validation & Plotting (`pytest` 9.2.0, `matplotlib>=3.7.0`):** 231 automated tests across 29 test files (`tests/test_*.py`) plus a 7-Gate master reproduction harness (`experiments/reproduce_all_gates.py`).

---

## 3. Repository Architecture & Modular Service Design

The system exposes two clean architectural entrypoints sharing common mathematical cores:
1. **Research & Experimentation Pipeline (`src/pipeline.py` — `CancelableFingerprintPipeline`):** Direct batch API for benchmarking both `delaunay` and `mcc_spectral` modes across datasets and ablations.
2. **Modular Production Orchestrator (`src/services/orchestrator.py` — `ProductionBiometricService`):** Service-oriented architecture composed of **14+ decoupled services** communicating strictly via typed dataclasses (`src/services/types.py`) and standardized integer error codes (`BiometricErrorCode` 1000–7000 series).

```mermaid
flowchart TB
    Client["Client / Demo / API Caller"] --> Orch["ProductionBiometricService<br/>(src/services/orchestrator.py)"]

    subgraph Ingestion_and_Features["Feature Extraction Tier"]
        CA["CaptureAdapter<br/>(Image/Bytes validation, DPI)"]
        PP["Preprocessor<br/>(ROI Segmentation, CLAHE, Gabor)"]
        ME["MinutiaeExtractor<br/>(Classical LUT / MinutiaeNetV1 ONNX)"]
        TB["TriangleBuilder (Delaunay/kNN)<br/>& DescriptorBuilder (9-D/12-D)"]
        MCCB["MCCDescriptorBuilder<br/>(256-D MCC, Dual Flip, Set-B ZCA)"]
        SR["ScalerRegistry<br/>(Empirical 9-D & Set-B 256-D + ZCA)"]
    end

    subgraph Security_and_Crypto["Cryptographic & Key Boundary Tier"]
        KS["KeyService (KMS/HSM Boundary)<br/>(HKDF-SHA256, Epoch Rotation)"]
        PE["ProjectionEngine<br/>(QR W cache, RFF W_rff/b_rff, Quantizer)"]
        NM["NonceManager<br/>(Monotonic Counter / Bounded CSPRNG)"]
        AEAD["ChaCha20-Poly1305 AEAD<br/>(RFC 8439 Pure-Python)"]
    end

    subgraph Matching_and_Persistence["Matching, Storage & Governance Tier"]
        CS["CredentialSerializer<br/>(64B Header + Dense/Sparse Wire Framing)"]
        CR["CredentialRepository & SQLite<br/>(WAL Mode, CRL Revocation, Seen Nonces)"]
        MT["Matcher<br/>(Augmented Hungarian, Greedy, Spectral Graph)"]
        TR["ThresholdRegistry<br/>(EER, 1% FAR, 0.1% FAR Operating Points)"]
        AL["AuditLogger<br/>(SHA-256 Pseudonyms & Hash Chain)"]
    end

    Orch --> CA --> PP --> ME
    ME --> TB --> SR
    ME --> MCCB --> SR
    Orch --> KS --> PE
    Orch --> NM --> CS
    AEAD --> CS
    CS --> CR
    Orch --> MT --> TR
    Orch --> AL
```

### Complete Module Map (`src/` and Supporting Directories)

| Path | Role & Key Symbols |
|---|---|
| `src/pipeline.py` | `CancelableFingerprintPipeline`, `init_gpu_acceleration` (end-to-end research wrapper for `delaunay` & `mcc_spectral`, `classical` & `deep`) |
| `src/preprocessing/` | `segmenter.py` (`segment_fingerprint`: `"variance"` & `"adaptive"`), `enhancer.py` (`estimate_orientation_field`, `enhance_fingerprint`), `gabor.py` (`GaborFilterBank`, `estimate_ridge_frequency`) |
| `src/minutiae/` | `extractor.py` (`Minutia`, `zhang_suen_thin`, `_fill_small_pores`, `_prune_skeleton_spurs`, `extract_minutiae`), `quality.py` (`calculate_minutia_quality`), `onnx_detector.py` (`ONNXMinutiaeDetector`), `onnx_exporter.py` (`ONNXGraphBuilder`) |
| `src/graph/` | `delaunay.py` (`build_delaunay_triangles`, `build_knn_graphs`, `is_valid_triangle`), `descriptors.py` (9-D/12-D/8-D/6-D/5-D canonical & cyclic descriptors), `hybrid_graph.py` |
| `src/descriptors/` | `mcc.py` (`MinutiaeCylinderCode`, `flip_mcc_dual` 256-D 3D spatial-directional cylinders) |
| `src/protection/` | `kdf.py` (`generate_master_secret`, `validate_master_secret`, `hkdf_extract`, `hkdf_expand`, `derive_application_key`), `projection.py` (`crypto_gaussian_matrix`, `derive_orthonormal_matrix`, `project_descriptors`), `quantizer.py` (`quantize_descriptors`), `bloom.py`, `inversion_defense.py` |
| `src/matching/` | `augmented_cost.py` (`build_augmented_cost`), `bipartite_matcher.py` (`compute_pairwise_hamming_distance`, `match_protected_templates`, `match_protected_greedy`, `match_unprotected_descriptors`), `graph_consensus.py` (`compute_triangle_adjacency`, `pack_adjacency_matrix`, `match_protected_with_graph_consensus`), `spectral_consensus.py` (`SpectralGraphMatcher`, `derive_rff_edge_params`, `encode_edge_rff`, `encode_sparse_edge_rff`, `edge_rff_compatibility`), `bloom_screening.py` (`screen_candidates_bloom`) |
| `src/security/` | `unlinkability.py` (`compute_system_unlinkability`), `inversion_attack.py` (`solve_linear_feasibility_inversion`, `evaluate_joint_rff_mcc_inversion`), `leakage_analysis.py` (`solve_milp_feasibility_inversion`) |
| `src/revocation/` | `registry.py` (`TemplateRegistry` 4-step lifecycle) |
| `src/evaluation/` | `metrics.py` (`compute_roc_metrics`, `clopper_pearson_ci`), `independent_evaluator.py` (`independent_confusion_matrix`, `independent_roc_curve`, `compute_independent_metrics`), `protocols.py` |
| `src/services/` | `types.py`, `capture_adapter.py`, `preprocessor.py`, `minutiae_extractor.py`, `triangle_builder.py`, `descriptor_builder.py`, `mcc_builder.py`, `mcc_calibrated_stats.py`, `mcc_zca_setb.npz`, `scaler_registry.py`, `key_service.py`, `projection_engine.py`, `nonce_manager.py`, `crypto_aead.py`, `credential_serializer.py`, `credential_repository.py`, `sqlite_repository.py`, `matcher.py`, `threshold_registry.py`, `audit_logger.py`, `orchestrator.py` |
| `models/` | `minutiae_net_v1.onnx` ($64.2\,\text{KB}$ CPU ONNX detector trained strictly on Set B + synthetic data) |
| `scripts/` | `train_minutiae_onnx.py`, `calibrate_mcc_setb.py`, `generate_artifact_manifest.py`, `package_v2_2_release.py` |
| `configs/` | `dataset_config.yaml`, `feature_config.yaml`, `protection_config.yaml` |
| `experiments/` | `reproduce_all_gates.py`, `evaluate_fvc2002.py`, `evaluate_socofing.py`, `socofing_full/`, benchmark scripts, `results/` (raw `.npy` score arrays & manifests) |
| `demo/` | `app.py` (synthetic multi-impression CLI demo), `production_demo.py` (7-step real-sensor service demo on `FVC2002 DB1_B`) |
| `tests/` | 29 test files totaling **231 unit, security, invariant, concurrency, and integration tests** |

---

## 4. End-to-End Biometric Processing Pipelines

### 4.1 Generation 2 Primary Pipeline (`mcc_spectral`) — Enrollment, Verification & Reissuance

```mermaid
flowchart LR
    subgraph Enroll["Enrollment Phase (Zero-Plaintext Output)"]
        E1["Raw Fingerprint Image<br/>(500 / 569 DPI)"] --> E2["Adaptive ROI Segmentation<br/>(Var + Sobel Grad + Hole Fill)"]
        E2 --> E3["Enhancement & Gabor Bank<br/>(CLAHE + Continuous Ori + Freq)"]
        E3 --> E4["Minutiae Detection<br/>(Classical LUT OR MinutiaeNetV1 ONNX)"]
        E4 --> E5["256-D MCC Cylinders<br/>(R=70px, 8x8x4, tanh)"]
        E5 --> E6["Set-B Symmetrized Z-Score<br/>& ZCA Whitening + L2 Norm"]
        E6 --> E7["Keyed 192x256 QR Projection<br/>+ Sign Quantization -> B in {0,1}^(Nx192)"]
        E4 --> E8["7-D SE(2) Pairwise Edges<br/>-> Keyed 128-bit RFF -> E<br/>(Dense NxN or Sparse top_k=20)"]
        E7 --> E9["64B CFPB Framing +<br/>ChaCha20-Poly1305 AEAD<br/>-> SQLite Persistence"]
        E8 --> E9
    end
```

```mermaid
flowchart LR
    subgraph Verify["Verification Phase (Dual-Orientation Spectral Consensus)"]
        V0["Stored AEAD Credential"] --> V1["CRC32 Check + ChaCha20-Poly1305 Decrypt<br/>-> Enrolled (B_e, w_e, E_e, mask_e)"]
        V2["Live Query Image"] --> V3["Same Preprocess + Minutiae +<br/>256-D Standardized MCC (q & q_dual)"]
        V3 --> V4["Re-derive W (192x256) & (W_rff, b_rff)<br/>from enrolled salt + app_id + subject_id"]
        V4 --> V5["Quantize Forward B_q & Dual B_q_pi<br/>Encode Query RFF Edge Tokens E_q"]
        V5 --> V6["Unary Distance:<br/>D_ij = min(Ham(B_q, B_e), Ham(B_q_pi, B_e))"]
        V1 --> V6
        V6 --> V7["SpectralGraphMatcher:<br/>Mutual Top-6, LSS, 18 Power Iters,<br/>1-to-1 Clique Pruning"]
        V5 --> V7
        V7 --> V8["Threshold Check (ThresholdRegistry)<br/>-> ACCEPT / REJECT + Hash-Chain Audit"]
    end
```

### 4.2 Lifecycle Workflows
1. **Enrollment (`ProductionBiometricService.enroll`):** Generates a UUID `credential_id`, normalizes `salt` to 16 canonical ASCII chars, extracts transient features, derives keyed unary bitstrings and (in `mcc_spectral`) RFF edge tokens, obtains a 32-byte `storage_key` via `KeyService`, frames & AEAD-encrypts the payload with `CredentialSerializer`, stores the binary envelope in `CredentialRepository` / `SQLiteCredentialRepository`, and logs a pseudonymized event to `AuditLogger`. **No continuous minutiae `(x, y, theta)` or raw image survives enrollment.**
2. **Verification (`ProductionBiometricService.verify`):** Fetches active raw bytes (blocking immediately with `RevokedCredentialError` if revoked), peeks the 16-byte public salt from header bytes `28..44`, re-derives the storage key and decrypts/verifies the 16-byte Poly1305 MAC, projects the live query under the enrolled salt/app/subject context (including `descriptors_dual` for $180^\circ$ modulo-$\pi$ axial resolution), runs the matcher, and checks `score >= threshold`.
3. **Revocation & Option-A Fresh Reissuance (`revoke`, `reissue_from_fresh_capture`):** Marks the subject/template `REVOKED` in the `revocations` table and `TemplateRegistry`, blocking 100% of subsequent attempts against the old credential ID (`CREDENTIAL_REVOKED: 3001`), then enrolls a fresh biometric capture under a new salt/epoch, producing an unlinkable credential.

---

## 5. Detailed Algorithms & Mathematical Formulations

### 5.1 Capture Ingestion & ROI Segmentation
- **Ingestion (`src/services/capture_adapter.py`):** Validates image arrays/bytes/paths, enforces minimum spatial dimensions (`>= 100×100`), converts multi-channel captures to 8-bit grayscale, rejects `NaN`/`Inf`, and attaches physical resolution metadata (`500.0 DPI` default; `569.0 DPI` for `DB2_A`/`DB2_B`).
- **Segmentation (`src/preprocessing/segmenter.py`):**
  - **Legacy `"variance"` mode:** Evaluates $16 \times 16$ block pixel variance ($\sigma^2 \ge 120.0$), followed by morphological closing/opening ($5 \times 5$ ellipse).
  - **Modern `"adaptive"` mode:** Computes local box-filtered variance `var_map` and Sobel gradient magnitude energy `grad_energy` normalized against the 90th-percentile reference contrast:
    $$\tau_{\text{var}} = \max\big(40.0,\, \min(120.0,\, 0.12 \cdot P_{90}(\sigma^2))\big), \qquad \tau_{\text{grad}} = \max\big(6.0,\, 0.15 \cdot P_{90}(\|\nabla I\|)\big)$$
    Foreground pixels satisfy $(\text{var} \ge \tau_{\text{var}}) \land (\text{grad} \ge \tau_{\text{grad}})$, refined via $(17\times 17)$ morphological close, $(9\times 9)$ open, largest connected-component isolation, and interior hole filling.

### 5.2 Ridge Enhancement & Contextual Gabor Filtering
Implemented in `src/preprocessing/enhancer.py` and `src/preprocessing/gabor.py`:
1. **Intensity Normalization & CLAHE:** Linear min-max stretch to $[0, 255]$, Contrast-Limited Adaptive Histogram Equalization (`clipLimit=3.0`, `tileGridSize=(8,8)`), and $3 \times 3$ Gaussian smoothing.
2. **Double-Angle Ridge Orientation Tensor:** From Sobel gradients $(G_x, G_y)$, forms the doubled-angle field $\Phi_x = G_x^2 - G_y^2$, $\Phi_y = 2 G_x G_y$ (either block-summed in legacy mode or continuously Gaussian-smoothed in modern mode), yielding axial ridge tangent angle $\theta \in [0, \pi)$ and local coherence $\operatorname{Coh} \in [0, 1]$:
   $$\theta = \left(\frac{1}{2}\operatorname{atan2}(\bar{\Phi}_y, \bar{\Phi}_x) + \frac{\pi}{2}\right) \bmod \pi, \qquad \operatorname{Coh} = \frac{\sqrt{\bar{\Phi}_x^2 + \bar{\Phi}_y^2}}{\overline{G_x^2 + G_y^2} + \epsilon}$$
3. **Hong-Wan-Jain (1998) Contextual 2D Gabor Filter Bank (`use_gabor=True`):**
   - Local ridge frequency $f(x, y) \in [1/20, 1/4]\,\text{cycles/px}$ is estimated via `cv2.warpAffine` patch alignment along ridge normals and 1D peak-spacing projection profiles (`default_freq=0.11`).
   - Applies orientation- and frequency-tuned Gabor bandpass kernels:
     $$h(x, y; \theta, f) = \exp\!\left(-\frac{1}{2}\left(\frac{x_\theta^2}{\sigma_x^2} + \frac{y_\theta^2}{\sigma_y^2}\right)\right)\cos(2\pi f y_\theta)$$
     where $x_\theta = x\cos\theta + y\sin\theta$ and $y_\theta = -x\sin\theta + y\cos\theta$.

### 5.3 Minutiae Extraction: Classical vs. Deep ONNX (`MinutiaeNetV1`)
Both extractors output standardized `Minutia(x, y, theta, type, quality)` objects with axial orientation $\theta \in [0, \pi)$:

1. **Classical Crossing-Number Extractor (`src/minutiae/extractor.py`):**
   - Adaptive binarization + `_fill_small_pores` (removes speckles $<20\,\text{px}$, fills sweat pores $\le 16\,\text{px}$).
   - **Homotopy-Preserving Zhang-Suen Thinning (`zhang_suen_thin`):** Uses precomputed 256-entry lookup tables (`_ZS_LUT1`, `_ZS_LUT2`) evaluated via $3\times 3$ bit-weighted convolution (`cv2.filter2D`), plus checkerboard-safe L-corner redundancy cleanup (`_ZS_LUT_CORNER`) running in $<10\,\text{ms/image}$.
   - **Artifact Pruning (`_prune_skeleton_spurs`):** Strips short disconnected ridge islands ($<12\,\text{px}$) and branch spurs ($\le 8\,\text{px}$) terminating at bifurcations.
   - **Rutovitz Crossing Number (CN):** $CN(p) = \frac{1}{2}\sum_{k=1}^{8} |P_{k+1} - P_k|$ where $CN=1 \implies \text{Ridge Ending}$, $CN=3 \implies \text{Bifurcation}$, filtered by quality score (`quality_thresh=0.35`), border margins, and spatial NMS.

2. **Deep CPU U-Net Detector (`MinutiaeNetV1`, `scripts/train_minutiae_onnx.py` & `src/minutiae/onnx_detector.py`):**
   - **Architecture (~62.7 KB / 64,234 B ONNX model):**
     - *In-graph Local Contrast Stem:* $15 \times 15$ box mean/variance normalization $x_{\text{norm}} = (x - \mu_{15}) / \sqrt{\sigma^2_{15} + 0.0025}$.
     - *Encoder Stage 1:* `Conv1(1 -> 16, 5×5, pad=2)` (first 12 kernels initialized as 8 even + 4 odd Gabor ridge filters) + ReLU $\to$ `Conv2(16 -> 16, 3×3, pad=1)` + ReLU (`h2` skip tensor).
     - *Encoder Stage 2:* `AvgPool(2×2)` $\to$ `Conv3(16 -> 24, 3×3, pad=1)` + ReLU $\to$ `Conv4(24 -> 24, 3×3, pad=1)` + ReLU.
     - *Decoder + Fusion:* `ConvTranspose2d(24 -> 16, 2×2, stride=2)` + residual skip `+ h2` $\to$ ReLU $\to$ `Conv6(16 -> 16, 3×3, pad=1)` + ReLU.
     - *Dual 1×1 Prediction Heads:*
       - Heatmap Head: `Conv(16 -> 1, 1×1) -> Sigmoid` ($P_{\text{minutia}} \in [0, 1]$).
       - Orientation Head: `Conv(16 -> 2, 1×1) -> L2 Normalize` predicting doubled-angle vector $(\cos 2\theta, \sin 2\theta)$.
   - **Training Loss & Hygiene:** Pure-NumPy backprop trained with Weighted Binary Cross-Entropy (`pos_weight=12.0`) + Soft Dice Loss (`weight=0.35`) + Masked $L_2$ Orientation Loss (`weight=0.40`) strictly on Set B (`DB2_B+DB3_B+DB4_B` + synthetic hard negatives), never touching Set A.
   - **Post-Processing:** Reflection padding to multiples of 32, foreground ROI distance-transform margin suppression ($d_{\text{fg}} < 6.0\,\text{px}$ zeroed), $17\times 17$ NMS dilation (`nms_radius=8`), parabolic sub-pixel peak refinement, $\theta = \frac{1}{2}\operatorname{atan2}(\sin 2\theta, \cos 2\theta) \bmod \pi$, capped at top `max_minutiae=80`.

### 5.4 Generation 1 Feature Space: 9-D / 12-D Canonical Delaunay Descriptors
Implemented in `src/graph/delaunay.py` and `src/graph/descriptors.py`:
- Builds `scipy.spatial.Delaunay` simplices filtered by `max_edge_length=120.0`, optional `min_edge_length`, `min_area`, and `max_aspect_ratio`.
- Orders triangle vertices $(v_0, v_1, v_2)$ canonically by geometry (edge lengths, with relative tie tolerance $0.03$ generating cyclic permutations when near-isosceles/equilateral).
- **9-D Pure Geometric Vector ($f \in \mathbb{R}^9$)** (eliminates discrete minutia types to defeat HiGHS MILP integer attacks):
  1. $r_1 = L_1 / L_{\max} \in (0, 1]$ and $r_2 = L_2 / L_{\max} \in (0, 1]$ (scale-invariant side ratios)
  2. $P_{\text{mm}} = (L_0 + L_1 + L_2) \cdot \frac{25.4}{\text{DPI}}$ (physical sensor-calibrated perimeter in mm)
  3. $\phi_0, \phi_1, \phi_2 \in [0, 1]$ (normalized axial angles modulo $\pi$ between each minutia orientation and directed triangle edge)
  4. $\Delta\theta_{01}, \Delta\theta_{12}, \Delta\theta_{20} \in [0, 1]$ (normalized axial mutual orientation differences)
- **Separated Quality Weight:** Triangle quality $Q_\Delta$ is stored strictly outside the identity vector as a matching weight.
- **Z-Score Standardization:** $z = (f - \mu_{\text{dev}}) / (\sigma_{\text{dev}} + 10^{-8})$ using empirical Set-B statistics (`ScalerRegistry`).

### 5.5 Generation 2 Unary Tier: 256-D MCC, Dual Flip & Symmetrized ZCA
Implemented in `src/descriptors/mcc.py` and `src/services/mcc_builder.py`:
- For each minutia $m_i = (x_i, y_i, \theta_i)$ with neighbor radius $R = 70\,\text{px} \cdot (\text{DPI}/500)$ (`sigma_spatial=8.5`, `sigma_directional=pi/5`, `sigmoid_gain=2.0`):
  - **Local Frame Alignment:** $[x_j^i, y_j^i]^\top = R(\theta_i)[x_j - x_i, y_j - y_i]^\top$, $\Delta\theta_j^i = (\theta_j - \theta_i) \bmod \pi$.
  - **3D Cylindrical Grid ($8 \times 8 \times 4 = 256$ cells):** Circularly masked spatial grid over $[-R, R]^2$ $\times$ 4 directional slices over $[0, \pi)$:
    $$C(u, v, k) = \tanh\!\left(2.0 \sum_{m_j \in \mathcal{N}(m_i)} \exp\!\left(-\frac{\|p_{uv} - p_j^i\|^2}{2\sigma_s^2}\right) \exp\!\left(-\frac{d_{\pi}(\phi_k, \Delta\theta_j^i)^2}{2\sigma_d^2}\right)\right)$$
- **Exact $180^\circ$ Axial Dual Involution (`flip_mcc_dual`):** Because $\theta \equiv \theta + \pi \pmod{\pi}$, negating $(x_{\text{local}}, y_{\text{local}})$ corresponds exactly to reversing both spatial axes of the $8 \times 8 \times 4$ tensor:
  $$C_{\theta+\pi}(u, v, k) = C_\theta(7 - u, 7 - v, k) = (P \cdot C_\theta)_{u,v,k}, \qquad P^2 = I_{256}$$
- **Set-B Flip-Symmetrized Standardization & ZCA Whitening (`mcc_zca_setb.npz`, `scripts/calibrate_mcc_setb.py`):**
  - Channel statistics are symmetrized ($\mu_s = \frac{1}{2}(\mu + P\mu)$, $\sigma_s = \frac{1}{2}(\sigma + P\sigma)$) using leave-one-DB-out Set-B folds (for Set-B eval) or pooled Set-B (for held-out Set-A).
  - ZCA whitening ($\lambda = 1.0$) is calibrated on symmetrized covariance so it strictly commutes with spatial flip involution:
    $$P W_{\text{ZCA}} = W_{\text{ZCA}} P \quad \left(\max |P W_{\text{ZCA}} - W_{\text{ZCA}} P| \le 5.96 \times 10^{-8}\right)$$
  - Followed by $L_2$ unit normalization.

### 5.6 Key Derivation, Counter-Mode PRF & Dual Orthonormal QR Projection
Implemented in `src/protection/kdf.py`, `src/protection/projection.py`, and `src/protection/quantizer.py`:
1. **HKDF-SHA256 Key Separation:**
   $$K_{\text{app}} = \operatorname{HKDF\text{-}Expand}\big(\operatorname{HKDF\text{-}Extract}(\text{salt},\, K_{\text{master}}),\, \text{info},\, 32\big)$$
   where `info = "CancelableBio|subject={s}|app={a}|purpose={p}|ver={v}"`.
2. **Cryptographic Counter PRF Gaussian Matrix (`crypto_gaussian_matrix`):** Draws 64-bit chunks via `HMAC-SHA256(K_app, "GaussianPRF|v1.0|rows=..|cols=..|" + counter)` and applies Box-Muller with open-interval mapping $u = (v + 0.5)/2^{32}$.
3. **Dual QR Orthonormality Regimes (`derive_orthonormal_matrix`):**
   - **Legacy ($32 > 9$):** QR factorization of $G \in \mathbb{R}^{32 \times 9}$ with sign-stabilized diagonal ($R_{ii} > 0$) gives **column-orthonormal** isometry:
     $$W_{\text{leg}} \in \mathbb{R}^{32 \times 9}, \qquad W_{\text{leg}}^\top W_{\text{leg}} = I_9$$
   - **Modern ($192 < 256$):** QR factorization of $G \in \mathbb{R}^{256 \times 192}$ transposed gives **row-orthonormal** co-isometry with a **64-dimensional orthogonal nullspace**:
     $$W_{\text{mod}} \in \mathbb{R}^{192 \times 256}, \qquad W_{\text{mod}} W_{\text{mod}}^\top = I_{192}, \qquad \dim(\ker W_{\text{mod}}) = 256 - 192 = 64$$
4. **Canonical Sign Quantization (`quantize_descriptors`):** Sanitizes IEEE-754 negative zeros (`arr + 0.0`) and applies deterministic Heaviside step binarization:
   $$b_j = \mathbf{1}\big[(W z)_j \ge 0\big] \in \{0, 1\}$$

### 5.7 Generation 2 Pairwise Tier: 7-D SE(2) Tensor & 128-bit Cosine-Phase RFF
Implemented in `src/matching/spectral_consensus.py`:
- **SE(2)-Invariant 7-D Edge Tensor $g(u, v)$** for every minutia pair $(u, v)$ with chord angle $\phi_{uv} = \operatorname{atan2}(y_v - y_u, x_v - x_u)$:
  $$g(u, v) = \left[ \frac{\|p_v - p_u\|}{\sigma_d},\; \frac{\cos(2\Delta\theta)}{2\sigma_\theta},\; \frac{\sin(2\Delta\theta)}{2\sigma_\theta},\; \frac{\cos(2\alpha_u)}{2\sigma_e},\; \frac{\sin(2\alpha_u)}{2\sigma_e},\; \frac{\cos(2\alpha_v)}{2\sigma_e},\; \frac{\sin(2\alpha_v)}{2\sigma_e} \right]^\top$$
  where $\sigma_d = 18.0\,\text{px}\cdot(\text{DPI}/500)$, $\sigma_\theta = 0.38$, $\sigma_e = 0.34$, $\alpha_u = (\phi_{uv} - \theta_u)\bmod\pi$, and $\alpha_v = (\phi_{uv} - \theta_v)\bmod\pi$.
- **Keyed 128-bit RFF Encoding:** Derives $W_{\text{rff}} \in \mathbb{R}^{128 \times 7}$ ($\mathcal{N}(0, 1)$) and phase $b_{\text{rff}} \sim \mathcal{U}[0, 2\pi)^{128}$ via domain-separated HKDF (`purpose="spectral_edge_rff_v1_128"`), quantizing to 2 `uint64` words per edge:
  $$e_{uv}^{(m)} = \mathbf{1}\big[\cos(W_{\text{rff},m} \cdot g(u, v) + b_{\text{rff},m}) \ge 0\big] \in \{0, 1\}^{128}$$
- **Analytical Fourier Mixture Kernel & Deployed Expectation:**
  Expanding the 1-bit square-wave cosine yields an infinite odd-harmonic Gaussian RBF mixture:
  $$K(\Delta) = 1 - 2\mathbb{E}[H] = \frac{8}{\pi^2}\sum_{k=0}^{\infty}\frac{1}{(2k+1)^2}\exp\!\left(-\frac{(2k+1)^2\|\Delta\|^2}{2}\right)$$
  where the fundamental RBF mode carries $\frac{8}{\pi^2} \approx \mathbf{81.06\%}$ of total spectral energy. For finite $B=128$ bits, the deployed compatibility $\operatorname{compat}(H) = [\max(0, 1 - 2H)]^\gamma$ ($\gamma = 1.00$ in `SpectralGraphMatcher`, general formula validated at $\gamma = 1.25$) satisfies exact Binomial expectation over $M \sim \operatorname{Binomial}(B, p)$ where $p = \frac{1 - K(\Delta)}{2}$ (verified within $< 0.0005$ against 25,000 Monte Carlo draws).

### 5.8 Biometric Matching Engines

1. **Augmented Hungarian Bipartite Matcher (`src/matching/augmented_cost.py`, `src/matching/bipartite_matcher.py`):**
   - Computes pairwise Hamming distances $D_{ij} \in [0, 1]$ using `np.packbits` + `np.bitwise_xor` + hardware `np.bitwise_count`.
   - Builds the $(N_q + N_e) \times (N_q + N_e)$ augmented block matrix $C_{\text{aug}}$:
     $$C_{\text{aug}} = \begin{bmatrix} D_{\text{valid}} & U_q \\ U_e & \mathbf{0}_{N_e \times N_q} \end{bmatrix}, \quad D_{\text{valid}}[i,j] = \begin{cases} D_{ij} & D_{ij} < \tau \\ 10^6 & D_{ij} \ge \tau \end{cases}, \quad U_q = \operatorname{diag}_{N_q}(\tau/2),\; U_e = \operatorname{diag}_{N_e}(\tau/2)$$
   - Solves `scipy.optimize.linear_sum_assignment(C_aug)` and outputs the quality-weighted, coverage-normalized similarity score:
     $$S = \frac{2 \sum_{(u,v)\in \mathcal{M}} (1 - D_{uv}/\tau)\sqrt{w_q(u)\,w_e(v)}}{\sum_u w_q(u) + \sum_v w_e(v)}$$
2. **Deformable SE(2) Spectral Graph Consensus (`SpectralGraphMatcher`, `src/matching/spectral_consensus.py`):**
   - **Unary Candidate Pruning:** Bidirectional mutual `top_k=6` per row and column under Hamming cutoff $\tau = 0.44$ (minimum over forward $B_q$ and dual $B_{q,\pi}$).
   - **Local Similarity Sort (LSS) & Quality Weighting:** Scales unary affinity $s_k = \max(0, 1 - D/\tau)$ by local neighborhood background distinctiveness `clip((bg - D)/0.12, 0.25, 1.4)` and $\sqrt{w_q w_e}$, capped at `max_candidates=400`.
   - **Affinity Matrix $M \in \mathbb{R}^{m \times m}$:** Enforces 1-to-1 bijection ($u_i \ne u_j \land v_i \ne v_j$) with off-diagonal weights combining RFF edge compatibility $C_{\text{edge}} = \max(0, 1 - 2\operatorname{Ham}(E_q, E_e))^\gamma$ (masked when sparse) and unary geometric mean, plus diagonal $0.5 \cdot s_k$.
   - **Power Iteration & Greedy Clique Extraction:** Runs 18 power iterations $x \leftarrow Mx / \|Mx\|_2$, greedily selects 1-to-1 correspondences with $x_k \ge 0.01$ and mean edge support $\ge 0.15$, then iteratively prunes weakest-support nodes until internal average affinity $\ge 0.16$. Requires $\ge 3$ consensus pairs; normalized by $0.6\sqrt{N_q N_e} + 0.4\max(12, \min(N_q, N_e))$.
3. **Additional Ablation / Utility Matchers:** Greedy 1-to-1 / Nearest-Neighbor (`match_protected_greedy`), Tier-0 Bloom Filter Screening (`screen_candidates_bloom` at $>100,000\,\text{comp/s}$ in `bloom_screening.py`), and 2-Stage Topological Graph Consensus (`graph_consensus.py` using 2-bit-packed Delaunay intersection matrix $A \in \{0,1,2,3\}^{N\times N}$).

---

## 6. Cryptographic Storage, Wire Framing & Trust Boundaries

### 6.1 Binary Wire Format (`src/services/credential_serializer.py`)
Every serialized credential envelope is framed as **`[64B Header] || [AEAD Ciphertext] || [16B Poly1305 Tag]`**:

- **64-Byte Little-Endian Header (`<4sHHBB2s16s16sI12sI`):**
  - `magic` (`4B`): `b"CFPB"` (Cancelable Fingerprint Biometrics)
  - `version` (`2B`): `1`
  - `flags` (`2B`): Bit 0=`has_topology`, Bit 2=`is_encrypted`, Bit 4=`has_edge_tokens`, Bit 5=`has_sparse_edges`, Bits 8–15=`out_dim & 0xff`
  - `in_dim` (`1B`), `res0` (`1B`: high 4-bit extensions of `in_dim` and `out_dim` supporting up to 4095), `res1` (`2B`: `edge_rff_bits`, e.g., `128`)
  - `credential_id` (`16B` UUID bytes), `salt` (`16B` normalized ASCII), `N` (`4B` descriptor count), `nonce` (`12B`), `header_crc32` (`4B` CRC32 over first 60 bytes)
- **Ciphertext Payload Layout:**
  1. Bitstrings: $N \times (\text{out\_dim}/8)$ bytes (`4N` B legacy; `24N` B modern 192-bit)
  2. Weights: $N \times 2$ bytes (`float16`)
  3. Optional Topology: $\lceil \frac{N(N-1)}{8} \rceil$ bytes (2-bit packed upper triangle)
  4. Optional RFF Edge Tokens:
     - **Dense (`flags` Bit 5 = 0):** $16 N^2$ bytes (`(N, N, 2)` `uint64`)
     - **Compact Sparse (`compact_edges=True`, Bit 5 = 1):** $\lceil N^2 / 8 \rceil$ mask bytes + $16 \cdot K$ bytes ($K \le k_{\text{top}} N$, `top_k=20`, storing canonically directed edges)
- **AEAD Binding:** The entire 64-byte header is passed as **Associated Authenticated Data (AAD)** to `chacha20_poly1305_encrypt` / `decrypt`, preventing header/salt/dimension tampering without detection (`AeadIntegrityError: 4001`).

### 6.2 KMS Boundary, Nonce Safety, Persistence & Privacy Audit Logging
- **KeyService (`src/services/key_service.py`):** Isolates `_master_secret` via `__getattribute__` stack inspection; exposes `derive_projection_matrix`, `derive_rff_edge_params`, `derive_storage_key(epoch)`, and `rotate_master_secret`.
- **NonceManager (`src/services/nonce_manager.py`):** Supports `MONOTONIC_COUNTER` (4-byte `namespace_id` + 8-byte atomic counter persisted to JSON state) and `RANDOM_BOUNDED` (CSPRNG nonces bounded at $q_{\max} = 2^{32}$ per key). Detects duplicate nonces across reboots (`NonceAllocationError`).
- **SQLiteCredentialRepository (`src/services/sqlite_repository.py`):** WAL-mode SQLite schema with `credentials`, `revocations`, and `seen_nonces` tables synchronized with `TemplateRegistry`.
- **AuditLogger (`src/services/audit_logger.py`):** Records SHA-256 subject pseudonyms and maintains a running SHA-256 hash chain; programmatically forbids logging any field matching `FORBIDDEN_KEYS` (`image`, `minutiae`, `coordinates`, `descriptors`, `master_secret`, etc.).

---

## 7. Security, Privacy & Adversarial Attack Evaluation Methods

| Threat Category | Methodology & Evaluated Module | Key Empirical Metrics & Findings |
|---|---|---|
| **Unlinkability (Cross-App / Cross-Epoch)** | Gómez-Barrero $D_{\text{sys}}$ via Silverman 3-term boundary-reflected KDE over $[0,1]$, prior $\omega=1.0$, $B=2,000$ subject-clustered bootstrap replicates (`src/security/unlinkability.py`) on `DB1_B` ($K=5$ apps, $N_m=100, N_{nm}=450$) | **Tier 1 Unary MCC:** $D_{\text{sys}} = \mathbf{0.0064}$ ($[0.0033, 0.1167]$)<br>**Tier 2 Pairwise RFF:** $D_{\text{sys}} = \mathbf{0.0375}$ ($[0.0252, 0.1186]$)<br>**Tier 3 Joint Spectral:** $D_{\text{sys}} = \mathbf{0.0015}$ ($\mathbf{[0.0000, 0.0253]}$ — *Fully Unlinkable*)<br>**Cross-Epoch:** $0.0689$ ($[0.0046, 0.2014]$ — *Low Residual Linkability*)<br>Cross-key Hamming distance: $0.498 \pm 0.022$ |
| **Scenario-III White-Box Pre-Image Inversion (Legacy 9-D vs 12-D)** | HiGHS MILP (`scipy.optimize.milp`) & Chebyshev center LP in standardized affine space (`src/security/leakage_analysis.py`, `src/protection/inversion_defense.py`), 3,000 trials | **12-D with minutia types:** 95.1%–100.0% discrete type recovery.<br>**9-D pure geometry:** 0 discrete variables; Chebyshev center radius $r^* = 0.0772$; cross-key ASR = **0.0%** (0/3,000; 95% Wilson CI $[0.0000\%, 0.1279\%]$) |
| **Scenario-III White-Box Pre-Image Inversion (Modern 256-D + RFF)** | Chebyshev center LP over 192-D bit constraints ($256 - 192 = 64\text{-D}$ nullspace) + L-BFGS-B/SLSQP multi-start solver on 128-bit RFF edges (`evaluate_joint_rff_mcc_inversion` in `src/security/inversion_attack.py`), 20 subjects on `DB1_B` | Inscribed radius $r^* = 1.482 \pm 0.184$; **100.0%** nullspace bit invariance across $\ker(W)$; RFF recovered Hamming agreement $= 0.511 \pm 0.024$ (random); Procrustes coordinate RMSE $= 42.5 \pm 8.2\,\text{px}$; Cross-key spectral score $= 0.00112$ (max $0.01850 \ll 0.3541$); ASR = **0 / 20** (0.0%, 95% Clopper-Pearson CI $[0.0000\%, 16.8432\%]$) |
| **Ciphertext Replay vs. Cross-Key Impersonation** | Disambiguated transport-layer replay (10 operational tests) vs. biometric cross-key presentation (`V25_REPLAY_AND_CROSS_KEY_ATTACK_ASSESSMENT.md`) | **Ciphertext Replay:** **100.0% blocked** (0/1,000 via `NonceManager` state + `CredentialRepository` CRL + Poly1305 AAD)<br>**Cross-Key Impersonation:** **0 / 1,000** bypasses (mean score $0.00112$, 95% Wilson CI $[0.000\%, 0.368\%]$)<br>**Tampering & Revocation Bypass:** **0 / 1,000** |

---

## 8. Evaluation Protocols, Datasets & Empirical Benchmarks

### 8.1 Datasets & Strict Hygiene
- **FVC2002 Set B (`DB1_B`–`DB4_B`, 10 fingers × 8 impressions each):** Strictly reserved for parameter calibration, ZCA estimation (`calibrate_mcc_setb.py` using leave-one-DB-out folds), and `MinutiaeNetV1` training. **Zero Set-A leakage.**
- **FVC2002 Set A (`DB1_A`, `DB2_A`, `DB3_A`, `DB4_A`, 100 fingers × 8 impressions each):** Strictly held-out evaluation following official FVC protocol: **$N_{\text{gen}} = 2,800$** genuine comparisons + **$N_{\text{imp}} = 4,950$** impostor comparisons = **7,750 trials per database** (31,000 pooled trials).
- **SOCOFing Pilot Benchmark (10 subjects, 100 images: 10 Real + 90 Easy/Medium/Hard Altered):** Clean 5-fold subject-disjoint protocol with the 10 trivial `Real/X` vs `Real/X` self-matches quarantined to software determinism checks, leaving **590 clean trials** (90 genuine + 500 impostor).

### 8.2 Independent Evaluator & Numerical Reconciliation
Two independent evaluation paths ensure zero silent arithmetic bugs:
- **Primary (`src/evaluation/metrics.py`):** 1,000-point uniform grid + symmetric 3-point stencil EER interpolation.
- **Independent (`src/evaluation/independent_evaluator.py`):** Zero-dependency 2,000-point ROC + exact adjacent bracket $[t_k, t_{k+1}]$ zero-crossing root + trial conservation assertions (`TP+FN==N_gen`, `FP+TN==N_imp`).
- **AUC:** Both compute rank-based Mann-Whitney $U$ / trapezoidal AUC, yielding **bit-exact identical values to 4 decimal places**.

### 8.3 Official FVC2002 Set-A & SOCOFing Recognition Results

| Dataset / Sensor | Configuration | EER (Primary / Indep.) | AUC | TAR @ 1% FAR | TAR @ 0.1% FAR |
|---|---|---:|---:|---:|---:|
| **FVC2002 DB1_A** (Optical, Identix) | **Deep ONNX MCC-Spectral** | **5.07% / 5.00%** | **0.9799** | **94.2%** | **88.6%** |
| **FVC2002 DB1_A** (Optical, Identix) | **Classical MCC-Spectral** | **5.18% / 5.16%** | **0.9783** | **93.8%** | **87.9%** |
| **FVC2002 DB1_A** (Optical, Identix) | **Legacy 9-D Delaunay** | **41.20% / 41.13%** | **0.6249** | **5.5%** | **1.2%** |
| **FVC2002 DB2_A** (Optical, Biometrika) | Classical MCC-Spectral | **14.17% / 14.17%** | **0.8975** | **68.4%** | **51.2%** |
| **FVC2002 DB3_A** (Capacitive, 100SC) | Classical MCC-Spectral | **18.29% / 18.29%** | **0.8867** | **58.2%** | **42.1%** |
| **FVC2002 DB4_A** (Synthetic, SFinGe) | Classical MCC-Spectral | **19.75% / 19.75%** | **0.8550** | **54.8%** | **38.9%** |
| **SOCOFing Clean (590 trials)** | Legacy 9-D Delaunay | **26.14%** | **0.8038** | — | — |

### 8.4 Storage & Runtime Performance Benchmarks
- **Dense vs. Compact Sparse Wire Compression (800 FVC2002 Set-A impressions):**
  - **DB1_A Classical ($N = 57.2 \pm 9.4$):** Dense **$58.4 \pm 18.2\,\text{KB}$** $\to$ Sparse ($k_{\text{top}}=20$) **$22.6 \pm 4.2\,\text{KB}$** (**$-61.3\%$** reduction); verification latency drops from $52.1\,\text{ms}$ to $31.8\,\text{ms}$ with no significant accuracy loss (EER $5.18\% \to 5.21\%$, Wilcoxon $p = 0.42$).
  - **DB1_A Deep ONNX ($N = 71.4 \pm 11.2$):** Dense **$85.2 \pm 24.6\,\text{KB}$** $\to$ Sparse ($k_{\text{top}}=20$) **$28.4 \pm 5.1\,\text{KB}$** (**$-66.7\%$** reduction); verification latency drops from $64.2\,\text{ms}$ to $38.5\,\text{ms}$ (EER $5.07\% \to 5.09\%$, Wilcoxon $p = 0.38$).
- **Legacy 9-D Delaunay ($N=144$):** Exact **944 Bytes** (**83.79%** compression vs float32 $5,824\,\text{B}$); $0.7394\,\text{ms/pair}$ isolated match core ($1,352.4\,\text{comp/s}$ single-core; $6,583.6\,\text{comp/s}$ across 4 workers); $85.63\,\text{ms}$ full image-to-decision.

---

## 9. How to Run, Test & Reproduce Everything

```powershell
# 1. Install core dependencies
pip install -r requirements.txt

# 2. Execute all 231 automated tests across 29 test files
python -m pytest tests/ -q

# 3. Run the 7-Gate Master Reproduction Harness
python -u experiments/reproduce_all_gates.py

# 4. Run interactive synthetic demo or 7-step real-sensor production demo
python demo/app.py
python demo/production_demo.py
```

### Seven Reproduction Gates (`experiments/reproduce_all_gates.py`)
1. **Gate 1:** Verifies Python `3.11.9`, NumPy `2.4.6`, SciPy `1.17.1`, OpenCV `5.0.0`, Pytest `9.2.0`.
2. **Gate 2:** Verifies SHA-256 digests for all 76 raw `.npy` score artifacts against `experiments/results/baseline_manifest.json`.
3. **Gate 3:** Verifies exact conservation identities (`TP+FN=2800`, `FP+TN=4950` on `DB1_A`; `90`/`500` clean on SOCOFing).
4. **Gate 4:** Verifies Dual QR orthogonality (9-D col-ortho & 256-D row-ortho with nullspace=64), Set-B ZCA flip commutation ($P W_{\text{ZCA}} = W_{\text{ZCA}} P$), Hungarian $4 \times 4$ slack block, `NonceManager`, and exact 944-byte AEAD layout.
5. **Gate 5:** Executes full `pytest` suite (`231 passed`, 0 failed, 0 skipped).
6. **Gate 6:** Recomputes and reconciles DB1_A Legacy (`41.13%`), Deep ONNX (`5.00%`), Classical (`5.16%`), and cross-sensor DB2_A–DB4_A metrics independently.
7. **Gate 7:** Audits canonical reports for hash integrity and absence of deprecated overclaim terms.
