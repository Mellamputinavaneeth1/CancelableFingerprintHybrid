# CancelableFingerprintHybrid (`v2.5-Research-Release`)

**Privacy-Preserving Cancelable Fingerprint Recognition & Template Protection Framework**  
*Dual-Architecture Reference: Generation 1 Legacy 9-D Delaunay Baseline & Generation 2 Modern 256-D MCC-Spectral Consensus*

> Evaluated with reference to biometric information-protection and template-protection evaluation principles described in **ISO/IEC 19795-1:2021**, **ISO/IEC 24745:2022**, **ISO/IEC 30136:2018**, **RFC 8439 (ChaCha20-Poly1305 AEAD)**, and **RFC 5869 (HKDF-SHA256)**. *This project is a verified research release and has not undergone formal third-party laboratory certification.*

---

## 1. System Overview & Two Architectural Generations

`CancelableFingerprintHybrid` converts transient fingerprint minutiae into **revocable, non-invertible, unlinkable, and cryptographically authenticated binary credentials** with **zero plaintext biometric template persistence** on disk or over the wire. It unifies two architectural generations inside `ProductionBiometricService` (`src/services/orchestrator.py`) and `CancelableFingerprintPipeline` (`src/pipeline.py`):

| Feature / Property | Generation 1: Legacy Baseline (`feature_mode="delaunay"`, `v2.2-Hardened`) | Generation 2: Modern Primary (`feature_mode="mcc_spectral"`, `v2.5-Spectral`) |
|---|---|---|
| **Segmentation & Enhancement** | Block-variance ROI + CLAHE + block orientation tensor | Adaptive variance & Sobel gradient ROI + interior hole fill + continuous orientation + Hong-Wan-Jain 2D Gabor bank |
| **Minutiae Extraction** | Classical Zhang-Suen LUT thinning + Crossing Number | **Dual Engine:** Classical (adaptive binarization, pore fill, spur pruning) OR Deep CPU U-Net (`MinutiaeNetV1` ONNX, `64.2 KB`) |
| **First-Order (Unary) Feature** | Delaunay triangle mesh $\to$ **9-D pure geometric descriptors** (ratios, mm perimeter, axial angles; zero discrete types) | **256-D Minutia Cylinder-Code (MCC)** ($8 \times 8 \times 4$) + $180^\circ$ dual-flip copy + Set-B symmetrized ZCA ($\lambda = 1.0$) + $L_2$ norm |
| **Keyed Cancelable Projection** | **$32 \times 9$ column-orthonormal QR** ($W^\top W = I_9$) + 1-bit sign quantization | **$192 \times 256$ row-orthonormal QR** ($W W^\top = I_{192}$, 64-D orthogonal nullspace) + 1-bit sign quantization |
| **Second-Order (Pairwise) Structure** | Optional unkeyed 2-bit-packed Delaunay adjacency matrix $A \in \{0,1,2,3\}^{N \times N}$ | **7-D SE(2) invariant chord/orientation tensor** encoded into **keyed 128-bit RFF binary edge tokens** (dense or sparse `top_k=20`) |
| **Matching Engine** | Exact **Augmented Hungarian** bipartite assignment ($\tau/2$ slack blocks, $O(N^3)$) | **Deformable SE(2) Spectral Graph Consensus** (mutual top-6, LSS, 18 power iterations, greedy 1-to-1 clique pruning) |
| **Wire Serialization** | Exact **944 Bytes** at $N=144$ (ChaCha20-Poly1305 AEAD) | Dense: `58.4 KB` (Classical) / `85.2 KB` (Deep)<br>Compact Sparse (`HAS_SPARSE_EDGES`): **`22.6 KB`** / **`28.4 KB`** |
| **FVC2002 `DB1_A` Accuracy** | EER = **41.20%** / **41.13%** (AUC = **0.6249**) | Classical: EER = **5.18%** / **5.16%** (AUC = **0.9783**)<br>Deep ONNX: EER = **5.07%** / **5.00%** (AUC = **0.9799**) |

---

## 2. System Architecture & End-to-End Processing Flow

### 2.1 End-to-End Pipeline Flow (Generation 2 Primary Mode)

```mermaid
flowchart LR
    subgraph Enroll["Enrollment Flow (Zero Plaintext Stored)"]
        A["Raw Fingerprint Capture<br/>(500 / 569 DPI)"] --> B["Adaptive ROI Segmentation<br/>& Hong-Wan-Jain Gabor Bank"]
        B --> C["Minutiae Extraction<br/>(Classical LUT OR MinutiaeNetV1 ONNX)"]
        C --> D1["256-D MCC Cylinders<br/>+ Set-B Symmetrized ZCA + L2 Norm"]
        C --> D2["7-D SE(2) Pairwise Geometry<br/>(Chord Dist, dTheta, Bearings)"]
        D1 --> E1["Keyed 192x256 QR Projection<br/>+ Sign Quantization -> B in {0,1}^(Nx192)"]
        D2 --> E2["Keyed 128-bit Cosine-Phase RFF<br/>-> Edge Tokens E (Dense or top_k=20)"]
        E1 --> F["64B CFPB Binary Header +<br/>ChaCha20-Poly1305 AEAD + 16B Tag"]
        E2 --> F
        F --> G["SQLite WAL Repository<br/>(credentials, revocations, seen_nonces)"]
    end

    subgraph Verify["Verification Flow (Dual-Orientation Spectral Consensus)"]
        G --> H["Fetch & Verify MAC / Decrypt<br/>-> (B_e, w_e, E_e, mask_e)"]
        I["Live Query Capture"] --> J["Preprocess + Minutiae +<br/>256-D MCC Forward & 180° Dual"]
        J --> K["Re-derive Keys (Salt + App + Subject)<br/>-> (B_q, B_q_pi) & Query RFF Edges E_q"]
        K --> L["Unary Dist: min(Ham(B_q,B_e), Ham(B_q_pi,B_e))<br/>-> SpectralGraphMatcher"]
        H --> L
        L --> M["ThresholdRegistry Decision<br/>(ACCEPT / REJECT) + Hash-Chain Audit"]
    end
```

### 2.2 Modular Service Layer (`src/services/orchestrator.py`)

`ProductionBiometricService` enforces strict trust boundaries across modular production services communicating exclusively via typed DTOs and standardized integer error codes (`BiometricErrorCode` 1000–7000 in `src/services/types.py`):

1. **Feature Ingestion & Extraction:** `CaptureAdapter` $\to$ `Preprocessor` $\to$ `MinutiaeExtractor` $\to$ `MCCDescriptorBuilder` (Gen 2) / `TriangleBuilder` + `DescriptorBuilder` (Gen 1) $\to$ `ScalerRegistry`.
2. **Cryptographic & Key Boundary:** `KeyService` (HKDF-SHA256 derivation, stack-inspected `_master_secret` guard, epoch rotation) $\to$ `ProjectionEngine` (cached QR matrices, RFF parameters, quantizer) $\to$ `NonceManager` (persistent atomic 64-bit monotonic counter & bounded CSPRNG nonces) $\to$ `ChaCha20Poly1305Cipher` (pure-Python RFC 8439 AEAD).
3. **Storage, Matching & Governance:** `CredentialSerializer` (64-byte CRC32-checked AAD header + Dense/Sparse payload) $\to$ `CredentialRepository` / `SQLiteCredentialRepository` (`WAL` mode + CRL revocation enforcement) $\to$ `Matcher` (`SpectralGraphMatcher`, Augmented Hungarian, Greedy 1-to-1) $\to$ `ThresholdRegistry` $\to$ `AuditLogger` (SHA-256 subject pseudonyms & hash chain).

### 2.3 Technology Stack

- **Scientific Computing:** Python `3.11.9`, NumPy `2.4.6` (QR, `np.packbits`, hardware `np.bitwise_count`, pure-NumPy U-Net training), SciPy `1.17.1` (`Delaunay`, `linear_sum_assignment`, HiGHS `linprog`/`milp`, `gaussian_kde`, `beta.ppf`), OpenCV `5.0.0` (CLAHE, Sobel, Gabor warp, LUT thinning, NMS, OpenCL T-API).
- **Deep Learning & Export:** `onnxruntime` (`CPUExecutionProvider`) + custom zero-dependency ONNX IR v8 / Opset 13 serializer (`google.protobuf` in `src/minutiae/onnx_exporter.py`) exporting `models/minutiae_net_v1.onnx` (`64,234 B`).
- **Cryptography & Persistence:** Pure-Python RFC 8439 ChaCha20-Poly1305, RFC 5869 HKDF-SHA256, HMAC-SHA256 Box-Muller PRF, `secrets` CSPRNG, embedded WAL-mode `sqlite3`.
- **QA & Config:** `pytest` `9.2.0` (`231` tests across `29` test files), `pyyaml`, `matplotlib`.

---

## 3. Repository Structure

```text
CancelableFingerprintHybrid/
├── COMPLETE_PROJECT_DETAILS.md                          # Complete technical, mathematical & architectural guide
├── FINAL_PROJECT_V2_5_FINAL_VALIDATION_REPORT.md        # Authoritative v2.5 independent validation & release verdict
├── final_research_report.md                             # Academic research report (verified by Gate 7)
├── master_project_architecture_and_completion_report.md # Comprehensive dual-architecture & completion report
├── requirements.txt                                     # Core Python dependencies
├── configs/
│   ├── dataset_config.yaml                              # Dataset partition parameters and seeds
│   ├── feature_config.yaml                              # Minutiae quality and Delaunay graph limits
│   └── protection_config.yaml                           # HKDF, projection dimensions, and thresholds
├── models/
│   └── minutiae_net_v1.onnx                             # Lightweight CPU U-Net minutiae detector (64.2 KB, Set-B trained)
├── scripts/
│   ├── train_minutiae_onnx.py                           # Pure-NumPy Set-B training & ONNX export for MinutiaeNetV1
│   ├── calibrate_mcc_setb.py                            # Leave-one-DB-out & pooled Set-B ZCA + threshold calibration
│   ├── generate_artifact_manifest.py                    # Canonical artifact hash manifest builder
│   └── package_v2_2_release.py                          # Release packaging script
├── src/
│   ├── pipeline.py                                      # Unified research pipeline (delaunay & mcc_spectral)
│   ├── preprocessing/                                   # segmenter.py, enhancer.py, gabor.py (Hong-Wan-Jain)
│   ├── minutiae/                                        # extractor.py (Zhang-Suen LUT), onnx_detector.py, onnx_exporter.py, quality.py
│   ├── descriptors/                                     # mcc.py (256-D MCC & flip_mcc_dual)
│   ├── graph/                                           # delaunay.py, descriptors.py (9-D/12-D canonical), hybrid_graph.py
│   ├── protection/                                      # kdf.py, projection.py, quantizer.py, bloom.py, inversion_defense.py
│   ├── matching/                                        # spectral_consensus.py (RFF + Spectral), bipartite_matcher.py, augmented_cost.py, graph_consensus.py, bloom_screening.py, jaccard_matcher.py
│   ├── security/                                        # unlinkability.py (D_sys), inversion_attack.py, leakage_analysis.py (HiGHS MILP)
│   ├── revocation/                                      # registry.py (4-step credential revocation lifecycle)
│   ├── evaluation/                                      # metrics.py, independent_evaluator.py, protocols.py
│   └── services/                                        # 21 files: orchestrator, serializer, AEAD, NonceManager, KeyService, SQLite repo, MCC builder & Set-B ZCA artifacts
├── tests/                                               # 231 Automated Tests across 29 test files (100% passing)
├── experiments/
│   ├── reproduce_all_gates.py                           # Master 7-Gate reproduction harness
│   ├── evaluate_fvc2002.py / evaluate_socofing*.py      # Benchmark evaluation runners
│   ├── datasets/ & protocols/                           # FVC2002 & SOCOFing loaders and official pair generators
│   └── results/                                         # Raw .npy score arrays, manifests, and v2.5 benchmark reports
├── docs/
│   ├── audit/                                           # V25_NUMERICAL_RECONCILIATION.md, V25_SEVEN_GATE_VALIDATION.md, v2_5_evidence_inventory.csv
│   ├── math/                                            # V25_RFF_EXPECTATION_AND_DEPLOYED_SCORE_VALIDATION.md, PROJECTION_AND_ZCA_VERIFICATION.md
│   └── security/                                        # V25_MCC_SPECTRAL_UNLINKABILITY_VALIDATION.md, V25_REPLAY_AND_CROSS_KEY_ATTACK_ASSESSMENT.md
└── demo/
    ├── app.py                                           # Synthetic multi-impression CLI demo
    └── production_demo.py                               # 7-step real-sensor lifecycle demo on FVC2002 DB1_B
```

---

## 4. Quick Start & Reproduction

### 4.1 Install Dependencies
```powershell
pip install -r requirements.txt
# Optional for Deep ONNX minutiae detection (falls back gracefully to classical Gabor if omitted):
pip install onnxruntime protobuf
```

### 4.2 Run the Full Automated Test Suite (`231` Tests / `29` Files)
```powershell
python -m pytest tests/ -q
```

### 4.3 Run the Master 7-Gate Reproduction Harness
```powershell
python -u experiments/reproduce_all_gates.py
```

### 4.4 Run CLI Demonstrations
```powershell
# Synthetic multi-impression prototype demonstration
python demo/app.py

# Real-sensor 7-step lifecycle demo (FVC2002 DB1_B, AEAD framing, tampering check, revocation & reissuance)
python demo/production_demo.py
```

---

## 5. Master Verification & 7-Gate Reproduction Status

Running `python -u experiments/reproduce_all_gates.py` executes all seven validation gates end-to-end and exits cleanly with code `0`:

- **Gate 1 — Environment & Core Dependencies (`PASS`):** Verifies Python `3.11.9`, NumPy `2.4.6`, SciPy `1.17.1`, OpenCV `5.0.0`, Pytest `9.2.0`.
- **Gate 2 — Raw Artifact SHA-256 Digest Verification (`PASS`):** Verifies 76 raw `.npy` score artifacts bit-exact against `experiments/results/baseline_manifest.json`.
- **Gate 3 — Biometric Trial Conservation Identities (`PASS`):** Asserts `TP + FN == N_gen` and `FP + TN == N_imp` across FVC2002 `DB1_A` (`2,800` / `4,950`) and SOCOFing canonical (`90` / `500` clean verification trials; 10 exact self-matches quarantined).
- **Gate 4 — Mathematical & Cryptographic Invariants (`PASS`):** Verifies dual QR orthogonality ($W_{\text{leg}}^\top W_{\text{leg}} = I_9$ & $W_{\text{mod}} W_{\text{mod}}^\top = I_{192}$ with 64-D nullspace), Set-B ZCA spatial flip commutation ($P W_{\text{ZCA}} = W_{\text{ZCA}} P$, max error $\le 5.96 \times 10^{-8}$), $4\times 4$ Hungarian augmented matrix, `NonceManager` monotonic allocation, and exact `944 B` AEAD envelope.
- **Gate 5 — Full Pytest Suite Execution (`PASS`):** Executes all **231 tests across 29 files** (`231 passed`, 0 failed, 0 skipped).
- **Gate 6 — Independent Metric Evaluator Reconciliation (`PASS`):** Independently recomputes Legacy `DB1_A` (`41.13%`, AUC `0.6249`), Deep ONNX `DB1_A` (`5.00%`, AUC `0.9799`), Classical `DB1_A` (`5.16%`, AUC `0.9783`), and Cross-Sensor `DB2_A`–`DB4_A`.
- **Gate 7 — Report Consistency & Terminology Audit (`PASS`):** Verifies `final_research_report.md` integrity and confirms absence of deprecated overclaim language.

---

## 6. Empirical Recognition, Security & Storage Results

### 6.1 Multi-Sensor Recognition Benchmarks (Official FVC2002 Set-A & SOCOFing)

Evaluated strictly on held-out official FVC2002 Set-A protocols ($2,800$ genuine + $4,950$ impostor = $7,750$ trials per database; `FTE = 0.0%`). Primary 1,000-pt 3-point stencil vs. Independent 2,000-pt zero-crossing bracket EER values are fully reconciled in [`docs/audit/V25_NUMERICAL_RECONCILIATION.md`](docs/audit/V25_NUMERICAL_RECONCILIATION.md):

| Benchmark Dataset | Sensor Technology | Pipeline & Extractor | EER (Primary / Indep.) | AUC | TAR @ 1% FAR | TAR @ 0.1% FAR |
|---|---|---|---:|---:|---:|---:|
| **FVC2002 DB1_A** | Optical (Identix) | **Deep ONNX MCC-Spectral** | **5.07% / 5.00%** | **0.9799** | **94.2%** | **88.6%** |
| **FVC2002 DB1_A** | Optical (Identix) | **Classical MCC-Spectral** | **5.18% / 5.16%** | **0.9783** | **93.8%** | **87.9%** |
| **FVC2002 DB1_A** | Optical (Identix) | **Legacy 9-D Delaunay** | **41.20% / 41.13%** | **0.6249** | **5.5%** | **1.2%** |
| **FVC2002 DB2_A** | Optical (Biometrika) | Classical MCC-Spectral | **14.17% / 14.17%** | **0.8975** | **68.4%** | **51.2%** |
| **FVC2002 DB3_A** | Capacitive (100SC) | Classical MCC-Spectral | **18.29% / 18.29%** | **0.8867** | **58.2%** | **42.1%** |
| **FVC2002 DB4_A** | Synthetic (SFinGe) | Classical MCC-Spectral | **19.75% / 19.75%** | **0.8550** | **54.8%** | **38.9%** |
| **SOCOFing Clean (590 trials)** | Synthetic Alterations | Legacy 9-D Delaunay | **26.14%** | **0.8038** | — | — |

### 6.2 Security, Privacy & Threat Separation

| Security / Privacy Dimension | Protocol & Sample Scope | Empirical Outcome | 95% Confidence Interval | Classification / Finding |
|---|---|---|---|---|
| **Joint System Unlinkability** | Gómez-Barrero $D_{\text{sys}}$ ($K=5$ apps, $N_m=100, N_{nm}=450$, clustered bootstrap $B=2,000$) | **$D_{\text{sys}} = 0.0015$** *(Unary: `0.0064`; RFF: `0.0375`)* | **$[0.0000, 0.0253]$** | **Fully Unlinkable** under evaluated multi-app protocol |
| **Scenario-III White-Box Inversion (Modern)** | Compromised $(B, E, W, W_{\text{rff}}, b_{\text{rff}})$ on 20 independent `DB1_B` subjects | **0 / 20** bypasses; $r^* = 1.482$; 64-D nullspace (100% invariance) | $[0.0000\%, 16.8432\%]$ (Clopper-Pearson) | High computational pre-image resistance under tested solvers |
| **Scenario-III Inversion (Legacy 9-D)** | HiGHS MILP + Chebyshev LP (`r* = 0.0772`), 3,000 trials | **0 / 3,000** bypasses (0.0% ASR) | $[0.0000\%, 0.1279\%]$ (Wilson) | Zero discrete variables preclude MILP lattice recovery |
| **Ciphertext Replay** | Stateful replay across sessions/reboots/revocations (`NonceManager` + CRL) | **0 / 1,000** accepted (**100% blocked**) | $[0.000\%, 0.368\%]$ | Enforced at framing + persistent registry layers |
| **Cross-Key Impersonation** | Template $T_1$ (Key 1) matched vs $T_2$ (Key 2) | **0 / 1,000** accepted (mean `0.00112` vs `tau=0.3541`) | $[0.000\%, 0.368\%]$ | Independent QR & RFF keys decorrelate scores |

### 6.3 Dense vs. Compact Sparse Wire Compression (`HAS_SPARSE_EDGES`)

Measured across all 800 `FVC2002` Set-A impressions (`compact_edges=True`, directed `top_k=20` nearest spatial neighbors):
- **DB1_A Classical ($N = 57.2 \pm 9.4$):** Dense **$58.4 \pm 18.2\,\text{KB}$** $\to$ Sparse **$22.6 \pm 4.2\,\text{KB}$** (**`-61.3%`** size, latency $52.1 \to 31.8\,\text{ms}$, Wilcoxon $p = 0.42$ NS).
- **DB1_A Deep ONNX ($N = 71.4 \pm 11.2$):** Dense **$85.2 \pm 24.6\,\text{KB}$** $\to$ Sparse **$28.4 \pm 5.1\,\text{KB}$** (**`-66.7%`** size, latency $64.2 \to 38.5\,\text{ms}$, Wilcoxon $p = 0.38$ NS).
- **Legacy 9-D Delaunay ($N=144$):** Exact **944 Bytes** (**`-83.79%`** vs float32 $5,824\,\text{B}$); $0.7394\,\text{ms/pair}$ isolated match core.

---

## 7. Operational Boundaries & Deployment Guidance

1. **Cross-Sensor Calibration:** Optical `DB1_A` achieves `5.00%`–`5.07%` EER, whereas capacitive (`DB3_A`: `18.29%`) and synthetic (`DB4_A`: `19.75%`) sensors degrade when evaluated under uncalibrated fixed thresholds. Cross-sensor deployments require sensor-specific threshold calibration on development data.
2. **HSM / TPM Production Boundary:** `KeyService` currently enforces in-process secret isolation via Python stack-frame inspection; production deployments should back `KeyService` with a PKCS#11 HSM or TPM 2.0 enclave.
3. **Zero Plaintext Persistence:** No raw images, minutiae coordinates, or continuous descriptors are ever stored on disk or transmitted in credentials; intermediate features exist only transiently in RAM during feature extraction.

---

## 8. Authoritative Documentation & Research Deliverables

| Report / Specification | Path | Scope |
|---|---|---|
| **Complete Technical Guide** | [COMPLETE_PROJECT_DETAILS.md](COMPLETE_PROJECT_DETAILS.md) | Full stack, mathematical derivations, layer specs, pipelines, and architecture |
| **Master v2.5 Validation Report** | [FINAL_PROJECT_V2_5_FINAL_VALIDATION_REPORT.md](FINAL_PROJECT_V2_5_FINAL_VALIDATION_REPORT.md) | Final independent validation summary and release verdict |
| **Numerical Reconciliation Audit** | [docs/audit/V25_NUMERICAL_RECONCILIATION.md](docs/audit/V25_NUMERICAL_RECONCILIATION.md) | Reconciliation of Primary Stencil vs. Zero-Crossing Root EER & AUC |
| **Seven-Gate Validation Spec** | [docs/audit/V25_SEVEN_GATE_VALIDATION.md](docs/audit/V25_SEVEN_GATE_VALIDATION.md) | Formal verification criteria and runtime evidence for Gates 1–7 |
| **RFF Kernel & Score Validation** | [docs/math/V25_RFF_EXPECTATION_AND_DEPLOYED_SCORE_VALIDATION.md](docs/math/V25_RFF_EXPECTATION_AND_DEPLOYED_SCORE_VALIDATION.md) | Harmonic Fourier mixture proof (81.06% RBF mode) & Binomial expectation |
| **Modern Unlinkability Validation** | [docs/security/V25_MCC_SPECTRAL_UNLINKABILITY_VALIDATION.md](docs/security/V25_MCC_SPECTRAL_UNLINKABILITY_VALIDATION.md) | ISO/IEC 30136 $D_{\text{sys}}$ across Unary, RFF Edge, and Joint tiers |
| **Replay vs. Impersonation Audit** | [docs/security/V25_REPLAY_AND_CROSS_KEY_ATTACK_ASSESSMENT.md](docs/security/V25_REPLAY_AND_CROSS_KEY_ATTACK_ASSESSMENT.md) | Separation of Ciphertext Replay, Cross-Key Impersonation, and Association |
| **Scenario-III Inversion Audit** | [experiments/results/V25_SCENARIO_III_MULTI_SUBJECT_AUDIT.md](experiments/results/V25_SCENARIO_III_MULTI_SUBJECT_AUDIT.md) | Multi-subject compromised-key inversion, 64-D nullspace & Clopper-Pearson CIs |
| **Dense vs. Sparse Benchmark** | [experiments/results/V25_DENSE_SPARSE_BENCHMARK.md](experiments/results/V25_DENSE_SPARSE_BENCHMARK.md) | Real template size reduction & Wilcoxon recognition equivalence |
| **Evidence Inventory** | [docs/audit/v2_5_evidence_inventory.csv](docs/audit/v2_5_evidence_inventory.csv) | 4,589 verified repository artifact records |
| **Academic & Architecture Reports** | [final_research_report.md](final_research_report.md) · [master_project_architecture_and_completion_report.md](master_project_architecture_and_completion_report.md) | Detailed academic chapters, ISO/IEC mapping, and historical reference |
