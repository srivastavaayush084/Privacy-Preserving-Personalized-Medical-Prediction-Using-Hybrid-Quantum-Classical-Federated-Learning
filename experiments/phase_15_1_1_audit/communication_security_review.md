# PHASE 15.1.1 — COMMUNICATION & CRYPTOGRAPHIC SECURITY AUDIT

**Project:** Privacy-Preserving Personalized Medical Prediction Using Hybrid Quantum-Classical Federated Learning  
**Audit Phase:** 15.1.1 — Independent Scientific Validation and Correction  
**Module Audited:** Secure Aggregation Protocol (`secure_aggregation.py`, `SecureAggregationV2`, `communication_metrics.csv`)  
**Auditor:** Senior Security Architect, Cryptographic Reviewer, Federated Systems Auditor  
**Date:** November 20, 2026  
**Status:** CODE-VERIFIED & RIGOROUSLY BOUNDED  

---

## 1. EXECUTIVE SUMMARY

This audit provides a formal cryptographic and communication audit of the Secure Aggregation implementation evaluated in Phase 15.1.

### Key Conclusions
1. **Accurate In-Memory Payload Accounting:** The reported upload payload of 3,964 bytes (3.871 KB) and download payload of 3,828 bytes (3.738 KB) per client per round accurately reflect the serialized tensor dimensions of the 957 float32 model parameters and Shamir secret shares.
2. **Distinction Between Simulation and Physical Wire Transmission:** We clearly delineate that reported payload sizes represent **in-memory theoretical payload estimates**, not physical wire-level packet captures over TCP/IP or TLS sockets.
3. **Cryptographic Bounds & Threat Model:** The implemented protocol simulates Bonawitz-style threshold secret sharing ($t=3, n=5$) over Mersenne prime $M_{31} = 2^{31} - 1$. While mathematically sound in demonstrating zero-sum mask cancellation and dropout compensation, it lacks authenticated Diffie-Hellman key exchange, digital signature validation, and symmetric wire encryption. Consequently, any claims of "production-grade cryptographic security" are formally retracted and replaced with an accurate description of an **algorithmic cryptographic simulation**.

---

## 2. DETAILED COMMUNICATION PAYLOAD AUDIT

### 2.1 Theoretical Wire Payload Breakdown
For the 957-parameter `DPHybridQNNNet`, parameters are represented in standard IEEE 754 single-precision floating point (4 bytes per parameter).

| Protocol Message Component | Mathematical Specification | Size Calculation | Bytes | KB |
| :--- | :--- | :--- | :---: | :---: |
| **Raw Model Parameter Delta** ($\Delta \mathbf{w}$) | 957 float32 weights | $957 \times 4$ | 3,828 | 3.738 |
| **Masked Model Vector** ($\mathbf{y}_u$) | 957 float32 masked values | $957 \times 4$ | 3,828 | 3.738 |
| **Private Blinding Seed Shares** ($b_u$) | $n = 5$ Shamir shares (64-bit int) | $5 \times 8$ | 40 | 0.039 |
| **Pairwise Shared Seed Shares** ($s_{u, v}$) | $(n - 1) = 4$ pairs $\times t = 3$ shares (64-bit int) | $4 \times 3 \times 8$ | 96 | 0.094 |
| **Total Upload per Client per Round** | $\mathbf{y}_u + \text{Shares}$ | $3,828 + 40 + 96$ | **3,964** | **3.871** |
| **Total Download per Client per Round** | $\mathbf{w}_{\text{global}}$ (957 float32) | $957 \times 4$ | **3,828** | **3.738** |
| **Per-Round Network Totals (5 Clients)** | Upload: $5 \times 3,964$ / Download: $5 \times 3,828$ | $19,820 \text{ B} / 19,140 \text{ B}$ | **19.35 / 18.69** |

### 2.2 Communication Overhead Calculation
- **Raw Baseline Upload (without SecAgg):** 3,828 bytes
- **SecAgg Upload (with Blinding Shares):** 3,964 bytes
- **Absolute Overhead:** $3,964 - 3,828 = 136$ bytes per client per round
- **Relative Overhead:**
  $$\text{Overhead}_{\%} = \frac{136}{3,828} \times 100\% = \mathbf{3.5528\%} \approx \mathbf{3.56\%}$$
- Across the entire 10-round training execution, a single client uploads a cumulative total of **39.64 KB** and downloads **38.28 KB**.

---

## 3. SIMULATED ESTIMATES VS. PHYSICAL NETWORK TRANSMISSION

It is essential to distinguish between the theoretical payload of serialized tensors and physical wire-level network consumption:

### 3.1 What Was Measured in Phase 15.1
- The execution in `run_experiments.py` occurred inside a single Python process on a local host.
- Messages between simulated clients and the central server were exchanged as in-memory Python dictionaries containing `torch.Tensor` and integer types.
- The reported figures (3.871 KB upload) quantify the exact raw numerical payload size of the protocol vectors.

### 3.2 What Real Network Transmission Adds (Physical Wire Reality)
In a real distributed hospital deployment over public WAN or clinical intranets, physical network transmission incurs additional overheads:
1. **Network Layer Overhead:**
   - IPv4 / IPv6 headers: 20 to 40 bytes per packet.
   - TCP headers and handshake: 20 to 60 bytes per packet, plus SYN/ACK segments.
2. **Transport Layer Security (TLS 1.3):**
   - TLS record framing, sequence numbers, and authentication tags (e.g., AES-GCM-256 MAC): 21 to 29 bytes per record.
   - Initial TLS handshake and X.509 certificate exchange: 3 to 6 KB per client session.
3. **Application Layer & RPC Framing (gRPC / HTTP/2):**
   - Protocol Buffers (protobuf) serialization tags and field encodings: $\sim 5\text{–}10\%$ overhead.
   - HTTP/2 frame headers (HEAD/DATA frames): 9 bytes per frame.
4. **Multi-Round Synchronization Latency:**
   - The Bonawitz Secure Aggregation protocol requires **4 distinct synchronous network round-trips** per federated communication round:
     - **Round 0 (AdvertiseKeys):** Clients publish Diffie-Hellman public keys.
     - **Round 1 (ShareKeys):** Clients exchange encrypted Shamir shares of private seeds via the server.
     - **Round 2 (MaskedInputCollection):** Clients upload masked vectors $\mathbf{y}_u$.
     - **Round 3 (Unmasking):** Surviving clients upload unmasking shares.
   - In cross-hospital WAN networks with round-trip times (RTT) of 50–150 ms, synchronization barriers and handshake latency will dominate total round duration far more than the transmission of a 3.9 KB payload.

---

## 4. CRYPTOGRAPHIC MECHANISM AUDIT

### 4.1 Shamir $(t, n)$ Threshold Secret Sharing
- In `src/privacy/secure_aggregation_v2.py` (`ShamirSecretSharingSimulator`):
  - Threshold: $t = 3$, Total Clients: $n = 5$.
  - Prime Field: $p = 2,147,483,647$ (Mersenne prime $2^{31} - 1$).
  - Secret splitting uses polynomial evaluation: $f(x) = s + a_1 x + a_2 x^2 \pmod p$ with random coefficients $a_1, a_2 \in [1, p-1]$.
  - Secret reconstruction uses Lagrange basis polynomial interpolation at $x = 0$ with modular inverse computed via Fermat's Little Theorem:
    $$L_i(0) = \prod_{j \neq i} \frac{-x_j}{x_i - x_j} \pmod p$$
- **Auditor Verification:**
  - The polynomial degree is strictly $t - 1 = 2$.
  - Any subset of $k < 3$ shares provides zero information regarding the secret in the information-theoretic sense.
  - Reconstruction is exact in the finite field $\mathbb{F}_p$.

### 4.2 Pairwise Additive Zero-Sum Masking
- For each unordered pair of clients $(u, v)$ with $u < v$, a common 31-bit seed $s_{u, v}$ deterministically expands into a Gaussian mask tensor $\mathbf{S}_{u, v} \sim \mathcal{N}(0, 25 \mathbf{I})$:
  - Client $u$ adds $+\mathbf{S}_{u, v}$.
  - Client $v$ subtracts $-\mathbf{S}_{u, v}$.
- When summed across all participating clients $\sum_{u \in \mathcal{U}} \mathbf{y}_u$:
  $$\sum_{u \in \mathcal{U}} \left( \sum_{v > u} \mathbf{S}_{u, v} - \sum_{v < u} \mathbf{S}_{v, u} \right) = \mathbf{0}$$
  All pairwise masks identically cancel to zero.
- Private blinding masks $\mathbf{B}_u$ obfuscate each client's individual update from eavesdroppers. Surviving clients reveal blinding seed shares, enabling the server to subtract $\sum_{u \in \mathcal{U}} \mathbf{B}_u$ in aggregate without learning any individual $\mathbf{B}_u$.

### 4.3 Dropout Handling & Fault Tolerance
- **1 Client Dropout (`client_4`):** Surviving clients $\{1, 2, 3, 5\}$ reveal shares of pairwise seeds $s_{u, 4}$. Server reconstructs orphan masks and cancels them out. Verified in unit tests: Reconstruction RMSE $= 1.29 \times 10^{-6}$.
- **2 Client Dropouts (`client_2`, `client_5`):** Remaining 3 clients meet threshold $t = 3$. Server reconstructs orphan pairwise masks involving clients 2 and 5. Verified in unit tests: Reconstruction RMSE $= 1.06 \times 10^{-6}$.
- **3 Client Dropouts (below threshold $t=3$):** Protocol raises `RuntimeError` and aborts aggregation, preventing unmasking leakage.

---

## 5. THREAT MODEL & SECURITY BOUNDARIES

| Threat Vector | Addressed in Simulation? | Implementation Reality |
| :--- | :---: | :--- |
| **Honest-but-Curious Server** | **Yes** | Server sees only $\mathbf{y}_u$ and aggregate unmasking shares. Cannot decouple individual $\Delta \mathbf{w}_u$. |
| **Colluding Clients ($k \le 2$)** | **Yes** | Information-theoretically secure against up to $t - 1 = 2$ colluding clients. |
| **Colluding Clients ($k \ge 3$)** | **Vulnerable** | Collusion of $t = 3$ clients breaks Shamir secret sharing and exposes private blinding seeds. |
| **Malicious Server (Active)** | **Vulnerable** | Server could falsely declare honest client $u$ dropped to obtain its pairwise shares. (Requires digital signatures to defend). |
| **Man-in-the-Middle (Network)** | **Not Evaluated** | Simulation assumes trusted internal message passing; production requires mTLS and authenticated channels. |

### 5.1 Retraction of "Production-Grade" Cryptographic Claims
The Phase 15.1 codebase implements an **algorithmic simulation** of Secure Aggregation. It does not integrate authenticated Diffie-Hellman key exchanges (e.g., X25519), authenticated encryption with associated data (AEAD, e.g., AES-GCM-256), or public-key digital signatures (e.g., Ed25519). 

Therefore, any terminology characterizing this implementation as "production-grade cryptographic security" is formally retracted. The system is properly designated as a **verified, dropout-resilient in-silico Secure Aggregation simulator**.
