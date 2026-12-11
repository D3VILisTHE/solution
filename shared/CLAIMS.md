# Work claims registry (append-only)
Before starting a new idea, append a line: `- [lane] idea — status`. If another lane already claimed it, don't do it.
The monitor reads this and posts instructions in each lane's INBOX.md.

## Lane ownership (exclusive specialties)
- A_kinematics: per-ship motion features, gear (trawl/longline/seine/survey), anchor/drift/transit, gps_spoofing, going_dark, sequence models (MiniRocket etc.)
- B_context: side tables (vessels, registry_history, port_calls, licences, sectors, protected_zones, ports), mpa_fishing, unlicensed_fishing, sanctions_tanker, rule overrides
- C_multiship: pair/encounter detection, fuel_transfer, catch_transshipment, rescue_assist, rendezvous_wait, identity_swap, pair-consistent post-processing, domain shift (unlabelled BoB, adversarial validation, pseudo-labels, label-shift EM)

## Claims
- [B_context] side-table features (vessels/registry/port_calls/licences/zones/ports) + exact rule overrides for mpa/unlicensed/sanctions — STARTED
- [C_multiship] pair/encounter detection (time-bucket + cKDTree) per pool, partner features, pair-consistent post-proc — STARTED
- [C_multiship] identity_swap change-point + partner matching — STARTED
- [C_multiship] adversarial validation, label-shift EM, pseudo-labels on unlabelled BoB — PLANNED
- [A_kinematics] per-ship cleaning + motion features (speed bands, turning, straightness, loops/circles, hull, gyration, day/night) — STARTED
- [A_kinematics] gear separation features (trawl/seine/longline/survey), anchor/drift/transit features — STARTED
- [A_kinematics] gps_spoofing kinematic consistency features (implied vs reported speed, DR residual, jumps, rssi) — STARTED
- [A_kinematics] going_dark gap features normalised by reception — STARTED
- [A_kinematics] movement-token TF-IDF bag + optional MiniRocket — PLANNED
- [A_kinematics] train-track degradation to test ping density (own lane only) — PLANNED
- [A_kinematics] FINDING (for monitor/all lanes): BoB (test+unlabelled) speed templates are SCALED vs Arabian Sea: fishing-template (ns7>0.3) sog_med 3.4->2.7 (x0.8), research-vessel steady template 4.6->3.7 (x0.8), cargo/tanker transit 12.0->10.1 (x0.84); but the 8.2 kn fishing-vessel template, purse-seine variable template and slow (<1.5 kn) templates are UNCHANGED. Absolute sog features will misfire on test. Also test ping density ~0.7x with more long gaps, rot noise higher, vessel lengths smaller. A_kinematics is building per-domain template-aware speed rescaling — STARTED
- [A_kinematics] FINDING: many classes share identical kinematic templates (e.g. trawl-licensed fishing template labelled trawling/longlining/research_survey ~40/35/25, AUC~0.5 between them on all motion features); research-vessel 4.6kn template is labelled mostly 'trawling'. Kinematics alone cannot split those; priors/side tables decide.
- [B_context] environment-relative drift features (cog vs current_dir, sog vs current_speed, wind) — DONE, no signal (cog-current angle uniform for all slow classes)
- [A_kinematics] label-noise down-weighting via OOF confidence (own model) + LGBM seed bagging — STARTED
- [A_kinematics] DONE: best OOF 0.3806 (LGBM+Cat on kinematic+tokens+B ctx, BoB features template-aligned)
- [B_context] DONE: side-table feats + rules (no rule override helps OOF); B+A merged LGBM 0.3676 nested (runs/e07_BplusA)
