# Ambiguity register — 2026-10-06

## User-selectable Chapter 2 HoD — 2026-11-06

User requested abs(current-previous). The Chapter 2 YAML now selects
`absolute_difference_divide_255_before_fcm`; change only `variant.policies.hod`
to `signed_eq2_2_divide_255_before_fcm` to retain signs. Status: user-authorized
variant; A01 remains conflicting relative to sources. Float subtraction precedes
abs. This policy controls training, prediction and FCM range checks/diagnostics,
and is persisted with checkpoints. Existing signed checkpoints keep their saved
policy; retrain to change a learned model. This supersedes signed-default prose
in earlier reports, without claiming source parity.


## Chapter 2 alignment V9 — rule domain = intersection of two prisms — 2026-11-09

Supersedes the V8 geometry below. Source: user GeoGebra construction
https://www.geogebra.org/3d/yvzsmuys, exported to
paper/user_joint_fcm/geogebra_luat_hinh_thang.txt (sha256 afbbc59e…ab66, 62
objects). The user stated this is the correct construction. V_j = P_X ∩ P_H,
P_X = {0<=z<=mu_X(y)} (amplitude figure swept along HoD), P_H = {0<=z<=mu_H(x)};
equivalently conv(base [a',d']x[a,d] at z=0, core [b',c']x[b,c] at z=1), and
membership = min(mu_X, mu_H). Status: verified against the user's construction
(the GeoGebra solid equals four_point_rules.domain; height equals min on 4,000
random points). V8 anchors x0=a'-|a'|, y0=a-|a| are removed: they made face
heights mix the two channels (e.g. v1100 at (0.08,0.20): V8 0.6523, V9 0.1289).
Flat rule: a=d or a'=d', membership min on the line, no exterior transfer
(assumed, unchanged policy). Step 4.1 transfer, Eqs 2.13-2.14 and Adam are
unchanged. Variant user_abcd_thesis_chapter2_v9; V8 checkpoints no longer load.
Details: docs/chapter2_alignment_report.md section 0.

## Chapter 2 alignment V8 — 2026-11-05

Superseded for geometry by V9 above. Supersedes V7 below. User confirmed: abcd keeps abc meanings; each channel forms
a line, triangle or trapezoid; v plays b's role (V_j). V8 keeps a<=b<=c<=d without
widening, anchors faces at x0=a'-|a'|, y0=a-|a| (assumed; V7 lost corner A in
45/45 rules) and handles zero-volume rules. Details: docs/chapter2_alignment_report.md.
User set adam_alpha=1e-3 in configs/thesis_chapter2.yaml, a deliberate deviation from the
printed 1e-4 of Algorithm 2.1; CHAPTER2_TRAINING_DEFAULTS keeps the printed value.

## Chapter 2 alignment V7 — 2026-11-05

Added user_abcd_thesis_chapter2_v7, default of run_upgraded_model.py. Verified
against printed numbers: Eqs2.13-2.14 form, Algorithm 2.1 update, pentagonal
height at b=c, shared delta=3 (16/18 printed values). Assumed: v=V_j, ABCD
plateau extension, per-pixel delta, h/h_prime objectives, zero-membership
persistence, FIFO cap, box after Adam. A01, B04 stay conflicting. Printed
example values after U(1) are not reproducible. Scope, lines, measured results
and open items: docs/chapter2_alignment_report.md. No parity claimed.

## User signed preprocessing — 2026-11-04

Default fcm_abcd now selects user_abcd_joint_fcm_signed_v6. Supplied p37
Eqs2.1-2.2 explicitly require RGB weights (.2126,.7152,.0722) and signed
current-minus-previous. Both are verified for this requested interpretation;
the historical A01 source conflict remains. FCM uses raw grayscale units,
amplitude [0,255], signed HoD [-255,255]. Post-FCM /255 coordinate adapter,
ABCD/review/optimizer and feedback policies remain assumed. Source image/hash:
paper/user_joint_fcm/manifest.json; scope: docs/signed_preprocessing.md.
V5 checkpoints retain absolute HoD and their original scale; no silent migration.


## User joint FCM adapter — 2026-11-04

Implemented user_abcd_joint_fcm_v5 from supplied Step2/Fig2.2/Eqs2.3-2.6 p39.
Joint U/V arithmetic and center-norm stopping verified against the images.
Defaults, seed initialization, absolute HoD, pair schedule, U-weighted ABCD
bridge and argmax support remain assumed. Zero-distance still fails explicitly
(B08). Source image hashes: paper/user_joint_fcm/manifest.json. Scope and
commands: docs/joint_fcm_abcd.md. Default run_upgraded_model.py now selects V5;
V4/checkpoints preserve their old identity. Full audited blockers remain.

## User ABCD extension — 2026-10-28

User supplied a handwritten four-boundary formula and explicitly delegated
reasonable configuration choices. Added `user_abcd_fwadam_v4`: paired eight
boundaries, triangular/trapezoidal channels, exact min-membership polyhedron,
four coefficients per channel, FWADAM+ explicit-policy training and checkpoints.
F01 (quantile/tail interpretation), F02 (documented numerical degeneracy),
F03 (joint geometry), F04 (four-coefficient inference/review) are **assumed**.
Source image/hash, formulas, defaults and scope: `docs/four_point_variant.md`.
No A/B blocker below is resolved by this user-requested extension.

Cập nhật triển khai 06/10/2026: người dùng đã yêu cầu và chọn bản thực nghiệm chạy hoàn chỉnh với quy ước được ghi rõ. Mode `documented_variant` nay có train/checkpoint/forecast/backtest/run thực sự; đặc tả tại `docs/variant_spec.md`, cấu hình tại `configs/variant.yaml`. Các blocker nguồn dưới đây vẫn áp dụng cho tái hiện đúng bài báo trong mode `audited`; chúng không được đổi thành verified nhờ bản thực nghiệm. Kết quả test mới xem `outputs/variant_validation_tests.xml`.


Sources: Adaptive DOI 10.1109/ACCESS.2023.3268059 (18 pages) and supplied full reference [27], DOI 10.1007/s00521-022-07928-5 (30 pages). Page numbers are printed pages. Rendered equations were inspected in addition to text. Verified kernels do not imply a verified full model.

|ID|Status|Evidence and decision|
|---|---|---|
|A01|conflicting|Adaptive Eq.(1) p.39337 is signed; Tables1–3 p.39341 equal absolute differences. [27] Eq.(4) is signed but Appendix B p.4541 also gives positive values for decreases. Separate signed/absolute kernels, no pipeline default.|
|A02|conflicting|Full thesis p.110/PDF124 specifies per-image mean/std. Both printed statistics pp.120-121/PDF134-135 match ddof=1 (.291,.232); ddof=0 gives (.290,.231). Explicit thesis_example_sample_std implemented; general ddof convention inferred/assumed, sigma0 unresolved. No min-max or clipping. Scale remains255.|
|A03|missing|General h*exp(j*omega) definitions do not give an unambiguous Adaptive Gaussian-to-phase mapping. [27] uses paired triangular coordinates. No invented 2pi factor.|
|A04|missing|Adaptive p.39339 ternary search accepts a key; selecting the key is unspecified. Lookup kernel normalizes midFirst/midSecond aliases and uses integer division only.|
|A05|conflicting|Full thesis pp.111-113 prose groups fuzzified values; Fig4.7 p.123/PDF137 histogram axis shows raw grayscale25..225. Labels/U/key selection cannot be uniquely reconstructed. Explicit-region generator retained; initial FCM is not a replacement for Adaptive histogram.|
|A06|conflicting|Adaptive Eq.(14) has d, (16)–(17) omit it. Reference kernel uses outward unit normals and n.x+d<=tol. Declared mathematical correction, not author parity.|
|A07|conflicting|Adaptive p.39340 self-ratios sum to4 for merge and2 for each drop parameter condition when nonzero. Cannot pass epsilon_R=.5. Literal diagnostic retained. No guessed q denominators.|
|A08|verified|Boundary labels resolved by user thesis summary p.22/PDF24 and full thesis p.117/PDF131: c_new,cprime_new and six arithmetic means. Adaptive printed duplicate labels retained as source conflict. arithmetic_boundary_merge implemented; automatic merge still blocked by A07/A09/B10.|
|A09|missing|Step5.2 missing high-overlap false-parameter behavior and ambiguous AND/OR drop precedence. Truth table compares both parses. Only low/low keep enabled; zero-volume unresolved.|
|A10|conflicting|Eqs.(9),(10) repeat g2/f2 limits: zero literal integrals. Correction to playbook: Eq.(13) DOES show absolute bars in supplied PDF7; no missing-bar ambiguity remains.|
|A11|conflicting|Adaptive Eq.(13) uses base*height despite sloping-domain figures. [27] p.4544 supplies base/apex; that pyramid has base*height/3. Adaptive mapping still B03.|
|A12|conflicting|Region1 b,bprime=(.185,.185) conflicts with final tuple; cprime=.778 versus.788. All printed values retained separately, no sorting or silent repair.|
|A13|conflicting|Printed ratios .074,.157; actual denominators produce .072727,.151724; voxel denominators .073640,.157143. Both imply keep at.8; measured Adaptive volumes absent.|
|A14|conflicting|Full [27] now available and read: Eqs12–19, Table3, AppendixA/B. Arithmetic kernels implemented; full training remains blocked by B01–B12, not missing PDF.|
|A15|conflicting|User thesis summary pp.18-19/PDF20-21 explicitly describes newly observed testing frames and current-minus-previous phase, supporting observed-stream inputs. [27] p.4535 describes recursive predictions. Exact Adaptive retraining/update cadence and Appendix B temporal alignment remain unresolved; see B10/B12.|
|A16|missing|Adaptive p.39344 reports >12000 images,500x500,30min,3 regions,70/30; no file/timestamp manifest or exact split. NOAA reference vs US Navy prose. Original data absent.|
|B01|conflicting|[27] Eq.(3) inverse intensity-difference*distance kappa plus sum(kappa)=1 lacks normalization procedure and singularity handling. Implement explicit weighted reduction and literal inverse diagnostic.|
|B02|conflicting|[27] Eqs9,11 compare HoD with b, not bprime, as do Adaptive5,7. Appendix values do not resolve notation. Thresholds must be explicit.|
|B03|conflicting|[27] p.4544 lists A=(0,a,0),Aprime=(aprime,0,0),Cprime=(cprime,0,0),B=(bprime,b,0),C=(0,c,0),apex=(bprime,b,1), base order A,Aprime,Cprime,B,C. Implement this reference domain with x=HoD,y=amplitude. Adaptive Eq3 has x=Gaussian amplitude,y=Gaussian HoD and conflicting tuples; no implicit swap or enlargement of Omega.|
|B04|conflicting|Full thesis p.52/PDF66 describes region1 OAA-prime multiplication; outer-region division; search interval[1,255]. Implemented explicit-factor two-region transform and literal-search diagnostic. Synthetic counterexample: xy=(.75,.75), boundaries=(.2,.5,.8,.1,.3,.5), factor5 valid but literal search converges near255 with point outside. Negative/zero updates incomplete. Inheritance to Co-Spatial explicitly supported p.77/PDF91; automatic valid factor selection still unresolved.|
|B05|missing|Table3 step10 needs a constrained argmin but complete feasible domain and oracle for alpha,beta,h,gamma absent. An unconstrained linear objective is generally unbounded. Step12 accepts supplied s only.|
|B06|conflicting|Table3 for t=1 then t=t+1, previous-state availability, gamma inclusion vs fallback selection and max-similarity branch unclear. omega_min update frequency unspecified. v=0 makes inverse root singular. Explicit-t moment/update kernels reject v<=0.|
|B07|conflicting|Eq21 p.4533 repeats k across nested sums, numerator k=1..4 vs denominator k=1..1, unequal group dimensions/scalar-diagonal interpretation unclear; delta=0 singular. Eq22 abs differences implemented; complete P withheld.|
|B08|conflicting|Full thesis p.39/PDF53 supports center-norm<=epsilon OR cap; pp.89-90/PDF103-104 return last U then updated V. Fixed extra final U update. pp.75,86/PDF89,100 support per-image FCM and N10/Z4/dr.5 sample example (validation overlaps training). Named example-frame-count policy resolves endpoint-count conflict explicitly; fractional stride/tail and zero-distance/random initialization still unspecified.|
|B09|conflicting|[27] Eq20 and AppendixA use sqrt(SSE), without1/n, labeled RMSE; AppendixA changes target time in one line. Literal norm and derivative tested separately from standard RMSE. Full model gradient not claimed.|
|B10|missing|Full thesis p.92/PDF106 explicitly carries parameters across Co-Spatial samples; implemented with caller-supplied equal-count rule permutation and fixed pixel indexing. Automatic correspondence, changed rule-count migration, Adaptive pair order/recompute schedule and coefficient propagation after merge remain unspecified.|
|B11|missing|Historical saved API responses report404 for both printed author repositories. Not a fresh Internet verification. No author commit/trace or verified baselines available;404 does not prove a repository never existed.|
|B12|conflicting|[27] p.4542 pairs Im1 with HoD1=Im2-Im1 from p.4541. Using that to predict Im2 would leak future input. Our feature contract current/current-previous is causal; original alignment needs resolution.|

No permission is needed for independent components. Scientific blockers require author code, errata or other explicit evidence, not implementation guesses.

## Experiment-report extension — 2026-10-07

Added measured per-image/per-horizon RMSE/R², supplementary MAE/bias/PSNR/change-mask RMSE, persistence comparison, recursive step timings, rule-update counts, rolling observed cutoffs, multi-dataset suite, strict external prediction import, and exploratory ANOVA/Bonferroni. Policies and commands: `docs/experiment_reporting.md`. Reported paper tables from rendered Adaptive pp.39345-39347 are kept separate from measurements. These additions do not resolve A01–A16/B01–B12 or certify author parity. Original baseline implementations/runtime scopes remain missing; statistical reports fail closed for insufficient/incomplete/degenerate or duplicated datasets.

## Source-supported upgrade — 2026-10-07

Read the complete 27-page user-supplied thesis summary; rendered formula/diagram PDF pages14,17,18,19,21,22,23,24. Supplementary full-thesis formula pages93,95,131 were also inspected. Hashes/ranges: `paper/supplementary_source_manifest.json`; conclusions: `docs/thesis_summary_review.md`.

Connected explicit-input FCM initialization, all six alpha-dependent boundaries, unshared pixel beta and bias, h/hprime=(1,2,1), pentagonal firing -> inference, spatial block reduction and original-scale reconstruction. Added named thesis exterior-division policy with caller-provided factors; no automatic factor selection. Added explicit region/U/key rule construction, arithmetic boundary merge, shared-grid volume certification against caller-supplied actual volumes, selected-vector FWADAM+ arithmetic with supplied P/oracle, and cosine/threshold diagnostics.

These are component implementations with scope checks, not a full Adaptive trainer. Corrections to halfspaces and pyramid volume remain conflicting with literal source. Full FWADAM+, automatic histogram and automatic review/synthesis remain guarded. `run_model.py` and `run_experiments.py` default to audited component validation; the previous runnable experiment requires `--mode documented_variant`. See `docs/paper_upgrade.md`. No previous 60-frame result was relabeled or replaced.

## Full user thesis review — 2026-10-08

Read the algorithm/worked-example sections of the user's 164-page full thesis and inspected formula/figure renders. Exact hash, reading scope and PDF pages: `paper/supplementary_source_manifest.json:user_full_thesis`. New findings supersede the earlier statement that no exterior-factor search/Co-Spatial inheritance source existed: p.52 does give a search, but its literal predicate fails a reproducible counterexample; p.77 explicitly gives inheritance.

Implemented and tested: corrected FCM return stage/stop; per-image rule collection; explicit inter-sample parameter inheritance; source example windows; named Gaussian estimation; gamma=.5 initialization; odd paper blocks; inner/outer exterior transforms; literal-search diagnostic. Source page references and remaining limitations: `docs/full_thesis_review.md`. The new diagnostics do not certify full model readiness or author parity.

## Dataset integration — 2026-10-08

Added selectable experimental preset `thesis_integrated_v2` and `run_upgraded_model.py`. This now executes corrected per-image FCM, source Gaussian statistics, source weighted boundaries, reference27 pentagonal geometry, source inner/outer transform, source sample-window selection, certified shared-grid diagnostics and arithmetic merged boundaries during dataset training/forecasting. Actual call counts/checkpoint roundtrips are tested and exported. Explicit per-pixel ray factors, seeded initial centers, raw histogram/product U/key choices, review/coefficient migration, sample-tail policy and degenerate handling remain assumed. Full FWADAM+, per-pixel beta/alpha learning, source kappa/block reconstruction and Adaptive Gaussian-domain mapping remain unintegrated. Audited guards remain in place. Scope: `docs/thesis_integrated_run.md`; preset: `configs/thesis_integrated.yaml`.


## Boundary numerical correction — 2026-10-08

Reproduced a B04 crash from the user's 525-frame checkpoint during recursive
forecasting: base-plane residual 3.3726e-11 passed contains(tolerance=1e-10),
but division by face nz=.00820096 produced height -4.11245e-9 and failed an
inconsistent height tolerance. interior_vertical_firing now first validates
z=0 with the existing unit-plane distance tolerance 1e-10 and removes only
negative RHS within that tolerance before dividing. Real exterior points still
raise B04. This is an explicit A06 numerical boundary policy, not a resolution
of source exterior-factor selection B04 or full-model fidelity.


## Executable FWADAM+ policy — 2026-10-10

Added thesis_fwadam_plus_explicit_v3, now the run_upgraded_model.py default.
Source Fig3.3/Eqs3.19-3.21 was visually rechecked. Runtime executes cosine
selection, source moments, an explicit group-delta penalty, linear box oracle
and source step12, with declared projection/zero-moment conventions. B05-B07
remain assumed/conflicting, not verified: see docs/fwadam_run.md for exact
formula and deviation policies. No BoxMoment fallback is used. Dataset adapter
still learns shared beta/h/hprime/gamma only; alpha/per-pixel beta are not
claimed implemented. Previous v2 runs/checkpoints retain their identity.
