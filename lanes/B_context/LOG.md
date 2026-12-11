# B_context experiment log

| exp | change | OOF macro-F1 | notes | decision |
|---|---|---|---|---|
| e01_base | LGBM (lr.05, 600 rounds, balanced) on 125 lane-B feats: vessels/registry/port_calls/licence/zones/ports + starter motion | 0.3431 | sanc .327 mpa .302 unlic .181 at_anchor .677 | keep (baseline) |
| e02_sectorfix | sector ids by formula (generator grid extends beyond sectors.csv: AS3-7, BB0--1...) + licence ping counts; lr .08/350 | 0.3443 (nested class-w tuned 0.3536) | unlic .185 mpa .308 | keep |
| e02 + postproc | per-class multiplicative weights, coord ascent, nested 4-fold tune -> 5th | 0.3536 | rendezvous .23->.30, rescue .14->.25, drifting .34->.23 | keep |
| e03_ownerTE | + OOF (nested) owner target encoding, 18 cols | 0.3432 (nested 0.3521) | no gain; owners are ~260 big mixed fleets + singletons | drop |
| e04_shiftdrop | AV: train-vs-test AUC .999 driven by reporting rate (gap_max_h, msg_per_h...) + class mix (length) + depth. Dropped msg_per_h,n_msgs,gap_med_min,gap_max_h,n_gap_2h,depth_med; added gap_max_rel, gap_frac_time_big, n_gap_rel6 | 0.3412 argmax / 0.3630 nested-tuned | identity .00->.10 (noise), rescue .33 | keep (shift-robust, no loss). Exported as official outputs |

## Findings so far (rules)
- Sector ids follow formula REG<floor((lat-8)/2)>-<floor((lon-lon0)/2)>, lon0=60 AS / 80 BB; licences reference sectors outside sectors.csv.
- Licences look generated from each ship's visited sectors (+neighbours); gear is one per ship.
- mpa_fishing rule: short (<80 m) vessel whose FIRST ping is within 5 km of / inside a protected zone -> 121 ships, 85% mpa (precision ~= 1 - label noise), recall only 19%. Other mpa ships are indistinguishable from trawl-licensed trawlers (AUC .62).
- unlicensed_fishing: in slow trawl-licensed template, any fishing ping in a sector without licence: 13.1% of unlicensed vs ~4.5% others. Dates/gear give no signal. AUC vs licensed trawling .56 -> essentially weakly imprinted.
- sanctions_tanker among tanker-type: has_imo=0 -> 92% sanctions (n=12); flag changes >=3 -> 75-89%; name changes >=2 -> 63-100%; sog mean 8-9 kn -> 66%. Registry-only AUC .63.
- Kinematic templates are shared across trawling/longlining/research/mpa/unlicensed/going_dark/catch (A's finding confirmed with side tables: within trawl-licensed slow fishers, trawling/longlining/research are indistinguishable on all side tables too).
| rules | rule overrides (mpa zone-start, sanctions no-IMO/flag>=3/name>=2, unlicensed ns7-in-unlicensed-sector) on top of e04 nested | 0.3627-0.3639 | all within +-0.001: the model already captures every rule (93-100% of rule ships already predicted) | drop (no override) |
| e05_reg | LGBM lr .03, 700 rounds, mcs 60, ff .5, l2 5 | 0.3473 argmax / 0.3585 nested | argmax better, nested noisier | keep for blend |
| b45 | mean(e04,e05) | 0.3439 / 0.3628 nested | ~= e04 | neutral |
| drift-vs-current | cog-current angle, sog/current ratio for slow classes | n/a | uniform (median 90 deg) for all labels -> no signal | drop |
| mpa zone-proximity (monitor idea) | frac of fishing pings within X km of zone (X=0..40), short vessels NOT starting near zone | AUC mpa vs other fishers 0.494-0.504 for all X | zero signal outside zone-start subgroup; existing zone_fish_frac/zone_hours/near5 kept | no new feats |
| e06_cat | CatBoost depth 6, lr .08, 800 it, balanced weights, +vtype/lic-gear one-hots | 0.3192 argmax / 0.3624 nested | calibrated differently; tanker .50 rendezvous .34 | keep for blend |
| b456 | mean(e04 LGBM, e05 reg-LGBM, e06 CatBoost) | 0.3482 argmax / 0.3608 nested / 0.3692 in-sample tuned | most stable (best argmax and in-sample) | KEEP as official output (submissions/B_0.3608.csv) |
| e07_BplusA (info for monitor) | LGBM on B feats (SHIFT dropped) + A_kinematics features_train (263 cols), lr .05/450, mcs 40, ff .5 | 0.3514 argmax / 0.3676 nested / 0.3757 in-sample | identity .14 unlic .23 purse .74; +0.007 over B-only, +0.007 over A-only (0.3602) | cross-lane merge, NOT official B output (runs/e07_BplusA/) |

## Conclusion
Gains have plateaued: e04/e05/e06/blends all land at 0.360-0.363 nested. Main limit: within shared motion templates, labels are close to random with respect to every side table (AUC 0.49-0.51, e.g. trawling vs longlining among trawl-licensed slow fishers). Side tables carry signal only for: licence gear (longline vs purse_seine vs trawl templates), the mpa zone-start subset, the unlicensed sector-violation subset, sanctions registry (no IMO / flag & name changes), and vessel type. State -> DONE.
