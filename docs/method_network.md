# Network layer: method notes

## Geometry
Nodes live in the hyperbolic plane H² (curvature −1), in native polar coordinates (r, θ).

    cosh d = cosh(r₁ − r₂) + 2 sinh r₁ sinh r₂ sin²(Δθ/2)

For large radii, d ≈ r₁ + r₂ + 2 ln sin(Δθ/2): radius acts as popularity (hubs have small r), and angle acts as similarity.

## Fitting coordinates from distances
Minimise Σ (d_H²(i, j) − D_ij)² over all pairs in all distance tables.

1. **Initial radii** come from the additive model D_ij + 2 ln 2 ≈ r_i + r_j.
2. **Initial angles** come from the 2 leading non-trivial eigenvectors of a normalised distance-kernel affinity.
3. **Angular grid search**: nodes of one type share no distance term, so with the other types fixed, each node's best angle (out of 360) is found exactly. This alternates over types for 4 sweeps.
4. **L-BFGS** refines all r and θ with an analytic gradient (checked against finite differences in the tests).
5. Several restarts are run and the best is kept.

**Identifiability.** With one bipartite table, only r_metabolite + r_lipid is well determined, so the mean radius of each type is split equally. Adding the protein tables (a triangle of types) removes this ambiguity.

**Dimension.** If the original embedding had D > 2, the 2-D fit is a projection. Scoring always uses the original tables.

## Modules
K-means on (cos θ, sin θ). k is chosen by silhouette or set by hand after looking at the angle histogram. The modules are renumbered counter-clockwise (M1 … Mk).

**Validation:** build a graph from the closest q-quantile of pairs, weighted by the popularity–similarity connection probability p = 1 / (1 + exp((d − R) / 2T)), and run Louvain. Then measure the share of community nodes that fall inside one angular module.

## Planned use in scoring (milestone 3)
For patient protein z-scores z_p, the inferred activity of lipid or metabolite j is

    s_j = Σ_p w_jp z_p / Σ_p w_jp,   w_jp = exp(−(D_jp − min_p D_jp) / τ), over the k nearest proteins

Module score = mean s_j within the module. Dysregulation index = Σ_j h_j |s_j| / Σ_j h_j, with hub weight h_j = exp(−(r_j − r_min) / 2).
