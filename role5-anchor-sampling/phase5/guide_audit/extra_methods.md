# Three additional anchor samplers

The implementation uses the same finite candidate positions and paired unit surface normals as the four original methods. All three selectors return exactly \(K\) distinct row indices. The following rules and constants were fixed before comparing their neural test results. The frozen implementation is [extra_samplers.py](extra_samplers.py).

## K-medoids

The objective is \(\sum_{i=1}^{L}\min_{a\in A}\|p_i-p_a\|_2\), with every medoid \(a\) an actual candidate row. Initialize \(K\) distinct medoid indices uniformly without replacement using the run seed. Assign each candidate to a nearest current medoid. If medoids coincide, each first retains its own row at zero cost. In each cluster, compute the Euclidean distance sum from every member to all cluster members and move to the member with the smallest sum. Ties with the previous medoid retain the previous medoid. A two-point cluster therefore keeps its previous medoid. Stop when the medoids cease changing or after six updates.

Each fixed-partition update weakly decreases the objective, and the subsequent nearest-medoid reassignment can only lower it further. The iteration cap controls computation. The final medoids need not be globally optimal. This is alternating assignment and exact within-cluster medoid update. Its objective is the sum of distances, whereas FPS targets the largest uncovered distance. The original D² alternative performs k-means++ seeding without medoid updates.

## Curvature-weighted sampling

For each candidate \(i\), select its 16 nearest other rows, or all other rows if fewer are available. Let \(u_i\) denote its normalized normal. Estimate local normal-line variation per unit distance using

$$
c_i = \sqrt{\frac{\sum_{j\in N_i} [1-(u_i^\top u_j)^2]}
                       {\sum_{j\in N_i}\|p_i-p_j\|_2^2}} .
$$

Coincident neighborhoods with zero denominator receive score zero. Tiny squared sines below \(10^{-12}\) are suppressed as roundoff. For a nonzero total score, use first-draw probabilities \(w_i=0.2/L+0.8c_i/\sum_j c_j\). Draw \(K\) indices without replacement using the fixed weights renormalized on the remaining rows. Completely flat data fall back to uniform weights. The positive uniform component gives flat patches a chance to receive anchors. The \(w_i\) are not inclusion probabilities for the entire size-\(K\) sample.

The squared dot product makes the score invariant to independently flipping input normals. The proxy measures changes in normal *lines* among nearby samples. Triangle edges, sampling density and neighbors on a different nearby sheet can influence it. It is not an estimate or a certified upper bound on the principal curvatures in the smooth-surface error proof.

## Spatial block projection \(k\)-DPP

This method samples exactly from a specified finite-rank projection DPP. Its block-diagonal kernel prescribes local counts. Evidence for this kernel cannot be transferred to a global RBF-kernel DPP. Projection DPPs with a rank-\(K\) marginal kernel produce exactly \(K\) items. [Kulesza and Taskar, *Determinantal Point Processes for Machine Learning*, §§2 and 5](https://arxiv.org/abs/1207.6083)

Start with all candidates and quota \(K\). For a block of \(m\) rows with quota \(q>2\), sort on the Cartesian coordinate axis of largest observed range. Split its quota into \(q_\ell=\lfloor q/2\rfloor\) and \(q-q_\ell\), assigning the first \(\lfloor m q_\ell/q\rfloor\) sorted rows to the left child. Tied ranges use the first coordinate axis and equal coordinates retain their existing order. Repeat until each block has quota one or two. When the parent has \(m\ge q\), each child contains at least its quota of rows.

For a one-point quota, take \(V_b\) to be a single normalized constant column. For quota two, let \(t\) be the centered, unit-length column of local coordinates along the widest Cartesian axis. Use the centered local row-order column if all positions coincide. Set \(V_b=[\boldsymbol1/\sqrt m,\ t]\). The columns are orthonormal. The block kernel \(\Pi_b=V_bV_b^\top\) is symmetric, PSD and idempotent. The full kernel \(\Pi=\bigoplus_b\Pi_b\) is a rank-\(K\) projection. For an unordered \(K\)-subset \(S\), its probability is \(\det(\Pi_{S,S})\). The probabilities sum to one by Cauchy–Binet.

The determinant is zero unless each block contributes its quota. On that support it factors across blocks. A rank-one block selects one row uniformly. In a rank-two block the probability of the unordered pair \(\{i,j\}\) is \((t_i-t_j)^2/m\). The implementation draws the first row with probability \((1/m+t_i^2)/2\). For a given \(i\), it draws \(j\) proportional to \((t_i-t_j)^2\). Since \(\sum_j(t_i-t_j)^2=1+m t_i^2\), summing the two possible draw orders recovers the determinant probability exactly. The kernel discourages close coordinates within a block. Different blocks draw independently with their respective fixed quotas. A close pair straddling a block boundary receives no cross-block repulsion.

## Checks

On a seven-row example at \(K=3\), all 35 subset probabilities computed from determinants match the sampling law to floating-point precision. An additional 8,192 seeded draws check both complete subsets and single-row marginals against the exact law. Separate checks exercise a genuine medoid objective decrease, flat-surface fallback, independent flips of normals, duplicate positions and the budget endpoints \(K=1\) and \(K=L\). Run the following from the phase directory. [Verification record](extra_sampler_checks.json)

~~~bash
python -B guide_audit/verify_extra_samplers.py
~~~
