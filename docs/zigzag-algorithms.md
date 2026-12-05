# Zigzag persistence in esphea: algorithms, analyses and complexity

This document explains how esphea builds the zigzag of an evolutionary run and what it computes
from it: the barcode with the causes of births and deaths, the representatives, the H₀ trackers
and the morphism between the union zigzag and the zigzag of every candidate. For each algorithm
it gives the definitions it relies on, pseudocode that follows the implementation, the argument
for its correctness and its cost in big-O notation.

The code it describes:

| Part | Files |
| --- | --- |
| Zigzag of a run (sets, lifespans, causes) | `backend/src/esphea/topology/zigzag.py` |
| Streaming engine | `backend/zzrips/cpp/engine.hpp`, `simplex_store.hpp`, `hash_map.hpp` |
| Vietoris–Rips stream and shortcuts | `backend/zzrips/cpp/rips.hpp`, `kdtree.hpp` |
| Explicit simplices with lifespans | `backend/zzrips/cpp/filtration.hpp` |
| Representatives | `backend/zzrips/src/zzrips/__init__.py`, `_representatives.py` |
| H₀ trackers | `backend/src/esphea/topology/trackers.py` |
| Morphism analysis | `backend/src/esphea/topology/morphism.py` |
| Stored series (Betti numbers, events) | `zigzag_storage.py`, `morphism_storage.py` |

[docs/architecture.md](architecture.md) explains how these analyses are configured, run and
served; [backend/zzrips/README.md](../backend/zzrips/README.md) gives the library's interface and
its measured performance.

## Contents

1. [Definitions](#1-definitions)
2. [The zigzag of an evolutionary run](#2-the-zigzag-of-an-evolutionary-run)
3. [The streaming engine](#3-the-streaming-engine)
4. [The Vietoris–Rips stream and its exact shortcuts](#4-the-vietorisrips-stream-and-its-exact-shortcuts)
5. [Representatives](#5-representatives)
6. [Analyses of the zigzag](#6-analyses-of-the-zigzag)
7. [The morphism analysis](#7-the-morphism-analysis)
8. [Complexity](#8-complexity)
9. [How the claims are checked](#9-how-the-claims-are-checked)
10. [References](#10-references)

---

## 1. Definitions

All homology is over the field $\mathbb{F}_2 = \mathbb{Z}/2$: a chain is a set of simplices, and
adding two chains is their symmetric difference.

**Simplicial complex.** A finite set $K$ of non-empty vertex sets (simplices) closed under taking
non-empty subsets (faces). A $p$-simplex has $p + 1$ vertices; its facets are its $p + 1$ faces of
dimension $p - 1$. $K_p$ is the set of $p$-simplices.

**Chains, boundary, homology.** $C_p(K)$ is the $\mathbb{F}_2$-vector space with basis $K_p$. The
boundary $\partial \sigma$ of a $p$-simplex is the sum of its facets, extended linearly to
$\partial: C_p \to C_{p-1}$; $\partial \circ \partial = 0$. Cycles are $Z_p = \ker \partial_p$,
boundaries $B_p = \operatorname{im} \partial_{p+1} \subseteq Z_p$, and the homology is
$H_p(K) = Z_p / B_p$, of dimension $\beta_p$ (the Betti number). $\beta_0$ counts connected
components, $\beta_1$ independent loops, $\beta_2$ voids.

**Vietoris–Rips complex.** For a finite point set $X \subset \mathbb{R}^m$ and a scale
$\varepsilon \ge 0$, $\mathrm{VR}_\varepsilon(X)$ holds every non-empty $\sigma \subseteq X$ whose
points are pairwise at Euclidean distance at most $\varepsilon$: the cliques of the
$\varepsilon$-graph $G_\varepsilon(X)$. esphea truncates it at dimension $p_{\max} + 1$ to
compute $H_0, \dots, H_{p_{\max}}$. If $X \subseteq Y$ then $\mathrm{VR}_\varepsilon(X)$ is the
subcomplex of $\mathrm{VR}_\varepsilon(Y)$ induced by $X$.

**Zigzag.** A sequence of complexes $K_0 \leftrightarrow K_1 \leftrightarrow \cdots
\leftrightarrow K_{n-1}$ in which every arrow is an inclusion, in either direction
($K_{k-1} \subseteq K_k$, a *forward* arrow, or $K_{k-1} \supseteq K_k$, a *backward* one). The
indices $k$ are the *steps*.

**Zigzag module.** Applying $H_p$ gives vector spaces $V_k = H_p(K_k)$ and linear maps between
consecutive ones, in the direction of the arrows. An *interval module* $\mathbb{I}[b, d)$ has
$\mathbb{F}_2$ on the steps $b, \dots, d - 1$, zero elsewhere, and identities between consecutive
non-zero spaces. Every zigzag module of finite-dimensional spaces is isomorphic to a direct sum
of interval modules, and the multiset of intervals does not depend on the decomposition
(Gabriel's theorem; Carlsson and de Silva, 2010). That multiset is the **barcode**; each interval
is a **bar**.

**Convention.** A bar $[b, d)$ is a class *alive* on the steps $b, \dots, d - 1$; $d = n$ when it is
alive at the end. Its *lifetime* is $d - b$ steps.

**Simplex-wise zigzag and lifespans.** zzrips takes the zigzag as simplices with *lifespans*: a
simplex $\sigma$ with lifespan $[f, \ell]$ is in $K_k$ for $f \le k \le \ell$ (a simplex may have
several disjoint lifespans). A face must be present whenever its coface is. Between steps
$k - 1$ and $k$ the engine first removes the simplices with $\ell = k - 1$, then inserts those with
$f = k$, one at a time. The zigzag actually computed is therefore the simplex-wise zigzag

$$K_{k-1} \supseteq \cdots \supseteq K_{k-1} \cap K_k \subseteq \cdots \subseteq K_k,$$

and the bars are reported on the steps $K_k$ only. A bar that lives only inside one transition
(on no step) is not reported. When every transition only inserts or only removes, as in the
zigzag of a run, this is exactly the barcode of the zigzag of the $K_k$.

**Zigzag representative.** For a bar $[b, d)$, a sequence of $p$-cycles $z_b, \dots, z_{d-1}$ with
$z_k \subseteq K_k$, such that: (i) $z_k$ is not a boundary in $K_k$; (ii) $z_k + z_{k+1}$ is a
boundary in the larger of $K_k, K_{k+1}$; (iii) at the birth, if $K_{b-1} \subseteq K_b$ then
$[z_b]$ is not in the image of $H_p(K_{b-1})$, and if $K_{b-1} \supseteq K_b$ then $z_b$ is a
boundary in $K_{b-1}$ (the class is in the kernel of the backward map); (iv) symmetrically at the
death. These are the conditions the tests check literally, by linear algebra over $\mathbb{F}_2$
(`check_representative` in `backend/zzrips/tests/helpers.py`).

**Morphism of zigzag modules.** Two zigzag modules $U, V$ over the same arrow directions and a
linear map $\varphi_k: U_k \to V_k$ at every step that commutes with the arrows. Kernels, images
and cokernels are taken step by step; each is again a zigzag module with the induced maps, and
has its own barcode.

---

## 2. The zigzag of an evolutionary run

### 2.1 Sets and steps

A run stores, at every generation $t$, the population $P_t$ and the offspring $Q_t$, every
individual with a run-unique id and its objective vector $F(x) \in \mathbb{R}^m$. Selection
picks $P_t$ from $R_t = P_{t-1} \cup Q_t$. The sets form the zigzag of inclusions

$$P_0 \to R_1 \leftarrow P_1 \to R_2 \leftarrow P_2 \to \cdots \leftarrow P_T,$$

numbered by steps: $P_t$ is step $2t$, $R_t$ is step $2t - 1$; there are $n = 2T + 1$ steps. An
individual is present on a contiguous range of steps $[f_i, \ell_i]$:

| Individual | $f_i$ | $\ell_i$ |
| --- | --- | --- |
| in $P_0$ | $0$ | |
| offspring created at $R_t$ | $2t - 1$ | |
| discarded at $R_t$ (parent or offspring) | | $2t - 1$ |
| survives selection at $t$ | | updated to $2t$ |

```text
SEQUENCE-FROM-SNAPSHOTS(snapshots)
  for each generation g in order:
    if g = 0:  for i in P_0:  F[i] <- F(i); first[i] <- 0; last[i] <- 0
    else:
      for i in Q_g:            F[i] <- F(i); first[i] <- 2g - 1
      for i in P_{g-1} ∪ Q_g:  last[i] <- 2g if i survived else 2g - 1
  require: ids contiguous 0..N-1, every generation stored
  return (normalize(F), first, last, T)
```

Cost: $O(\sum_t |R_t|)$ dictionary operations. The normalisation is either none or a fixed
ideal–nadir scaling; a per-generation scaling would break the inclusions and is rejected.

### 2.2 The complexes: `rips` and `union`

At a fixed scale $\varepsilon$, every $P_t$ becomes $\mathrm{VR}_\varepsilon(P_t)$. The complex
taken at $R_t$ (the `middle` setting) is one of:

* `rips`: $C_t = \mathrm{VR}_\varepsilon(R_t)$, every candidate;
* `union`: $W_t = \mathrm{VR}_\varepsilon(P_{t-1} \cup P_t)$, the parents and the survivors.
  It leaves out the *discarded offspring*, the individuals with $f_i = \ell_i = 2t - 1$.

Since $P_{t-1}, P_t \subseteq P_{t-1} \cup P_t \subseteq R_t$ and Rips complexes are induced,
$\mathrm{VR}(P_{t-1}) \subseteq W_t \subseteq C_t \supseteq \mathrm{VR}(P_t)$, and both choices
are zigzags of inclusions. A simplex is present while all its vertices are, so its lifespan is
$[\max_{v} f_v, \min_v \ell_v]$: lifespans of points induce lifespans of simplices, and the whole
zigzag is the input of `zzrips.rips_zigzag(points, first, last, ε, p_max)` (for `union`, without
the discarded offspring).

### 2.3 Causes of births and deaths

Forward arrows only insert (offspring), backward arrows only remove (discarded individuals).
Every endpoint of a bar therefore has a cause, read from its step alone:

| | on an $R$ step ($2t - 1$) | on a $P$ step ($2t$) |
| --- | --- | --- |
| birth at $b$ | **variation** (an insertion created it) | **selection** (a removal created it) |
| death at $d$ | **variation** (an insertion killed it) | **selection** (a removal killed it) |

with `initial` for $b = 0$ and `end` for $d = n$. The interval type in Dionysus' naming is
closed (`c`) at an insertion birth, open (`o`) at a removal birth, open at an insertion death and
closed at a removal death or at the end.

---

## 3. The streaming engine

### 3.1 The problem

A batch zigzag algorithm (FastZigzag of Dey and Hou, used by esphea before zzrips) turns the whole
simplex-wise zigzag of $M$ insertions into an ordinary filtration of about $2M$ simplices and
reduces its boundary matrix. Its memory grows with $M$, the number of simplices of the *whole*
run. For a run of hundreds of generations at a useful scale, $M$ reaches tens of millions while
each step holds a few hundred thousand simplices. zzrips instead follows the approach of
Carlsson, de Silva and Morozov (2009): it walks the zigzag once, holding only the current complex
and a basis adapted to it. Maria and Oudot's streaming algorithm (in GUDHI) also holds only the
current complex. But it treats a removal as a sequence of transpositions that moves the cell to
the end of the filtration, and on Rips zigzags of evolutionary runs it spends most of its time
there. Two properties of the input make the walk of zzrips fast:

1. **Removals are known in advance.** Every simplex arrives with its last step. The engine
   orders simplices by how soon they leave, so the simplex removed next is always the *largest*
   in that order, and finding where it sits in the basis needs no search.
2. **Most top-dimensional simplices are irrelevant.** At useful scales almost every
   $(p_{\max}+1)$-simplex fills a boundary that is already filled; exact certificates (§4.3) skip
   most of them before they reach the engine.

### 3.2 Keys

Every live simplex gets a 64-bit key when it is inserted:

$$\mathrm{key}(\sigma) = (\ell_{\max} - \ell_\sigma) \cdot 2^{43} + \dim\sigma \cdot 2^{40} + \mathrm{ins}(\sigma),$$

where $\ell_{\max} = 2^{20} - 1$ and $\mathrm{ins}$ is a global insertion counter ($< 2^{40}$).
Larger keys leave sooner; among simplices that leave together, higher dimension first, then the
one inserted later. Consequences:

* **(K1)** Entering step $k$, the simplices with $\ell = k - 1$ have the largest keys of the
  complex. Removing them in decreasing key order removes cofaces before faces, and each removed
  simplex has the *largest key of its dimension* at the moment it is removed.
* **(K2)** Among simplices that leave together, pivots follow the insertion order, as in ordinary
  persistence. This tie-break keeps reductions local; the reverse order was measured to be slower
  by an order of magnitude or more on many-objective runs.

A chain is stored as the sorted vector of the keys of its simplices; its **low** is its largest
key, $\mathrm{low}(c) = \max c$.

### 3.3 The basis

For every dimension $p$ the engine keeps a basis of $C_p(K)$ made of three kinds of columns:

| Kind | Content | Role |
| --- | --- | --- |
| **Cycle** $z$ | a $p$-cycle, with an *order* $o(z) \in \mathbb{Z}$ | one per live bar; the classes $[z]$ form a basis of $H_p(K)$ |
| **Boundary** $b$ | $b = \partial c$, paired with a Chain column $c$ of dimension $p+1$ | together they span $B_p(K)$ |
| **Chain** $c$ | a $(p+1)$-chain, paired with its boundary | complements $Z_{p+1}$ in $C_{p+1}$ |

Invariants, maintained by every operation:

* **(B1)** Cycle and Boundary columns of dimension $p$ form a basis of $Z_p(K)$; Boundary
  columns form a basis of $B_p(K)$; every Boundary column equals $\partial$ of its Chain.
* **(B2)** *Echelon form of the cycle space:* the Cycle and Boundary columns of one dimension have
  pairwise distinct lows. A hash map `ez[p]` maps each low to its column.
* **(B3)** *Chains are filed, not reduced:* `chains[p]` maps a key to the list of Chain columns
  whose low is that key. Chains may share lows.
* **(B4)** *Compatibility with the right filtration:* every operation changes the cycle basis
  only by adding a column to a column of *higher* order, where Boundary columns count as lower
  than every Cycle column. New bars born by insertions get the next order above all others
  (`top`), bars born by removals the next order below all others (`bottom`).

(B4) is what makes the bars correct: it is the invariant of the right-filtration algorithm of
Carlsson, de Silva and Morozov, in which the ordered basis is compatible with the flag of
subspaces of classes that survive to the right. Under (B4), a death at an insertion must kill the
class of highest order in the expansion of $[\partial\sigma]$, and a death at a removal the class of
lowest order among those whose cycles contain $\sigma$.

**Why a removal needs no search.** By (K1) the removed $p$-simplex $\sigma$ has the largest key of
dimension $p$. Any column that contains $\sigma$ therefore has $\sigma$ as its low. By (B2) at most
one Cycle-or-Boundary column has that low, found in `ez[p]` in $O(1)$ expected time, and the
Chain columns that contain $\sigma$ are exactly the list `chains[p][key(σ)]`. Chains need no
echelon form, which would cascade additions through them.

### 3.4 Settling a column into the echelon form

```text
SETTLE(p, x)                         ▷ x: a Cycle or Boundary column of dimension p, not filed
  loop:
    w <- ez[p].find(low(x))
    if w = NONE:  ez[p][low(x)] <- x;  return
    decide which of x, w receives the other (only a lower column may be given, (B4)):
      both Cycle           → the higher order receives
      one Cycle            → the Cycle receives (a Boundary is below every Cycle)
      both Boundary        → the one whose chain has the larger low receives
    if x receives:  x <- x + w          (and chain(x) += chain(w) if both are Boundaries)
    else:           ez[p][low(x)] <- x; w <- w + x (chains likewise); x <- w
    ▷ in both cases the column still moving has a strictly smaller low
```

When a Cycle column receives another Cycle column, its class changes; the engine records the
event $(k, \text{receiver}, \text{giver})$ for the representatives (§5). Termination: the low of
the moving column strictly decreases, so the loop runs at most $|K_p|$ times.

### 3.5 Insertion

```text
INSERT(σ, p, last, k)                ▷ all facets of σ are present and leave no earlier
  file σ in the simplex store with key(σ); append it to bucket[last]
  r <- ∂σ (sorted keys of the facets)
  J <- ∅ (Cycle columns used);  B <- ∅ (Boundary columns used)
  while r ≠ 0:                           ▷ ∂σ is a cycle: by (B1) it reduces to 0
    c <- ez[p-1].find(low(r));  r <- r + c
    add c to J if c is a Cycle, else to B
  ▷ now ∂σ = Σ_{j∈J} z_j + Σ_{b∈B} b
  if J ≠ ∅:                              ▷ DEATH: [∂σ] = Σ_{j∈J}[z_j] ≠ 0
    y <- the column of J with the highest order
    record events (y receives every other column of J); end the bar of y at step k
    replace y by a Boundary column ∂σ paired with the Chain column {σ}
    SETTLE(p-1, that Boundary)
  else:                                  ▷ BIRTH: ∂σ bounds, so σ + Σ_{b∈B} chain(b) is a cycle
    z <- σ + Σ_{b∈B} chain(b)
    if p = top dimension and low(z) = key(σ):  FORGET σ  (§4.3)
    else: new Cycle column z with order ++top; if p ≤ p_max a bar is born; SETTLE(p, z)
```

Replacing the dying $y$ by $\partial\sigma$ is a valid change of basis because $y$ has coefficient
one in $\partial\sigma = y + \sum_{j \ne y} z_j + \sum b$, and it adds only columns of lower order
to $y$'s slot, as (B4) requires. It also keeps Boundary columns as short as boundaries of single
simplices, with the one-simplex chain $\{\sigma\}$.

### 3.6 Removal

```text
REMOVE(σ, p, k)                      ▷ all cofaces of σ are already removed; σ has max key in dim p
  H <- chains[p][key(σ)]                 ▷ the Chain columns that contain σ
  z <- ez[p].find(key(σ))
  if z ≠ NONE:                           ▷ σ lies on a cycle (never on a boundary: no cofaces)
    for c in H:  c <- c + z               ▷ removes σ from c; ∂(c + z) = ∂c, refile c by its new low
    unfile z; end the bar of z at step k  ▷ DEATH by removal
  else if H ≠ ∅:                         ▷ BIRTH by removal: ∂c stops bounding
    c0 <- the shortest chain of H;  b0 <- ∂c0
    for c in H \ {c0}:  c <- c + c0;  ∂c <- ∂c + b0;  unfile ∂c   ▷ σ leaves every other chain
    drop c0; b0 becomes a Cycle column with order --bottom; a bar is born
    SETTLE(p-1, ∂c) for every boundary changed above
  else: error ("a removed simplex is in no column")
  remove σ from the simplex store
```

In the birth case every $\partial c$ with $c \in H$ is the same class in $K \setminus \sigma$ (their
differences are boundaries of chains without $\sigma$), so any of them can represent the new bar;
the shortest chain keeps the additions small.

### 3.7 Steps, bars and stored output

```text
ZIGZAG(stream of transitions)
  for k = 0 .. n-1:
    if k > 0:  for σ in bucket[k-1] in decreasing key order: REMOVE(σ, dim σ, k)
    for σ with first = k, faces before cofaces:              INSERT(σ, dim σ, last(σ), k)
    END-STEP(k):
      MAYBE-REBUILD()                                        ▷ §3.8
      number the bars born in this transition that are still alive (birth = k)
      snapshot the cycles of the tracked bars that changed   ▷ §5
      check the memory budget
  every bar still alive gets death = n
```

A bar born and killed inside one transition is never numbered nor stored. In dense Rips zigzags
such bars outnumber the reported ones by two orders of magnitude, and storing them once filled
the memory budget.

### 3.8 Amortised rebuilds of the boundaries

When a class dies by a removal, the chains that contain the removed simplex receive its cycle.
Over many steps chains accumulate cycles, grow long, and every addition that touches them
becomes slower (an order of magnitude after a few dozen generations of a dense run). But Boundary
and Chain columns carry no bar: *any* basis of $B_p$ with chains is valid. So from time to time
they are recomputed from scratch.

```text
MAYBE-REBUILD()
  W  <- entries visited by reductions since the last rebuild
  E  <- |K| · (cost per simplex of the last rebuild + 32)      ▷ estimated cost of a rebuild
  if W ≥ ρ · E  (ρ = 4):  REBUILD();  record its cost per simplex

REBUILD()
  drop every Boundary and Chain column
  for σ in K by (dimension, insertion order), dim σ ≥ 1:
    reduce ∂σ against the new Boundary columns only
    if it does not vanish: new Boundary (reduced ∂σ) with Chain (σ + chains used); file both
  for z in Cycle columns by increasing order:  SETTLE(dim z, z)
```

Correctness: the new Boundary columns span $B_p(K)$ again, the Cycle columns together with them
still span $Z_p(K)$, and Cycle columns only receive Boundaries (class unchanged) or Cycles of
lower order (recorded as events), so bars and (B4) are unchanged. The trigger depends only on the
operations, so the two passes of the representatives rebuild at the same moments.

### 3.9 Explicit simplices

`zzrips.zigzag(simplices, first, last)` feeds the same engine from a list: it validates the
lifespans (faces present whenever their cofaces are), sorts the simplices by first step and then
dimension, and runs the loop of §3.7. A simplex may come back after it left: it is a new live
simplex with a new key.

---

## 4. The Vietoris–Rips stream and its exact shortcuts

### 4.1 Maintaining the ε-graph

The stream keeps the live points, their sorted adjacency lists in $G_\varepsilon$ and a kd-tree.

```text
RIPS-STREAM(points, first, last, ε, top)          ▷ top = p_max + 1
  for k = 0 .. n-1:
    if k > 0:
      engine removes the simplices with last = k-1      ▷ §3.6
      for u live with last[u] = k-1: drop u from the adjacency of its neighbours
    if points enter at k (set A_k):
      add A_k to the live points; rebuild the kd-tree over them
      for v in A_k: N(v) <- live points within ε of v (radius query); add v to N(u) for old u
      ENUMERATE-NEW-CLIQUES(A_k) into batch[1..top]
      for d = 1..top, for σ in batch[d] in order:
        if σ already present (inserted with a face): skip
        if d < top and INSERT-WITH-COFACE(σ): continue  ▷ §4.3
        if d = top and CERTIFIED(σ): skip                ▷ §4.3
        engine.INSERT(σ, d, min_{v∈σ} last[v], k)
    END-STEP(k)
```

### 4.2 Enumerating the new simplices

The simplices that appear at step $k$ are the cliques of $G_\varepsilon$ that contain at least one
entering point. Each is found exactly once, from its smallest entering point $v$ (its *anchor*):
the other vertices are neighbours of $v$ that are old or larger than $v$.

```text
ENUMERATE-NEW-CLIQUES(A_k)
  for v in A_k in increasing id:
    engine.INSERT({v}, 0, last[v], k)
    cand <- [u in N(v) : u old or u > v]      (sorted)
    EXTEND([v], cand)

EXTEND(clique, cand)                           ▷ cand: common neighbours that may extend it
  for i, u in enumerate(cand):
    emit sorted(clique + u) into batch[|clique|]
    if |clique| < top:
      next <- cand[i+1 ..] ∩ N(u)              (merge of sorted lists)
      if next ≠ ∅: EXTEND(clique + u, next)
```

Every clique $\sigma \ni v$ whose other vertices are old or larger than $v$ is emitted once, in
lexicographic order of (anchor, other vertices). Edges are processed before triangles, triangles
before tetrahedra, so faces always precede cofaces.

### 4.3 Exact shortcuts

None of the three rules changes the barcode in dimensions $0..p_{\max}$; the tests compare every
barcode with and without them, and with Dionysus.

**Elementary expansion (`insert_pair`).** Let $\sigma$ be a new $d$-simplex, $d < $ top, and $x$ a
live point adjacent to all of $\sigma$ such that every facet of $\tau = \sigma \cup \{x\}$ other
than $\sigma$ is present. Then $\sigma$ is a free face of $\tau$ and inserting both is a homotopy
equivalence. Inserted one after the other, $\sigma$ would create a cycle $z$ of top order and $\tau$
would kill it at once (it is the highest-order cycle in the expansion of $\partial\tau$, the only
one containing $\sigma$). The engine does the net effect directly:

```text
INSERT-PAIR(σ, τ)
  file σ and τ; new Boundary ∂τ paired with Chain {τ}; SETTLE(d, ∂τ)
```

One settling instead of a reduction, a birth and a death; up to 64 failed candidates $x$ are tried.

**Cone certificate.** A top simplex $t$ may be left out if a live point $x$, adjacent to all of
$t$, with $\ell_x \ge \ell_t$, has every cone simplex $x * f$ ($f$ a facet of $t$) either present
or processed before $t$. Over $\mathbb{F}_2$,

$$\partial t = \sum_{f \text{ facet of } t} \partial(x * f),$$

because $\partial(x * t) = t + \sum_f x * f$ and $\partial\partial = 0$. Every $x * f$ is present on
the whole life of $t$ (its vertices are live from step $k$ and leave no earlier than $t$). By
induction on the processing order, each $x * f$ was kept, or was itself left out with $\partial(x*f)$
bounding in the kept simplices during its life. Hence $\partial t$ bounds in the kept complex $K'$
at every step of $t$'s life, so $B_{\text{top}-1}(K') = B_{\text{top}-1}(K)$, and $H_q(K') = H_q(K)$
for every $q < $ top, naturally in the inclusions. The processing order is checked without
search: simplices with no entering point come from earlier steps; the others follow the batch
order of §4.2 (anchor, then the remaining vertices).

**Forgetting.** A top simplex $\sigma$ whose insertion is a birth creates the cycle
$z = \sigma + \sum_{b \in B} \mathrm{chain}(b)$. If $\mathrm{low}(z) = \mathrm{key}(\sigma)$,
every other simplex of $z$ leaves no earlier than $\sigma$, so $\partial\sigma = \partial(z + \sigma)$
bounds in the other simplices during the whole life of $\sigma$. Leaving $\sigma$ out changes only
$H_{\text{top}}$, which is not reported. The engine drops it right after the reduction; a cheaper
pre-check ($\mathrm{key}(\sigma) > \max_b \mathrm{low}(\mathrm{chain}(b))$) avoids even building $z$.

---

## 5. Representatives

The cycle of a bar's column is a cycle of the right class at every step *except* when it receives
the cycle of a bar of lower order (§3.4, §3.5): its class changes, and condition (ii) of §1 fails
across that step. The fix rewrites the past of the receiver: if at step $k$ the column of bar $r$
received the column of bar $g$, then on the steps before $k$ where both are alive, $r$'s cycles
receive $g$'s cycles. The junction then holds, and at a birth of $g$ by a removal it still holds
because $g$'s cycle is a boundary in the larger complex. A bar that dies by an insertion takes the
cycles of the other bars of the class that dies in the same way.

Three phases:

```text
REPRESENTATIVES(zigzag, wanted bars)
  1. first pass: run the zigzag recording events (k, receiver, giver);
     events only between bars already numbered (born before k)
  2. PLAN: walk the events backwards
       until[b] <- +∞ for the wanted bars, -1 for the others
       for (k, r, g) from the last event to the first:
         lo <- max(birth r, birth g);  hi <- min(k-1, until[r])
         if lo ≤ hi:  until[g] <- max(until[g], hi);  keep rewrite (r, g, lo, hi)
       ▷ an event matters only where its receiver is needed; its giver is then needed there
  3. second pass: track the bars of `until`; at the end of every step, snapshot each tracked
     cycle that changed → piecewise-constant histories (start, end, cycle)
     apply the kept rewrites in chronological order:  r(t) += g(t) for t in lo..hi
```

Applying the rewrites in chronological order gives each receiver the giver's history as it was
at the time of the event, which depends only on earlier events; that is why the plan can keep
only the rewrites reachable backwards from the wanted bars.

---

## 6. Analyses of the zigzag

### 6.1 Zigzag analysis (`kind: zigzag`)

Per scale and dimension it stores the bars $(p, b, d)$ with their causes (§2.3), and derives:

* **Betti numbers per step:** $\beta_p(K_k) = \#\{\text{bars } [b,d) : b \le k < d\}$, computed
  with a difference array: $+1$ at $b$, $-1$ at $d$, prefix sums. $O(B + n)$ for $B$ bars.
* **Events per generation:** births and deaths counted by cause and by generation
  $\lceil k / 2 \rceil$ of their step. They satisfy, for instance,
  $\beta(R_t) = \beta(P_{t-1}) + \text{births}_{\text{var}}(t) - \text{deaths}_{\text{var}}(t)$.
* **Representatives** of the longest bars per dimension (alive on at least two steps), mapped
  back to individual ids. For $H_0$ a representative is a vertex; the API expands it to its
  $\varepsilon$-connected niche by a graph search (`epsilon_components`).

### 6.2 H₀ trackers (baselines)

A niche is a connected component of $G_\varepsilon$ at a step. Trackers link components of
consecutive steps through shared individuals and decide locally which bar continues; they are
stored beside the zigzag $H_0$ barcode to compare with it.

```text
TRACK-EVERY-STEP(components of every step, rule at splits)          ▷ t1 (largest), t1o (oldest)
  alive <- a bar per component of step 0, keyed (birth step, smallest id)
  for k = 1 .. n-1:
    if k is an R step:                   ▷ previous ⊆ current: components appear or merge
      for every current component c with previous components O(c):
        O(c) = ∅ → new bar born at k
        else     → the eldest bar of O(c) continues (elder rule); the others die at k
    else:                                ▷ current ⊆ previous: components vanish or split
      for every previous component p with fragments F(p):
        F(p) = ∅ → its bar dies at k
        else     → one fragment keeps the bar (largest, or holding the oldest individual);
                   the other fragments start bars at k
  bars still alive end at n

TRACK-POPULATIONS(components of P_0, P_1, ...)                        ▷ t2
  for every P_t: match its components to those of P_{t-1} through shared survivors,
  largest first; each previous bar continues in at most one component (the eldest free one);
  unmatched previous bars die at 2t, unmatched components start bars at 2t
```

The *agreement* of a tracker is the share of zigzag bars it reproduces with the same
(birth, death), by step or by generation (each bar used once).

---

## 7. The morphism analysis

### 7.1 The question

The two complexes at $R_t$ are nested, $W_t \subseteq C_t$, and both zigzags share
$\mathrm{VR}(P_t)$. The inclusions commute, so they induce a morphism of zigzag modules

$$\varphi:\quad \bigl(H(P_{t-1}) \to H(W_t) \leftarrow H(P_t)\bigr) \Longrightarrow
\bigl(H(P_{t-1}) \to H(C_t) \leftarrow H(P_t)\bigr),$$

the identity on every $P_t$ and $\varphi_t: H(W_t) \to H(C_t)$ on every $R_t$. It separates what
selection keeps from what the discarded offspring do:

* $\ker \varphi_t$: classes of the parents and survivors that the discarded offspring fill or join
  (a hole they cover, two niches they bridge);
* $\operatorname{coker} \varphi_t$: classes that exist only with the discarded offspring;
* $\operatorname{im} \varphi$: the structure both views share, followed across generations.

Computing three barcodes of three modules separately would not do: the image module is not the
homology of any complex. One zigzag of complexes gives all of them.

### 7.2 The diamond zigzag

$$Z:\quad \cdots\ \mathrm{VR}(P_{t-1}) \to W_t \to C_t \leftarrow W_t \leftarrow \mathrm{VR}(P_t) \to W_{t+1} \to \cdots$$

with $W_t$ at steps $4t - 3$ and $4t - 1$, $C_t$ at $4t - 2$, $P_t$ at $4t$; $4T + 1$ steps. It is the
Rips zigzag of the *same individuals* with other lifespans:

| Individual | original $[f, \ell]$ | in $Z$ |
| --- | --- | --- |
| step $2t$ ($P_t$) | | $4t$ |
| offspring created at $R_t$ and kept | $f = 2t - 1$ | $f_Z = 4t - 3$ (first copy of $W_t$) |
| parent discarded at $R_t$ | $\ell = 2t - 1$ | $\ell_Z = 4t - 1$ (second copy of $W_t$) |
| offspring discarded at once | $f = \ell = 2t - 1$ | $f_Z = \ell_Z = 4t - 2$ ($C_t$ only) |

```text
DIAMOND-LIFESPANS(first, last)
  discarded <- (first = last) and first odd
  first_Z <- 2·first - 1 if first odd else 2·first
  last_Z  <- 2·last + 1  if last odd  else 2·last
  where discarded: first_Z <- 2·first; last_Z <- 2·last
```

Check at step $4t - 3$: present are $P_{t-1}$ (they leave at $4t - 1$ at the earliest) and the kept
offspring of $t$; that is $P_{t-1} \cup P_t$, so the complex is $W_t$. At $4t - 2$ the discarded
offspring are added: $R_t$, so $C_t$. At $4t - 1$ they are gone: $W_t$ again. At $4t$ the discarded
parents are gone: $P_t$. Every transition only inserts or only removes.

### 7.3 Why one zigzag suffices

**Lemma 1 (diamond).** Let $a = 4t - 3$, $c = 4t - 2$, $b = 4t - 1$. In the barcode of $H_p(Z)$,
every bar that contains $c$ either contains both $a$ and $b$, or is the one-step bar $[c, c + 1)$.

*Proof.* Fix an interval decomposition $H_p(Z) \cong \bigoplus_I \mathbb{I}_I$, with $e_I$ the
generator of $\mathbb{I}_I$ at $c$ for $I \ni c$. The arrow $a \to c$ is a direct sum of the maps
of the summands, each an isomorphism (when $I \ni a, c$) or zero, so its image is
$\operatorname{span}\{e_I : I \ni a, c\}$; likewise the image of $b \to c$ is
$\operatorname{span}\{e_I : I \ni b, c\}$. Both arrows are the same map $\varphi_t$ out of the same
space $H_p(W_t)$, so the two images are the same subspace of $H_p(C_t)$. Two spans of subsets of
one basis coincide only if the subsets do: $\{I \ni a, c\} = \{I \ni b, c\}$. A bar through $c$ thus
contains $a$ if and only if it contains $b$, and one that contains neither is $[c, c + 1)$. ∎

**Corollary 2 (pointwise counts).** At generation $t$, with bars of $Z$ in dimension $p$:

* $\operatorname{rank} \varphi_t = \#\{\text{bars} \supseteq [a, b]\}$;
* $\dim \operatorname{coker} \varphi_t = \#\{\text{bars } [c, c+1)\}$;
* $\dim \ker \varphi_t = \#\{\text{bars whose last step is } a\}$ (they die entering $C_t$)
  $= \#\{\text{bars born at } b\}$;
* $\dim\bigl(\operatorname{im}(H(P_{t-1}) \to H(W_t)) \cap \ker\varphi_t\bigr) = \#\{\text{bars
  ending at } a \text{ that contain } 4t - 4\}$ (`kernel_parents`), and symmetrically
  $\dim\bigl(\operatorname{im}(H(P_t) \to H(W_t)) \cap \ker\varphi_t\bigr) = \#\{\text{bars born at
  } b \text{ that contain } 4t\}$ (`kernel_survivors`).

*Proof.* Each map in the decomposition is a direct sum of isomorphisms and zeros, so kernels and
images of single arrows are spans of subsets of the basis $\{e_I\}$, and so are their
intersections. Reading off which $I$ lie in each span gives the counts; the first three also
use Lemma 1. ∎

The last two are basis-free quantities: how much of the kernel consists of features of the
parents, and how much of features the survivors carry on.

**Proposition 3 (restriction).** Restricting $Z$ to its even steps ($P_t$ at $4t$, $C_t$ at
$4t - 2$) composes the arrows $P_{t-1} \to W_t \to C_t$ and $C_t \leftarrow W_t \leftarrow P_t$
into the inclusions of the candidate zigzag. Composition along arrows of one direction sends an
interval module to an interval module or to zero, so the restricted bars of $Z$ are the barcode of
$H(P) \to H(C) \leftarrow H(P)$. In original steps (where $Z$'s step $2j$ is step $j$), a bar
$[b, d)$ of $Z$ becomes $[\lceil b/2 \rceil, \lfloor (d-1)/2 \rfloor + 1)$ when that range is not
empty.

**Proposition 4 (image).** The restricted bars without the one-step bars $[c, c+1)$ are the
barcode of $\operatorname{im}\varphi$.

*Proof.* Let $U$ be the sum of the summands of the restricted module that are not $[c, c+1)$. At
$P_t$, $U$ is all of $H(P_t)$, as is $\operatorname{im}\varphi$ there ($\varphi$ is the identity).
At $C_t$, by Lemma 1 $U$ is $\operatorname{span}\{e_I : I \ni a, c\}$, the image of $\varphi_t$.
So $U = \operatorname{im}\varphi$ as submodules (the maps are the restrictions of the same
inclusion-induced maps), and $U$ is a direct sum of the intervals it was built from. ∎

$\operatorname{im}\varphi$ is a quotient of the union module and a submodule of the candidate
module. Kernel and cokernel vanish on every $P_t$, so they never have bars longer than one step:
what the discarded offspring do shows up as one-generation kernel and cokernel classes, and as
union bars split in the image. The union barcode itself is *not* a restriction of $Z$ (its two
copies of $W_t$ are joined only through $C_t$), so it is computed by its own zigzag.

### 7.4 The algorithm

```text
COMPUTE-MORPHISM(sequence, ε, p_max)
  (f_Z, ℓ_Z) <- DIAMOND-LIFESPANS(first, last)
  Z  <- zzrips.rips_zigzag(points, f_Z, ℓ_Z, ε, p_max, n_steps = 4T+1)
  U  <- zzrips.rips_zigzag(points without discarded offspring, first, last, ε, p_max)
  (b', d', meets) <- restriction of the bars of Z to even steps        ▷ Prop. 3
  lone  <- bars of Z with b ≡ 2 (mod 4) and d = b + 1                  ▷ [C_t, C_t]
  bars[union] <- U;  bars[rips] <- (b', d')[meets];  bars[image] <- (b', d')[meets ∧ ¬lone]
  pointwise <- POINTWISE-COUNTS(Z)

POINTWISE-COUNTS(Z)                                                    ▷ per dimension p
  cover <- number of bars of Z alive at every step (difference array)
  β_P[t] <- cover[4t];  β_W[t] <- cover[4t-3];  β_C[t] <- cover[4t-2]
  for every bar [b, d):
    if d ≡ 2 (mod 4):  kernel[(d+2)/4] += 1;  if b ≤ d-2: kernel_parents[(d+2)/4] += 1
    if b ≡ 3 (mod 4) and d > b+1:  kernel_survivors[(b+1)/4] += 1
    if b ≡ 2 (mod 4) and d = b+1:  cokernel[(b+2)/4] += 1
  rank <- β_W - kernel                       (0 at generation 0, where only β_P is defined)
```

**Summaries.** Over generations $1..T$: kernel share $\sum_t \dim\ker\varphi_t / \sum_t
\beta(W_t)$, cokernel share $\sum_t \dim\operatorname{coker}\varphi_t / \sum_t \beta(C_t)$, share
of the kernel made of features of the parents, mean rank, kernel and cokernel per generation;
for each of the three barcodes, the number of bars, of long bars and their mean and longest
lifetime. Across the runs of a batch, quartiles per generation; between experiments, the spread
of the per-run totals of kernel and cokernel.

---

## 8. Complexity

### 8.1 Notation

| Symbol | Meaning |
| --- | --- |
| $N$ | individuals of the run; $T$ generations; $n = 2T + 1$ steps |
| $m$ | number of objectives (dimension of the points) |
| $L_k$, $A_k$ | live points at step $k$, points entering at $k$ |
| $\Delta$ | largest degree in $G_\varepsilon$ of a live point |
| $q = p_{\max} + 1$ | top simplex dimension ($\le 3$ in esphea, $\le 4$ in zzrips) |
| $S$ | largest number of simplices held by the engine at once (`max_live_simplices`) |
| $M$ | simplices inserted over the whole zigzag (each lifespan once; `simplices`) |
| $\Sigma$ | simplices of the Rips zigzag before the shortcuts (`simplices + certified + forgotten`) |
| $\mathcal{A}$, $\lambda$ | column additions performed (`column_additions`), longest column (`max_column`) |
| $B$ | number of reported bars |

The counters in parentheses are returned in `Barcode.stats`, so every bound below can be
evaluated on a real run. Hash maps are open-addressing with linear probing; their operations are
$O(1)$ expected and are counted as such.

### 8.2 The engine

A column is a sorted key vector, so adding two columns costs $O(|x| + |y|) = O(\lambda)$, and
$\lambda \le S$.

| Operation | Bound | Why |
| --- | --- | --- |
| store a simplex, find its facets | $O(q^2)$ expected | $q + 1$ facets, each hashed on $\le q$ vertices |
| reduce $\partial\sigma$ (insertion) | $O(r \lambda)$, $r \le S$ | each step removes the current low, which strictly decreases |
| sum of the chains used | $O(\ell \log \ell)$, $\ell$ total length | concatenate, sort, keep odd multiplicities |
| SETTLE | $O(s \lambda)$, $s \le S$ | the moving column's low strictly decreases |
| removal, death case | $O(h \lambda)$ | $h = $ chains containing $\sigma$, one addition each |
| removal, birth case | $O(h \lambda + \sum_{i<h} s_i \lambda)$ | $h - 1$ chain and boundary additions, then $h - 1$ settlings |

Worst case per operation: $O(S^2)$ for an insertion, $O(hS^2) \subseteq O(S^3)$ for a removal
($h \le S$). Over the zigzag:

$$T_{\text{engine}} = O\bigl(\mathcal{A}\,\lambda + M q^2\bigr) \text{ expected},
\qquad \mathcal{A} = O(M S^2) \text{ in the worst case.}$$

This worst case is that of matrix reduction (ordinary persistence is cubic in the number of
simplices, and dense zigzag algorithms are $O(M^\omega)$ at best; Milosavljević, Morozov and
Škraba, 2011). What makes the engine fast is that $\mathcal{A}/M$ and $\lambda$ stay small in
practice: removals cost no search (§3.3), deaths by insertion leave one-simplex chains, and the
insertion tie-break keeps pivots local. Both grow steeply near the percolation scale of the
complexes, more so with many objectives, which is where the measured times grow (README of
zzrips).

**Rebuilds.** One rebuild is a reduction of the current complex: $O(S^2\lambda)$ worst case,
measured as $R$ entries visited. It is triggered once the reductions since the last rebuild
visited at least $\rho = 4$ times the estimated cost of a rebuild, so, as long as the estimate
(the cost per simplex of the previous rebuild) is accurate, rebuilds add at most a fraction
$1/\rho$ of the reduction work, plus $O(1)$ per step for the test. At most one rebuild runs per
step.

**Memory.** The engine holds one column per live simplex (the columns of dimension $p$ are a
basis of $C_p$), the store ($O(q)$ words per simplex), the hash maps and the bars:

$$\text{memory} = O\Bigl(S\,q + \sum_{\text{columns}} |\text{column}| + B\Bigr) \subseteq O(S\lambda + B),$$

independent of $M$ and of the number of steps, except for the bars. A batch algorithm holds the
whole filtration of $\approx 2M$ simplices and its reduced matrix, $\Omega(M)$ at least. The
largest benchmark case that Dionysus completes is an NSGA-III run with 10 objectives: H₂ with
the union complex, $M = 8.0$ M. There the engine needed 528 MiB, against 3.8 GiB for
Dionysus' fast zigzag. FastZigzag's reference implementation, the other batch engine, did not
finish within 30 minutes. See the
[benchmark README](../backend/zzrips/benchmarks/compare/README.md).

### 8.3 The Rips stream

Per step $k$:

| Part | Bound |
| --- | --- |
| kd-tree build over the live points | $O(m L_k \log L_k)$ (spread over $m$ coordinates and a median split per node) |
| radius queries of the entering points | $O(m\,|A_k|\,L_k)$ worst; close to $O(m\,|A_k|(\log L_k + \Delta))$ in low $m$ |
| adjacency updates | $O(\sum_{v \in A_k} \Delta \log \Delta)$ to insert and re-sort; dropping a point $u$ costs $O(\sum_{w \sim u} \deg w)$ |
| clique enumeration | $O(\Sigma_k^{\text{new}} \cdot \Delta)$: one sorted intersection per emitted clique |
| shortcuts per new simplex | $O(\Delta\, q \log\Delta + 64\, q^2)$: candidates $x$ with $q$ binary searches, at most 64 full checks |
| scans of the live points (leaving points, sizes) | $O(L_k)$ |

with $\Sigma_k^{\text{new}} \le |A_k| \sum_{j=1}^{q} \binom{\Delta}{j} = O(|A_k| \Delta^q)$, the
simplices that appear at step $k$. kd-trees degrade towards a linear scan as $m$ grows, which is
why the query bound is stated for the worst case; with many objectives the number of simplices,
not the queries, dominates. Summed over the run, the stream costs

$$O\Bigl(\sum_k m L_k \log L_k + m\,N \max_k L_k + \Sigma\,\Delta\,q\log\Delta\Bigr),$$

and the batch of new simplices of one step, $O(q\,\Sigma_k^{\text{new}})$ words, is the only
memory beyond the engine and the graph ($O(\sum_v \deg v)$).

### 8.4 Representatives

Two passes of the engine (the first with events, the second with tracking), so twice
$T_{\text{engine}}$ plus:

* events: at most one per Cycle–Cycle addition, $E \le \mathcal{A}$, plan $O(E)$;
* snapshots: $O\bigl(\sum_{\text{tracked } r} c_r\,\lambda_r\,q\bigr)$ for $c_r$ steps on which
  bar $r$'s cycle changed and $\lambda_r$ its length;
* rewrites: each needed rewrite $(r, g, lo, hi)$ costs $O\bigl((\pi_r + \pi_g)(\log \pi_g +
  \lambda_r + \lambda_g)\bigr)$ for $\pi$ pieces of the histories (one symmetric difference of
  cycles per piece). The plan keeps only the rewrites reachable backwards from the wanted bars,
  with their step ranges, so the work and the snapshots grow with the bars that are wanted (and
  those they depend on), not with every basis change of the run.

### 8.5 Whole analyses

| Analysis | Cost |
| --- | --- |
| zigzag (`rips` or `union`) | one Rips stream + engine; with representatives, two |
| Betti numbers per step, events per generation | $O(B + n)$ per scale and dimension |
| H₀ trackers | per step: $\varepsilon$-pairs with a kd-tree and connected components, $O(m L_k \log L_k + E_k)$ with $E_k$ edges; linking, $O(L_k \log L_k)$, plus $O(L_k)$ per fragment for the key of a new bar and the `t1o` rule |
| morphism | the diamond zigzag + the union zigzag; restriction and pointwise counts $O(B_Z + T)$ |

For the morphism, the diamond zigzag has $4T + 1$ steps but *the same simplices* as the candidate
zigzag: every point has one lifespan in $Z$, so does every simplex, and the complexes of $Z$ are
those of the candidate zigzag plus their subcomplexes $W_t$. $M_Z = M_C$, $S_Z = S_C$, and the
engine work is that of the candidate zigzag up to the different order of the operations. The union
zigzag is smaller ($W_t \subseteq C_t$). A morphism analysis therefore costs about one candidate
zigzag plus one union zigzag per scale, and its memory is that of the larger one, since they run
one after the other.

---

## 9. How the claims are checked

| Claim | Test |
| --- | --- |
| Bars equal Dionysus' fast zigzag (with and without shortcuts, explicit simplices) | `zzrips/tests/test_barcode.py::test_agrees_with_dionysus`, `test_larger_clouds_agree_with_dionysus` |
| Rebuilds change nothing (rebuild at every step) | `test_rebuilding_the_boundaries_at_every_step_changes_nothing` |
| Shortcuts are taken and change nothing | `test_shortcuts_are_taken_and_change_nothing` |
| Only bars alive on some step are stored; events only between numbered bars | `test_only_bars_alive_on_some_step_are_kept` |
| Representatives satisfy (i)–(iv) of §1, also with rebuilds and few tracked bars | `zzrips/tests/test_representatives.py` (linear algebra over $\mathbb{F}_2$) |
| The rewrite plan keeps only the needed rewrites | `test_rewrite_plan_keeps_only_the_needed_rewrites` |
| Betti numbers of the zigzag equal Ripser's on every set; causes follow the arrows | `backend/tests/topology/test_zigzag.py::test_bars_alive_at_each_step_match_the_homology_of_that_step`, `test_causes_follow_the_arrows` |
| The two zigzags of a morphism are the union and the candidate zigzags | `backend/tests/topology/test_morphism.py::test_the_two_zigzags_are_the_union_and_the_rips_zigzags` |
| Lemma 1 on the computed bars | `test_bars_through_the_candidates_hold_both_copies_of_the_union` |
| Corollary 2: Betti numbers by Ripser, rank by brute-force components, kernel and cokernel by the filtration $W_t \subseteq C_t$ | `test_pointwise_dimensions_are_those_of_the_complexes_and_of_the_map` |
| Proposition 4: image = candidate bars minus the cokernel; image at $P_t$ and $R_t$ | `test_the_image_is_the_rips_barcode_without_the_cokernel` |

Beyond the test suite, zzrips gave the same barcodes as Dionysus on the 184 run–scale–complex
cases of the stored study runs.

---

## 10. References

* G. Carlsson and V. de Silva. Zigzag persistence. *Foundations of Computational Mathematics*
  10(4), 2010.
* G. Carlsson, V. de Silva and D. Morozov. Zigzag persistent homology and real-valued functions.
  *SoCG* 2009. (The right-filtration algorithm, §3.3.)
* T. K. Dey and T. Hou. Fast computation of zigzag persistence. *ESA* 2022. (FastZigzag, the
  batch algorithm of Dionysus, §3.1.)
* C. Maria and S. Y. Oudot. Zigzag persistence via reflections and transpositions. *SODA* 2015.
  (The streaming algorithm of GUDHI, §3.1.)
* T. K. Dey and C. Xin. Unfolding of zigzag modules (arXiv:2403.08110), and Y. Hiraoka,
  K. Nakashima, I. Obayashi and C. Xu, courses and tours of zigzag modules (arXiv:2310.03649):
  related constructions to the diamond of §7.2, which compute ranks and multiplicities rather
  than the image barcode of a morphism.
* N. Milosavljević, D. Morozov and P. Škraba. Zigzag persistent homology in matrix
  multiplication time. *SoCG* 2011.
* H. Edelsbrunner, D. Letscher and A. Zomorodian. Topological persistence and simplification.
  *Discrete & Computational Geometry* 28, 2002. (Elder rule of the trackers.)
* P.-T. Bremer et al. Interactive exploration and analysis of large-scale simulations using
  topology-based data segmentation. *IEEE TVCG* 17(9), 2011. (Tracking graphs.)
