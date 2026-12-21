# The Dimension Limit for the Number of Nash Equilibria in Gaussian Bimatrix Games

**Work in progress.** This text is still being revised. The latest version is always in this repository: check here for updates.

Tohid Atashbar. Version 1.0, 18 December 2026. Not yet peer reviewed.
DOI: https://doi.org/10.5281/zenodo.25400153 (all versions). Version 1.0: https://doi.org/10.5281/zenodo.25400154

## What this is

A paper (`paper/dimension_limit_nash_equilibria.pdf`, with its LaTeX source `paper/dimension_limit_nash_equilibria.tex`, one file with the reference list inside) and the Python programs that test finite identities used in its proofs, with their saved outputs.

- `paper/`: the paper and its source.
- `code/`: 46 test programs by part of the text (`reduction/`, Sections 2 to 4, `blocks/`, Sections 4 to 8, `jumps/`, Sections 9 to 13, `orbits/`, Sections 14 to 17, `copies/`, Sections 18 and 19, `persistence/`, Sections 20 and 21); `code/README.md` lists them with what each tests; `code/outputs/`: the outputs of the reference run.
- `replay.sh`: reruns the programs and compares with the saved outputs. `requirements.txt`: the Python packages of the reference run.

## What the paper proves

We study the number N_n(r) of pure and mixed Nash equilibria of an n by n game with independent Gaussian payoff pairs of within-cell correlation r, and the means a_n(r) of L_n = (1/n) log N_n. The normalized logarithm L_n is known to concentrate about a_n on the whole interval [-1,1], and the means are equicontinuous; whether a_n(r) converges is open except near zero sum, near r=0 under a computer-assisted hypothesis, and, with computer assistance, on an open interval about -9/20. This text proves conditions that any failure of convergence must satisfy. The set of subsequential limits of a_n is compact and connected, so a failure gives a gap on an open interval of correlations. Such a gap passes to a smoothed power moment and then to a fixed block repeated a growing number of times. In the fixed block a failure forces an interval of critical values of a one-block variational problem; at an affine probe, paths with a continuous stationary prefix give only a null set of values; at an affine or analytic probe every stationary path has finitely many jumps; the area defect of a jump of size h is at most a constant times h^4; and at an interior scale maximum a jump of nonzero area must move, subject to a determinant inequality. Later sections show that a failure forces a unit eigenvalue of a normalized response matrix, detected by one fixed polynomial test; reduce the question to finite orbits, where an angular condition gives convergence of the orbit pressures and a gap forces a statistic that stays predictable under Gaussian noise; restrict, under named hypotheses, the strategy means and the one-site responses; compare matrix laws through negatively correlated copies and strongly log-concave interpolation; and separate two sources of the response, one of which must be positive. Inputs not proved here are stated as named hypotheses. No statement is computer assisted. Existence of the limit of a_n(r) at every correlation remains open.

Statement numbers are those of version 1.0. Every result from Section 3 on is a reduction, an identity, an estimate or a condition that a failure of convergence of a_n(r) must satisfy; none proves or disproves convergence.

**Named hypotheses.** The following hypotheses are not proved in this text; each is stated in full where it is first used. Hypothesis (TC) (Section 14): a failure of the count limit produces a tensor comparison. Hypothesis (CD) (Section 15): a failure produces, for every small price, a comparison datum satisfying (A1)-(A4) with a positive margin, with constants independent of the price. Conditions (A1)-(A4), (A5) and (A5') (Section 15): conditions on that datum and on the convergence of the finite-size pressures. Hypothesis (Rep) (Section 15): replacement of two-replica overlaps by products of Gram entries, convergence of the profiles, and concentration of the mean score. Hypothesis (OS) (Section 16): existence of capped one-site systems with bounds uniform in the caps, and continuity of their responses in the field path. The statements that use them say so. They are used as follows. Lemma 14.3 applies to the count problem only under (TC). Theorem 15.1 holds for every comparison datum satisfying (A1)-(A4); its use for the count problem rests on (CD). Corollary 15.5, Proposition 15.7 and the limit in Lemma 15.6 assume (Rep). Corollary 15.12 assumes (A1)-(A4) with a positive margin and (A5), which follows from (A5') by Lemma 15.11. Lemma 16.5 assumes part 1 of (OS); Theorems 16.6 and 16.7 and Corollary 16.8 assume (OS). Section 17 (the angular criterion of Theorem 17.1 for finite orbits with bounded targets, and the results on noisy observations) and all other sections use none of them.

## What is not proved

- The existence of the limit of a_n(r) at any correlation where it was not known before.
- The inputs stated as named hypotheses (above).
- Any formal (machine-checked) proof.

## Programs

No statement of the paper is computer assisted. Among the results of the public texts that are cited, the identification at correlation -9/20 and the bound at identical payoffs are computer assisted there, and the hypothesis (H) of Theorem 3 of the payoff-correlation text consists of computer-assisted results of the Gaussian text; no proof in this paper uses them.

The programs are tests of finite identities used in the proofs, of the examples of the text, and quadrature and simulation diagnostics on small models: exact rational or symbolic checks, floating-point checks with stated tolerances, quadrature diagnostics and one Monte Carlo test. None of them establishes a limit across dimensions or proves a statement of the paper; a passing run is evidence that the algebra is right in these finite cases. `code/README.md` gives, for each program, the statements it tests and its kind.

```bash
bash replay.sh            # all programs, about 35 minutes on the reference machine
bash replay.sh quick      # all but the 9 programs that take more than a minute
bash replay.sh orbits     # one folder: reduction, blocks, jumps, orbits, copies or persistence
```

`replay.sh` verifies the SHA-256 manifest, runs every program from its folder with `python3 -I -B` (without `-O`: the checks are assertions), writes the new outputs into a new temporary directory, requires exit status 0 and the line `RESULT: PASS`, and compares each output with the saved one in `code/outputs/`, ignoring CR line ends. Floating-point lines may differ in the last digits on another platform; the replay then reports the difference and still requires the PASS line. Requirements: Bash, GNU coreutils, Python 3.10 or later with NumPy, SciPy and SymPy (mpmath comes with SymPy). The reference run: Windows 11, Python 3.11.0, NumPy 2.4.2, SciPy 1.17.1, SymPy 1.14.0, mpmath 1.3.0, one thread.

## Related texts

- **The Typical Number of Nash Equilibria in Gaussian Bimatrix Games** (independent Gaussian payoffs, the case r = 0; computer-assisted proof of the typical rate): https://github.com/tatashbar/typical-number-nash-equilibria-gaussian-games , DOI https://doi.org/10.5281/zenodo.25341317 (all versions).
- **Finite-Variance Universality for the Typical Number of Nash Equilibria** (independent payoffs from a general law with finite variance): https://github.com/tatashbar/finite-variance-universality-nash-equilibria , DOI https://doi.org/10.5281/zenodo.25362771 (all versions).
- **Payoff Correlation and the Typical Number of Nash Equilibria** (Gaussian payoffs correlated within each cell: the exponent of the mean, growth and separation, identification near zero sum; this text cites its version 1.3): https://github.com/tatashbar/payoff-correlation-typical-number-nash-equilibria , DOI https://doi.org/10.5281/zenodo.25363143 (all versions).
- **Concentration of the Number of Nash Equilibria in Gaussian Bimatrix Games Across the Full Correlation Range** (concentration of the log count uniformly over the closed correlation interval and equicontinuity of its mean; this text cites its version 1.1): https://github.com/tatashbar/concentration-number-nash-equilibria-gaussian-games , DOI https://doi.org/10.5281/zenodo.25365353 (all versions).
- **The Typical Number of Nash Equilibria in Gaussian Bimatrix Games at Correlation -9/20** (computer-assisted identification of the typical rate at r = -9/20 and on an open interval about it): https://github.com/tatashbar/typical-number-nash-equilibria-correlation-minus-9-20 , DOI https://doi.org/10.5281/zenodo.25370097 (all versions).

## How to cite

Atashbar, T. (2026). *The Dimension Limit for the Number of Nash Equilibria in Gaussian Bimatrix Games.* Version 1.0, 18 December 2026. https://doi.org/10.5281/zenodo.25400153 (all versions); https://github.com/tatashbar/dimension-limit-nash-equilibria-gaussian-games. See `CITATION.cff`.

## How this work was carried out

The modeling work in this paper was carried out by the author with the use of two AI systems, Astra 6.3 (OpenAI) and Claude Fable 5.2 (Anthropic), along with his own AI modeling tool, Economic Modeling Studio ("The Studio"), https://github.com/tatashbar/Economic-Modeling-Studio, under the author's direction and step-by-step guidance. The author has read the statements of the results and followed the overall structure of the proofs, but has not checked every argument line by line; see the section of that name in the paper.

The views expressed are those of the author and do not necessarily represent the views of the IMF, its Executive Board, or IMF management.

## Licence

Paper, saved outputs and text: CC BY 4.0. Programs: MIT License. See `LICENSE`.

> This repository is part of the **experiments** I run in [my AI Studio](https://github.com/tatashbar/Economic-Modeling-Studio) using different AI models. I choose each problem, propose an approach, and guide the work step by step. I follow the main reasoning and decide whether to accept it, reject it, or suggest an alternative. I generally review the text and code at a high level, looking more closely when needed. So if you ask me about a specific detail later, I'll probably need to revisit it to refresh my memory. Any errors are mine. The results have not yet been peer reviewed.
