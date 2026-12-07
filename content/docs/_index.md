---
linkTitle: Documentation
title: Introduction to RBM
---

The goal of this website is to present different Reduced Basis Methods (RBM).
The target audience is people interested in the simulations of PDEs, from beginners to more seasoned persons. The list presented below is not exhaustive but it gives a good idea of how the RBM work.

See below the links for details on different RBM and simple numerical examples with jupyter notebook:

- [Click here](/docs/pod) for the link to the Galerkin Proper Orthogonal Decomposition (POD-Galerkin)
- [Click here](/docs/podi) for the link to the POD+interpolation method (PODI)
- [Click here](/docs/eim) or [here](/docs/geim) for the link to the Empirical Interpolation Method (EIM) or to the Generalized EIM
- [Click here](/docs/nirb2grid) for the link to the NIRB 2-grid method
- [Click here](/docs/pbdw) for the link to PBDW
- [Click here](/docs/poddlrom) for the link to the POD + Deep Learning-based Reduced Order Models (POD-DL-ROM)

The objective of RBM is to find very quickly accurate approximations of parameter-dependent functions of the generic form

$$\begin{equation}
  u:\Omega \times \mathcal{G} \to \mathbb{R},
\end{equation}$$

where $\Omega \in \mathbb{R}^d$ is the spatial domain ($d$ is the spatial dimension), and $\mathcal{G}\subset \mathbb{R}^{N_p}$ is the parameter domain (that can also include time), with $N_p$ the number of parameters. The function $u$ can be the solution to a parameterized Partial Differential Equation (PDE) modeling a physical phenomenon.

Let us denote $\mu=(\mu_1,\dots,\mu_{N_p}) \in \mathcal{G}$ the varying parameter. <span style="color: purple;">RBMs are useful when we seek the solution $u$ for many parameter values while maintaining good accuracy.</span>

 For each parameter value $\mu$, we have a new function $u(\mu) \in V$ where $V$ is a suitable Banach space. Let us first consider the case of a PDE problem, and $V'$ be the topological dual of $V$ solving a PDE of the form

$$\begin{align}
  &\mathcal{L}(\mu)(u(\mu))=F(\mu), \textrm{ in } \Omega, \nonumber\\
  &+ \textrm{ boundary conditions on }\partial \Omega,
\end{align}$$

where $\mathcal{L}(\mu):V \to V'$ is the PDE operator that depends on $\mu \in \mathcal{G}$ and $F(\mu) \in V'$ is the PDE right-hand side which does not depend on $u$. For instance, we may consider elliptic equations of the form

$$\begin{align*}
     - \ \textrm{div} (A(\mu) \nabla u)=f(\mu) \textrm{ in } \Omega,& \nonumber \\
     u = 0 \textrm{ on } \partial \Omega. \nonumber &
\end{align*}$$

The purpose of RBM is to very quickly find a good finite dimensional approximation of any solution to the problem (2). Usually, classical methods such as Finite Difference Methods (FDM), Finite Volume schemes (FV) or the Finite Element Method (FEM) are used to provide an accurate approximation. This consists in solving the problem (2) in a subspace $V_h \subset V$, where $h$ is the mesh size. The obtained discrete approximations are denoted $u_h \in V_h$. RBM are not meant to replace such methods but are employed in addition to such solvers, in order to reduce the computational time.

<details class="bulle">
  <summary>Intuition from an encoder–decoder perspective</summary>
  <div>
    With our discretization method, we seek an approximation $u_h(\mu) \in V_h \subset \mathbb{R}^{\mathcal{N}}$, where $\mathcal{N}$ can be very large! RBM can be viewed from an encoder–decoder perspective.

Let us introduce the discrete solution manifold

$$\begin{equation}
  \mathcal{S}_h=\{u_h(\mu)\in V_h| \ \mu \in \mathcal{G}\}.
\end{equation}$$ 


For $N \ll \mathcal{N}$, we consider the following
encoder–decoder framework:

\[
\underbrace{
\mathcal S_h
\xrightarrow{\ E\ }
\underbrace{\mathbb R^N}_{\text{reduced coordinates space}}
\xrightarrow{\ D\ }
V_h
}_{D\circ E}.
\]


The decoder is 

\[D: \mathbb{R}^N \to \mathbb{R}^{\mathcal{N}}. \]

From a small number of reduced coordinates, it produces an approximation of $u_h(\mu)$ in the high-dimensional space $V_h \subset V$.


An encoder is the mapping that associates the high-fidelity solution with its reduced latent representation:

\[
E: \mathbb{R}^{\mathcal{N}} \to \mathbb{R}^N.
\]


The autoencoder aims to ensure that

\[
D(E(u_h(\mu))) \approx u_h(\mu), \qquad \forall \mu \in \mathcal{G}.
\]


More generally, this approximation problem can be formulated as

\[
\underset{D,E}{\inf}\;
\underset{v\in\mathcal S_h}{\sup}
\left\|v-D(E(v))\right\|_V,
\]

where the infimum is taken over suitable classes of
encoders and decoders. Depending on the assumptions
on $E$ and $D$, different approximation frameworks arise:

| Encoder $E$ | Decoder $D$ | Approximation framework |
| :---: | :---: | :--- |
| Linear | Linear | Approximation numbers |
| **Linear or nonlinear** | **Linear** | **Kolmogorov widths (RBM framework)** |
| Linear | Linear or nonlinear | Sensing numbers |
| Linear or nonlinear | Linear or nonlinear | Nonlinear approximation |

Let us denote by $\alpha \in \mathbb{R}^N$ the latent
variable. In classical RBM, the decoder is linear:

\[
D(\alpha)= \sum_{i=1}^N \alpha_i \Phi_i,
\]

where $(\Phi_1,\dots,\Phi_N)$ is a basis of a reduced
space $V_N \subset V_h$.

The optimal worst-case approximation error associated
with this framework is characterized by the Kolmogorov
$N$-width:

\[
d_N(\mathcal M_h)_V =
\underset{\substack{V_N\subset V_h\\
\dim(V_N)\leq N}}{\inf}
\;
\underset{v\in\mathcal S_h}{\sup}
\;
\underset{w\in V_N}{\inf}
\|v-w\|_V.
\]

When $V$ is a Hilbert space and the reduced basis is
orthonormal with respect to the inner product of $V$,
the optimal encoder for a fixed reduced space is given
by the orthogonal projection:

\[
E(u_h(\mu)) =
\bigl((u_h(\mu), \Phi_i)_V\bigr)_{i=1}^N.
\]

It therefore computes the coefficients of $u_h(\mu)$
in the reduced basis, so that

\[
D(E(u_h(\mu))) = P_{V_N}u_h(\mu).
\]

Although this encoder is linear, its direct evaluation
requires knowledge of the high-fidelity solution.
The challenge in RBM is thus to efficiently compute
the reduced coordinates without solving the original
high-dimensional problem.

  </div>
</details>

<details class="bulle">
  <summary>Intuition from simple examples</summary>
  <div>

__Example 1__

Let us consider, in this example, the following PDE where $A(\mu)=\mu \in \mathcal{G} \subset \mathbb{R}$


$$\begin{align*}
     - \ \textrm{div} (A(\mu) \nabla u)=f \textrm{ in } \Omega,& \nonumber \\
     u = 0 \textrm{ on } \partial \Omega. \nonumber &
\end{align*}$$

 
 $\textrm{with } f(x) = \mathrm{sin}(2 \pi x)$, we have the following analytical form for the solution

$$ u(x; \ \mu)=\frac{1}{4 \pi^2 \mu} \mathrm{sin}(2 \pi x)$$



<div style="display: flex; flex-direction: column; align-items: center;">
  <img src="/uploads/span.png" alt="Figure 1" width="400">
  <div style="text-align: center; margin-top: 0.5em;">
    Figure 1: Solution for $\mu_1$ and $\mu_2$ and solution for $\mu_{mid}=\frac{\mu_1+\mu_2}{2}$ and its aproximation from $\mu_1$: $0.55 \ u(\mu_1)$.
  </div>
</div>

This first example (Figure 1) illustrates an obvious case in which the solution for any parameter in $\mathcal{G} \subset \mathbb{R}$ can be determined from a single parameter value.

Now, if we consider another parameterized problem, the question then is:


<span style="color: purple;">How many parameter values are needed to efficiently approximate the solution of any other parameter value in $\mathcal{G}$?</span>

More precisely, we seek an approximation of $u(\mu)$ from linear combination of solutions associated with suitably chosen paraemter values.

$$\boxed{ u(\mu) \simeq \sum_{i=1}^N \alpha_i(\mu) u(\mu_i)}$$                               

__Example 2__ (or counterexample)

Let us now consider a family of translated Gaussian
functions:

\[
u(x;\mu)=
\exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right),
\qquad \sigma\ll 1.
\]

Here, the parameter $\mu$ controls the spatial location
of the Gaussian peak, while $\sigma$ controls its width.

For $\sigma=0.05$, let us consider two parameter values,
$\mu_1=0.3$ and $\mu_2=0.7$. The corresponding solutions are

\[
u(x;\mu_1)=\exp\left(-200(x-0.3)^2\right),
\]

and

\[
u(x;\mu_2)=\exp\left(-200(x-0.7)^2\right).
\]

<div style="display: flex; flex-direction: column; align-items: center;">
  <img src="/uploads/notspan1.png" alt="Translated Gaussian functions" width="400">
  <div style="text-align: center; margin-top: 0.5em;">
    Figure 2: Solutions associated with $\mu_1=0.3$
    and $\mu_2=0.7$.
  </div>
</div>

Unlike in the previous example, varying the parameter
does not simply change the amplitude of the solution:
it translates its spatial profile.

Let us consider an intermediate parameter value
$\mu_3=0.5$ and attempt to approximate the corresponding
solution in the reduced space

\[
V_2=\operatorname{span}\{u(\mu_1),u(\mu_2)\}.
\]

We seek an approximation of the form

\[
u(x;\mu_3)\approx
\alpha_1(\mu_3)u(x;\mu_1)
+\alpha_2(\mu_3)u(x;\mu_2).
\]

<div style="display: flex; flex-direction: column; align-items: center;">
  <img src="/uploads/notspan2.png" alt="Intermediate Gaussian solution" width="400">
    <div style="text-align: center; margin-top: 0.5em;">
        Figure 3: Target solution associated with $\mu_3=0.5$.
	  </div>
	  </div>

<div style="display: flex; flex-direction: column; align-items: center;">
  <img src="/uploads/notspan3.png" alt="Linear approximation of a translated Gaussian" width="400">
    <div style="text-align: center; margin-top: 0.5em;">
        Figure 4: Approximation of $u(\mu_3)$ by a linear
	    combination of $u(\mu_1)$ and $u(\mu_2)$.
	      </div>
	      </div>

The resulting approximation is not satisfactory.
A linear combination of the two snapshots can modify
the amplitude of the existing peaks, but cannot
accurately reproduce a narrow peak at a new spatial
location.

As a result, a large number of snapshots may be
required to accurately approximate the entire solution
manifold by a linear reduced space, particularly as
$\sigma$ decreases.

<p style="color: #205B56; font-weight: 600;">
More generally, transport- or convection-dominated
problems can exhibit a slow decay of the Kolmogorov
widths, limiting the efficiency of classical linear
Reduced Basis Methods.
</p>

From the encoder–decoder perspective, this motivates
the use of nonlinear decoders.
</div>
</details>

With RBM, we look for a solution on a manifold which implies a reduction of complexity. This complexity reduction relies on the notion of the Kolmogorov n-width. It is linked to the concept of solution manifold, which is the set of all solutions, to the parameterized problem (2) under a parameter variation. If we consider the discretized solution, computed with a High-Fidelity (HF) code (i.e. the solver of our classical discretization method), the solution manifold is denoted $\mathcal{S}_h$

$$\begin{equation}
  \mathcal{S}_h=\{u_h(\mu)\in V_h| \ \mu \in \mathcal{G}\}.
\end{equation}$$ 

RBM can be successful if the Kolmogorov n-width is small, which means that the solution manifold  $\mathcal{S}_h$ (3) might be approximated by a finite set of well-chosen solutions.

We define the Kolmogorov N-width of $\mathcal{S}_h$ as follows:

If $\mathcal{S}_h$ is a subset of a Banach space $V$, and $V_N$ a generic N-dimensional subspace of $V$, then the deviation between $\mathcal{S}_h$ and $V_N$ is

$$\begin{equation}
    E(\mathcal{S}_h;V_N)=\underset{x\in \mathcal{S}_h}{\sup}(\underset{y \in V_N}{\inf} \lVert| {x-y}\rVert|_{V}).
\end{equation}$$

Then the Kolmogorov N-width of $\mathcal{S}_h$ in $V$ is 

$$\begin{equation}
  d_N(\mathcal{S}_h,V)= \underset{V_N}{\inf} \{ E(\mathcal{S}_h;V_N); \mathrm{ V_N \ is\ a\ \textrm{ N-dimensional}\ subspace\ of \  } V \}.
\end{equation}$$

It measures how close the optimal vector space $V_N$ is to the manifold in terms of the uniform projection error of the solutions onto this vector space.

Finding the optimal reduced space $V_N$ can be difficult, or even impossible. Our goal is therefore to approximate it as closely as possible by selecting suitable parameter values and constructing, from the associated well-chosen solutions, called snapshots, an $N$-dimensional space with a small deviation and with $N$ kept as small as possible.


RBM aim at approximating any solution belonging to $\mathcal{S}_h$ with a small number of basis functions $N$. As written above, he optimal reduced space $V_N$ may not be found but there exists two main algorithms to find reduced spaces that can efficiently approximate any solution of $\mathcal{S}_h$: the Proper Orthogonal Decomposition (POD) or greedy algorithms. In general, greedy algorithms are more efficient if they are combined with aposteriori errors (weak greedy). In both cases, the set of basis functions is derived from HF solutions for several well chosen parameter values, $\{u_h(\mu_1),\dots,u_h(\mu_N)\}$, called snapshots.

The main idea of reduced basis methods (RBMs) is to decompose the overall procedure into two parts. The first one, referred to as the __offline stage__, is computationally expensive but carried out only once, and consists in constructing $V_N$. The second one, called the __online stage__, is very fast and consists in computing the reduced coordinates in the basis of $V_N$ for any new parameter $\mu \in \mathcal{G}$.

[Visit this notebook](/post/offline) for a comparison between POD/Greedy/SVD/rSVD offline algorithms.

The small Kolmogorov n-width (5) implies that the manifold $\mathcal{S}_h$ can be approximated with very few reduced basis functions (also called modes), provided that the parameters, used to construct them, are properly chosen. Thanks to that, RBM enable HF real-time simulations and widely reduce the computational costs, with speedups that can reach several orders of magnitude.


<!--more-->


## Next

{{< cards >}}
  {{< card url="/docs/pod" title="Get Started" icon="document-text" subtitle="Visit the page of the POD-Galerkin!" >}}
{{< /cards >}}
