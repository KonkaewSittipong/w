# Icarus Codebase Documentation

**An exhaustive, file-by-file guide to the Icarus stellar-binary light-curve and spectroscopy modelling package**

This document explains every file, class, and function across the codebase in
`/lustre/MSSP/sittipong/packages/icarus_packages/`: what it does, the physics and
mathematics it implements (with equations), and how data flows between files. It
is organized into four parts, each covering one architectural layer of the
system, from the physics engine at the bottom to the Bayesian fitting pipeline at
the top.

## How the pieces fit together

```
                     icarus-local/  (Part 4)
                Bayesian fitting pipeline: priors,
             likelihoods, nested sampling / MCMC drivers
                              |
                              v
     icarus/src/Icarus/{Photometry,Spectroscopy,Utils}/  (Part 3)
        Reads data, drives the surface engine, computes
           chi-square / log-likelihood against data
                              |
                              v
        icarus/src/Icarus/{Cython,Atmosphere}/  (Part 2)
      Compiled interpolation/root-finding kernels and the
        atmosphere-grid classes (temp, logg, angle -> flux)
                              |
                              v
       icarus/src/Icarus/{Core,CoreBinary}/  (Part 1)
      Roche potential, surface tessellation, temperature
        map (gravity darkening, irradiation, spherical-
             harmonic heat redistribution), eclipses
```

A one-line mental model: **Core builds a 3-D tessellated stellar surface and a
temperature at every patch of it; Atmosphere turns (temperature, gravity, viewing
angle) into a flux at some wavelength via the compiled Cython kernels;
Photometry/Spectroscopy sum that flux over the visible surface at a given orbital
phase and compare it to real data; icarus-local wraps all of that in a Bayesian
likelihood and hands it to a sampler (dynesty / MultiNest / UltraNest / emcee) to
infer the binary's physical parameters from observations.**

## Table of contents

- **Part 1: [Core Physics Engine](#part-1-core-physics-engine)** — The Roche potential, surface tessellation, gravity darkening, irradiation, spherical-harmonic heat redistribution, and binary eclipse geometry (`icarus/src/Icarus/Core/`, `icarus/src/Icarus/CoreBinary/`).
- **Part 2: [Compiled Numerics and Atmosphere Models](#part-2-compiled-numerics-and-atmosphere-models)** — The Cython interpolation/root-finding kernels and the atmosphere-grid classes that turn (temperature, gravity, angle) into flux (`icarus/src/Icarus/Cython/`, `icarus/src/Icarus/Atmosphere/`).
- **Part 3: [Photometry, Spectroscopy, and Utils](#part-3-photometry-spectroscopy-and-utils)** — The fitting-facing layer that drives the Core engine, compares model to data, and the shared toolbox of unit conversions, geometry, and spherical harmonics (`icarus/src/Icarus/Photometry/`, `Spectroscopy/`, `Utils/`).
- **Part 4: [The icarus-local Fitting Pipeline](#part-4-the-icarus-local-fitting-pipeline)** — The custom Bayesian inference layer (nested sampling, MCMC, priors, likelihoods) built on top of Icarus to fit real observations (`icarus-local/`).

---


# Part 1: Core Physics Engine

## Icarus `Core` and `CoreBinary` — Deep Documentation

This document exhaustively explains the physics and code in:
- `icarus/src/Icarus/Core/Star.py`
- `icarus/src/Icarus/Core/Star_disk.py`, `Star_temperature.py`, `Star_spots.py`, `Star_diffusion.py`, `Star_spectro.py`
- `icarus/src/Icarus/Core/Heat_redistribution.py` and `Heat_redistribution_tools.f90`
- `icarus/src/Icarus/Core/Polar_convection_profile.py`
- `icarus/src/Icarus/CoreBinary/StarBinary.py`

These files form the physics engine of Icarus: given a handful of binary-star parameters, they compute the 3-D shape of a tidally/rotationally distorted star, its surface temperature map, and the flux/magnitude/radial-velocity an observer would measure at any orbital phase.

---

## 0. The physical picture, in plain language

Icarus models one star in a binary (almost always the non-degenerate "companion" of a compact object such as a neutron star, though the code is agnostic about which star plays which role). Three physical effects are combined:

1. **Shape**: the companion is not a sphere. Gravity from the compact object plus the star's own spin distort it into a teardrop-like shape — a "Roche lobe" surface. Icarus solves for this shape using the classic **Roche potential** from close-binary-star theory.
2. **Temperature map**: the star's surface temperature is not uniform. Two things break the symmetry:
   - **Gravity darkening**: the poles of a distorted star have higher surface gravity than the tidally-stretched "nose" pointing at the companion, and higher-gravity regions are hotter (von Zeipel's law).
   - **Irradiation**: the compact object (typically a pulsar) blasts one hemisphere of the companion with intense radiation, heating the "day side" much like sunlight heats one side of a planet. Optional physics adds hot/cold spots, a heat-redistribution (weather) model, or an arbitrary spherical-harmonic temperature map.
3. **Observed flux**: once the 3-D shape and temperature map are known, Icarus tessellates the surface into small flat facets, looks up the emitted intensity of each facet in a pre-computed stellar-atmosphere model grid (given its temperature, surface gravity, and viewing angle), and sums the facets' contributions — weighted by their projected area toward the observer — to get the total flux at a given orbital phase. Radial-velocity and Doppler-shift effects are computed the same way, tracking the line-of-sight velocity of each facet as the star orbits.

Everything below explains how each file/class/method implements a piece of this.

---

## 1. `Core/Star.py` — the base `Star` class

### 1.1 Overview

`Star` is the workhorial base class. Every other `Star_*` variant subclasses it and only overrides `_Calc_teff` (how the temperature map is computed) or adds a small amount of extra physics (a disk, Doppler-shifted spectroscopy). `Star` itself implements:
- the Roche-potential shape solver,
- the surface tessellation (splitting the surface into facets),
- gravity darkening,
- generic flux/magnitude/radial-velocity integration over the tessellated surface,
- orbital bookkeeping (masses, separation) from Keplerian relations.

### 1.2 The Roche potential (used throughout, defined in `Utils/Binary.py`)

Icarus works in a frame **corotating with the orbit**, with lengths measured in units of the orbital separation `a`, and the potential measured in units of `G*M1/a` (`M1` = mass of the star being modelled, the "primary" in the code's terminology — note this is the modelled star, not necessarily the physically more massive one). The companion (whatever raises the tide/irradiates — e.g. the pulsar) sits at position `(1, 0, 0)`, and the modelled star's own centre is at the origin. `x` points from the modelled star toward the companion.

The dimensionless **Roche/Kopal potential** (`Utils.Binary.Get_potential`) is:

```
r1 = sqrt(x^2 + y^2 + z^2)                     (distance to the modelled star's centre)
r2 = sqrt((x-1)^2 + y^2 + z^2)                 (distance to the companion)
q  = M2 / M1                                    (mass ratio; M2 = companion mass)
omega = P_orb / P_rot                           (co-rotation factor; 1 = tidally locked)

Psi(x,y,z) = 1/r1 + q/r2 - q*x + (q+1)/2 * omega^2 * (x^2 + y^2)
```

Physically, each term is:
- `1/r1`: the modelled star's own gravity.
- `q/r2`: the companion's gravity (in units where the modelled star's own `GM1/a=1`).
- `-q*x`: a fictitious linear term that appears because the coordinate origin is pinned to the modelled star (which itself orbits the system barycenter) rather than to an inertial frame.
- `(q+1)/2 * omega^2 * (x^2+y^2)`: the centrifugal potential in the frame rotating at rate `omega` times the orbital rate (`x^2+y^2` is the squared distance from the spin axis, which is the `z` axis).

The star's surface is defined as an **equipotential surface** `Psi = Psi_0` for some constant `Psi_0` (surfaces of constant Roche potential are, to good approximation, surfaces of constant pressure in a tidally distorted star in hydrostatic equilibrium). Code implementing this:

- `Get_potential(x,y,z,q,omega)` returns `r1, r2, dPsi/dr1-ish helper (dpsi), dPsi/dx, dPsi/dy, dPsi/dz, Psi` all at once (gradient components are needed for surface normals and effective gravity).
- The gradient is obtained analytically by differentiating `Psi`:
  ```
  dpsi   = -1/r1^3 - q/r2^3
  dPsi/dx = x*(dpsi + (q+1)*omega^2) + q*(1/r2^3 - 1)
  dPsi/dy = y*(dpsi + (q+1)*omega^2)
  dPsi/dz = z*dpsi
  ```
  (You can verify these by direct differentiation of `Psi` above; the `z^2` term in the centrifugal potential exactly cancels in `d/dz`, which is why `dPsi/dz` has no extra centrifugal piece — the spin axis contributes no centrifugal force along itself.)
- `Get_saddle(x,q,omega)` (used by `Star._Saddle`) finds the **inner Lagrangian point L1**: the saddle point of `Psi` along the line joining the two stars, found by Newton-Raphson on `dPsi/dx = 0` using the analytic second derivative `d²Psi/dx²` for the Newton step. `L1` is the point where the two stars' Roche lobes touch; it sets the maximum possible size of a Roche-lobe-filling star.
- `Get_radius`/the compiled `Utils.Binary.Radius`/`Radii` (Cython, `__Binary__.pyx`) solve, for a given direction `(cosx,cosy,cosz)` and target potential `Psi_0`, the equation `Psi(r*cosx, r*cosy, r*cosz) = Psi_0` for the scalar radius `r`, again by Newton-Raphson using the analytic radial derivative `dPsi/dr = grad(Psi)·(cosx,cosy,cosz)`. `Star._Radius_slow` is a pure-Python/`scipy.optimize.newton` fallback doing the same thing (kept for cross-checking the fast Cython version — note the surrounding code comments call it "the slow, well tested way").

### 1.3 `class Star(object)`

#### `__init__(self, ndiv, atmo_grid=None, tessellation='healpix', **kwargs)`
Stores `ndiv` (surface resolution), optionally stores the atmosphere grid, initializes all orbital/temperature parameters to `None` (so the first call to `Make_surface` is forced to compute everything), and immediately builds the surface **tessellation** (the fixed mesh of facets — this does *not* depend on the Roche potential or any binary parameter, only on resolution and tessellation scheme, so it's done once up front). Calls `_Tessellate_healpix()` or `_Tessellate_icosahedron()` depending on `tessellation`.

#### `Make_surface(q, omega, filling, temp, tempgrav, porb, k1, incl, post_irr_gravdark, gravdark_threshold, **kwargs)`
The **public entry point**. This is a caching/dispatch wrapper: it compares each new keyword argument against the stored value and only recomputes the parts of the model that actually changed, to save time when e.g. only the temperature changes between MCMC likelihood evaluations:
- if `q`, `omega`, or `filling` changed → re-run `_Surface()` (recompute the Roche-lobe *shape*, gravity, area of every facet) and `_Calc_teff()` (temperature depends on shape through gravity darkening and irradiation geometry) and `_Orbital_parameters()`.
- if only `temp` or `tempgrav` changed → only re-run `_Calc_teff()`.
- if `porb`, `k1`, or `incl` changed → only re-run `_Orbital_parameters()` (masses/separation, needed for absolute flux normalization and radial velocity, don't affect the dimensionless shape).
- sets `self.surface_made_flag` so calling code can tell whether anything was actually recomputed.

Parameters, physically:
- `q = M2/M1`: mass ratio.
- `omega = P_orb/P_rot`: co-rotation factor (1 = synchronous rotation, the usual assumption for tidally locked binaries).
- `filling = x_nose / x_L1`: Roche-lobe filling factor — how close the star's "nose" (the point along the line to the companion) is to the L1 point. `filling=1` means the star exactly fills its Roche lobe.
- `temp`: a dict of temperature-model parameters, interpreted differently by each `Star_*` subclass's `_Calc_teff`.
- `tempgrav`: the gravity-darkening exponent (0.08 for convective envelopes, 0.25 for radiative — the classic von Zeipel values).
- `porb`, `k1`, `incl`: orbital period, radial-velocity semi-amplitude of the *other* star (the one whose orbit we're timing — typically the pulsar), and inclination — these fix absolute physical scale (masses, separation) via Kepler's third law.

#### `_Surface(self)`
Computes the *shape* of the star for the current `q, omega, filling`, and derived quantities needed everywhere else:
1. `xL1 = self._Saddle(0.5)`: find the L1 point (starting the Newton search from `x=0.5`).
2. `psiL1 = Psi(xL1, 0, 0)`: potential at L1.
3. `rc_L1 = filling * xL1`: the "nose" radius (distance from star centre to the point on the star surface facing the companion) is a fraction `filling` of the distance to L1.
4. `psi0 = Psi(rc_L1, 0, 0)`: the potential value that defines the star's surface (found by evaluating `Psi` at the nose — since equipotentials are the definition of the surface, this fixes the equipotential constant for *every other direction* too).
5. For each of the pre-tessellated facet directions `(cosx, cosy, cosz)`, solve for the radius `rc` such that `Psi(rc*cosx, rc*cosy, rc*cosz) = psi0` (this is `self._Radius(...)`, the Roche-lobe surface radius in that direction — this is where the star is genuinely non-spherical: the same `psi0` gives a larger radius toward the poles than toward the nose).
6. At each facet, evaluate the potential gradient there to get:
   - `logg = log10(|grad Psi|)`: the **effective surface gravity** (gravity + centrifugal, projected onto the local normal — this is exactly `|dPsi/dx, dPsi/dy, dPsi/dz|` since the gradient of the potential *is* minus the local effective gravitational acceleration).
   - `gradx, grady, gradz = -dPsi/d{x,y,z} / |grad Psi|`: the **unit outward surface normal** at that facet (perpendicular to the equipotential surface by definition).
   - `coschi`: the cosine of the angle between the local surface normal and the direction toward the companion — see `_Coschi` below; `coschi > 0` marks the "day side" hemisphere exposed to irradiation.
   - `area = rc^2 * solid_angle`: physical surface area of the facet (`solid_angle` is fixed by the tessellation and precomputed once).
7. Also computes `rc_pole` and `rc_eq` (radii at the pole and at the equator-but-not-facing-companion direction) purely for diagnostics/normalisation (e.g. `logg_pole` is the reference gravity used by gravity darkening).

#### `_Potential(self, x, y, z)` — thin wrapper around `Utils.Binary.Get_potential` using the instance's current `q, omega`.

#### `_Coschi(self, cosx, theta)`
A standalone, "slow" recomputation of `coschi` for one arbitrary angular position (used by `Terminator`, see below) rather than the pre-tessellated grid used in `_Surface`. Given a co-latitude-like angle `cosx` and azimuth `theta`, it reconstructs `(cosx,cosy,cosz)`, solves for the local radius, evaluates the potential gradient there, and returns:
```
coschi = -rc * [ (cosx - 1/rc)*gradx + cosy*grady + cosz*gradz ] / |r2|
```
This is the projection of the local outward unit normal `(gradx,grady,gradz)` onto the unit vector from that surface point toward the companion at `(1,0,0)` — i.e. exactly `cos(angle between surface normal and direction to irradiation source)`. (Derivation: the vector from the surface point `rc*(cosx,cosy,cosz)` to the companion is `(1,0,0) - rc*(cosx,cosy,cosz)`, which has length `r2`; dotting its unit vector with the unit normal and simplifying algebraically gives exactly the formula above.)

#### `_Radius(self, cosx, cosy, cosz, psi0, rtry)` / `_Radius_slow(...)`
Both solve `Psi(r*cosx, r*cosy, r*cosz) = psi0` for `r`. `_Radius` dispatches to the compiled Cython `Utils.Binary.Radius` (scalar) or `Radii` (vectorized) for speed; `_Radius_slow` does the identical root-find with `scipy.optimize.newton`, kept as a cross-check/fallback.

#### `_Saddle(self, xtry)` — thin wrapper around `Utils.Binary.Saddle` (finds L1 by Newton-Raphson as described in §1.2).

#### `_Geff(self, dpsidx, dpsidy, dpsidz)`
`sqrt(dpsidx^2+dpsidy^2+dpsidz^2)` — the magnitude of the potential gradient, i.e. the effective surface gravity in the code's dimensionless units.

#### `_Gravscale(self)`
Converts the dimensionless `logg` into a **physical** `log10(g)` offset to add to it: `gravscale = log10(G*Msun*M1 / (a_cm)^2)` where `M1` is in solar masses and `a` (orbital separation) is converted from metres to centimetres. This is needed because the atmosphere model grids are indexed by physical `log(g)` in cgs, while `Star._Surface` only produces a *dimensionless* `logg` (gravity in units of `GM1/a^2`); adding `gravscale` converts one to the other.

#### `_Gravdark(self)` and `_Variable_Gravdark(self, temps, threshold)`
**Von Zeipel gravity darkening**: hotter surface regions correlate with higher local effective gravity, following a power law
```
T(g) = T_pole * (g / g_pole)^tempgrav
```
`_Gravdark` returns the multiplicative correction factor `exp(tempgrav * ln(10) * (logg - logg_pole)) = (g/g_pole)^tempgrav` to be applied to a base ("polar") temperature. `tempgrav = 0.25` is the classical radiative-envelope value; `0.08` is typical for convective envelopes. `_Variable_Gravdark` is an experimental variant that switches between the convective (0.08) and radiative (0.25) exponents *per facet* depending on whether that facet's temperature is above or below a `threshold` — i.e. it lets the darkening law vary continuously across the surface if part of it is hot/radiative and part is cool/convective.

#### `_Calc_teff(self, temp, post_irr_gravdark, gravdark_threshold)`
The **base-class temperature model**: a spatially uniform base temperature, modulated by gravity darkening, with irradiation added on top:
```
T_gravdark = T_base * (g/g_pole)^tempgrav          [gravity darkening, pre-irradiation by default]
T_eff^4    = T_gravdark^4 + coschi * T_irr^4 / r2^2      [only where coschi > 0, i.e. the day side]
T_eff      = T_eff^(1/4)
```
This is the standard **irradiation / "reflection effect"** formula used in close-binary modelling: the day-side temperature combines the star's own thermal flux (`~T_gravdark^4`) with the reprocessed flux from the companion, which falls off as `1/r2^2` (inverse-square law, `r2` being the dimensionless distance to the irradiating source) and is weighted by `coschi` (a facet facing the source nearly edge-on receives less flux per unit area, exactly as `cos(incidence angle)` in the Lambertian-illumination sense). If `post_irr_gravdark=True`, the order is reversed: irradiation is added to the *undarkened* base temperature first, and gravity darkening is applied to the *combined* day+night temperature afterward — the docstring notes this variant matches the modified model of Romani (2021) for PSR J1810+1744.

`T_irr` in the `temp` dict is conventionally defined from the pulsar's spin-down luminosity `L_irr` and the irradiation efficiency `eff`: `T_irr = (eff * Edot / (4*pi*a^2*sigma))^(1/4)` (Stefan-Boltzmann applied to the fraction of the pulsar's spin-down power `Edot` intercepted at distance `a`), though this conversion itself happens in the calling fitting code (`Photometry`/`Spectro_Core`), not inside `Star`.

#### `_Tessellate_healpix(self)` / `_Tessellate_icosahedron(self)`
Build the fixed mesh of surface facets (independent of any physical parameter — this runs once in `__init__`):
- **HEALPix** (`_Tessellate_healpix`, the default): uses the `healpy` library to divide the unit sphere into `n_faces = 12*ndiv^2` equal-solid-angle pixels (`ndiv` must be a power of 2). For each pixel it stores the direction cosines `(cosx,cosy,cosz)` of the pixel centre and (once, expensively, by brute-force vertex deduplication) the vertex/face connectivity `self.vertices`, `self.assoc` used elsewhere for eclipse geometry.
- **Icosahedron** (`_Tessellate_icosahedron`, legacy/deprecated per the docstring): loads a precomputed geodesic mesh (equilateral triangles obtained by recursively subdividing an icosahedron and projecting onto the sphere) from a data file `geodesic/geodesic_n<ndiv>.txt`, and computes each triangle's solid angle from the cross-product ("Pythagorean sum of projected areas") of its three vertices — this is the standard formula for the area of a spherical triangle via the vector triple product of its vertices.

#### `Outline(self, ntheta, theta)` / `Terminator(self, ntheta, theta)`
`Outline` returns the radius of the star, as seen in projection, along `ntheta` position angles around the sky — used by `StarBinary` to approximate the eclipsing star's silhouette for eclipse geometry. `Terminator` instead finds the day/night boundary (`coschi = 0`, the irradiation terminator) at each position angle by root-finding `_Coschi(cosx, theta) = 0` for `cosx` with `scipy.optimize.fsolve`, then converts the resulting angular position back to a 3-D `(x,y,z)` curve on the surface.

#### `_Mu(self, phase, view_angle=None)`
The cosine of the angle between a facet's outward normal and the line of sight to the observer — i.e. `mu` in stellar-atmosphere-model parlance (limb-darkening angle). Since the facet normals `(gradx,grady,gradz)` are fixed in the star's *co-rotating* frame, and the observer's line of sight rotates around the star once per orbit, this is a projection that depends on orbital `phase` and the (fixed) inclination `view_angle` (default: the system inclination `self.incl`):
```
mu = -sin(incl) * [cos(2*pi*phase)*gradx + sin(2*pi*phase)*grady] + cos(incl)*gradz
```
`mu > 0` marks the visible hemisphere at that phase (facets with `mu <= 0` are self-occulted, on the far side of the star).

#### `_Orbital_parameters(self)`
Converts the "observable" Keplerian quantities (`k1` = radial-velocity semi-amplitude of the *other* body, `porb`, `incl`) into absolute physical scale:
```
a1*sin(i) = k1 * porb / (2*pi)                       (projected semi-major axis of the OTHER star's orbit)
a1        = a1*sin(i) / sin(i)
a (separation) = a1 * (1+q)/q                         (relates one star's orbital radius to the total separation)
```
Then applies **Kepler's third law** to get the modelled star's mass in solar units:
```
(P_orb / 2pi)^2 = a^3 / [G*(M1+M2)]
  =>  M1 = a^3 / [G * (P_orb/2pi)^2 * (1+q)] / M_sun
M2 = q * M1
```
These masses/separation feed `_Gravscale` (physical `log g`), `_Proj` (inverse-square flux dilution), and `_Velocity_surface`/`Keff` (physical radial velocities).

#### `_Proj(self, r)`
Converts the dimensionless flux (computed per unit projected area at the stellar surface) to the flux actually received at a standard distance of 10 pc, i.e. implements the usual inverse-square-law "distance modulus" scaling: `proj = (r_in_cm / (10 pc in cm))^2`, where `r` is the orbital separation (the reference length scale used everywhere in the code).

#### `_Velocity_surface(self, phase, velocity=0., first_term=False)`
The **line-of-sight velocity** (in units of `v/c`) of each surface facet, combining (a) the modelled star's own orbital motion, and (b) the extra velocity a facet has from the star's rotation, because a corotating star's near/far side move at slightly different orbital-plus-rotational speeds relative to the observer:
```
phi = 2*pi*phase
V(phase) = [k1*sin(phi) + velocity]/c
           - omega*k1*rc*(1+q)/q/c * [sin(phi)*cosx - cos(phi)*cosy]
```
The first term is the ordinary reflex radial velocity of the star's *centre of mass* (`k1*sin(phi)`, the standard single-line spectroscopic-binary radial-velocity curve, offset by any user-supplied systemic/extra `velocity`). The second term is a rotational correction: because facets at different `(cosx,cosy)` positions on a corotating star are displaced from the centre of mass along the orbit's motion, they pick up an extra line-of-sight velocity proportional to `rc` (their distance from the star's centre) scaled by the rotation rate `omega*k1` (mapped through the mass ratio `(1+q)/q` to convert "the other star's K1" into "this star's own rotational surface speed"). `first_term=True` returns *only* the rotational term (used to compute `Doppler_boosting_factor`-type quantities elsewhere that need the rotational broadening term in isolation from the bulk orbital motion).

#### Flux methods: `Flux`, `Flux_doppler`, `Bol_flux`, `Bbody_flux`, `Mag_flux`, `Mag_flux_doppler`, `Mag_bol_flux`, `Hemispheric_temperature`, `Keff`

All of these share the same basic recipe — restrict to the visible hemisphere (`mu > 0`), then either call into a pre-computed **atmosphere grid** object (`atmo_grid`, an instance of `Atmosphere.Atmo.AtmoGridPhot`, `AtmoSpectro.AtmoGridSpectro`, etc. — outside the scope of this document) or use an analytic blackbody formula:

- **`Flux(phase, ...)`**: for each visible facet, look up the emitted specific intensity from `atmo_grid` given `(logteff, logg+gravscale, mu)`, multiply by facet `area` (and by `proj` for absolute flux units), and sum. `details=True` additionally returns `Keff` (effective/flux-weighted radial velocity) and `vsini`/`Teff` diagnostics from the atmosphere grid's own machinery; `nosum=True` returns per-facet fluxes instead of the total (used to build synthetic light-curve maps or to combine partial-visibility weights during eclipses).
- **`Flux_doppler(phase, ...)`**: identical, but additionally computes each facet's `_Velocity_surface` and passes it to the atmosphere grid so it can Doppler-shift the spectrum/apply Doppler boosting before integrating — dispatches on whether `atmo_grid` is a spectroscopic (`AtmoGridSpectro`) or photometric (`AtmoGridPhot`) grid, since they expose different Doppler-aware methods (spectroscopic grids literally shift the wavelength axis per facet; photometric grids instead apply a scalar "Doppler boosting" multiplicative correction, optionally from a companion `atmo_doppler` grid).
- **`Bol_flux(phase)`**: the **bolometric** (wavelength-integrated) flux via the Stefan-Boltzmann law directly on the (already gravity-darkened/irradiated) `logteff` map, bypassing the atmosphere grid entirely: `F_bol = proj * sum_i( area_i * mu_i * (sigma/pi) * T_eff,i^4 )` for visible facets (`sigma/pi` rather than `sigma` because this is a *projected specific intensity*, i.e. `sigma*T^4/pi` per unit solid angle, integrated over the visible projected area `area_i*mu_i`).
- **`Bbody_flux(phase, limbdark, ...)`**: an analytic Planck-function-based flux with a *linear limb-darkening law* `I(mu) = I(1)*(1 - limbdark*(1-mu))`, used as a cheap alternative to a full atmosphere-grid lookup when only a blackbody spectral shape is needed at a specific wavelength `atmo_grid.wav` (the grid object here is only used for its wavelength array/limb geometry setup, not for a real atmosphere lookup).
- **`Mag_flux`, `Mag_flux_doppler`, `Mag_bol_flux`**: convert the corresponding `Flux*` outputs to a magnitude via `-2.5*log10(flux) + zeropoint` (`zeropoint` from `atmo_grid.meta['zp']` for the atmosphere-grid-based ones, or a fixed bolometric zero-point `2.54e-5` for `Mag_bol_flux`).
- **`Hemispheric_temperature(phase, incl=None)`**: the single "effective temperature" that a black body would need to radiate the same *flux-weighted-average* luminosity as the visible hemisphere, via the projected-area-weighted Stefan-Boltzmann law:
  ```
  T_eff^4 = sum_i(T_i^4 * area_i * mu_i) / sum_i(area_i * mu_i)
  ```
  Passing `incl=pi/2` gives the true day-side/night-side average temperature (looking at the star edge-on so exactly one full hemisphere, day or night, is visible depending on `phase`); the default uses the system's real viewing geometry.
- **`Keff(phase, ...)`**: the flux-weighted mean radial velocity of the visible surface (i.e. what a low-resolution spectrograph would actually measure as "the" radial velocity of a tidally distorted, non-point-like star) — delegates entirely to the atmosphere grid's `Get_flux_Keff`, which internally does the same flux-weighted average as `Hemispheric_temperature` but for velocity instead of `T^4`. Returned in m/s (`Keff*cts.c` converts back from the grid's internal `v/c` units).

#### `Filling(self)` / `Radius(self)` / `Roche(self)`
Diagnostic geometry helpers, all built on the identity that for an *equal-solid-angle* tessellation, the volume-averaged radius is simply the cube root of the mean of `r^3` (since `sum(solid_angle_i * r_i^3)/3 = (4*pi/3)*R^3` — the definition of the volume of the corresponding sphere-equivalent body):
```
R = ( sum_i( r_i^3 * solid_angle_i ) / (4*pi) )^(1/3)
```
`Radius()` implements this directly on the current shape (`self.rc`, `self.solid_angle`). `Roche()` temporarily sets `filling=1` (so the star exactly fills its Roche lobe), computes `Radius()`, then restores the original `filling` — giving the volume-averaged Roche-lobe radius for the current `q, omega`. `Filling()` does the reverse ratio: computes the current radius, the `filling=1` (Roche-lobe) radius, and returns their ratio — the "true" volume filling factor, which is *not* exactly the same number as the input `filling` parameter (which is defined geometrically at the nose, not volumetrically).

---

## 2. `Core/Star_disk.py` — `class Star_disk(Star)`

Adds a trivial **constant accretion-disk flux** contribution on top of the ordinary stellar flux — physically representing a case where a compact-object accretion disk contributes a roughly phase-independent extra light source that's not resolved from the companion star. `Flux_disk`, `Flux_disk_Keff`, `Mag_flux_disk` are each a thin wrapper: call the corresponding `Star.Flux*` method and add a constant `disk` term to the result (in the same flux units) before optionally converting to magnitude. No new physics beyond simple addition.

---

## 3. `Core/Star_temperature.py` — `class Star_temperature(Star)`

Replaces the constant-base-temperature assumption with an **arbitrary spherical-harmonic temperature map**, letting the user fit for an empirically-shaped hot/cold pattern rather than assuming it comes from gravity darkening or a point-source irradiation model.

- `__init__`: additionally computes and stores `theta = arccos(cosz)` (co-latitude) and `phi = arctan2(cosy,cosx)` (azimuth) for every facet — the angular coordinates spherical harmonics are functions of.
- `_Calc_teff(temp, tirr)`: the base temperature is the **recomposition** of a spherical-harmonic expansion:
  ```
  T_base(theta,phi) = sum_{l,m} A_lm * Y_lm(theta,phi)     [Utils.Spherical_harmonics.Composition]
  ```
  where the coefficients `A_lm` are exactly `temp` (packed as `[A00, A1-1, A10, A11, A2-2, ...]`). Gravity darkening (`*= (g/g_pole)^tempgrav`, if `tempgrav != 0`) and irradiation (the same `(T^4 + coschi*T_irr^4/r2^2)^(1/4)` formula as the base class) are applied on top, exactly as in `Star._Calc_teff`. Setting `tempgrav=0` and `tirr=0` turns this into a *pure* empirical spherical-harmonic temperature model with no physical constraints at all — useful when the light curve shape is too irregular to be explained by gravity darkening + irradiation alone.
- `Spherical_coefficients(lmax, ndigit, verbose)`: the inverse operation — **decomposes** the current `exp(logteff)` temperature map back into spherical-harmonic coefficients (`Utils.Spherical_harmonics.Decomposition`), useful for diagnostics/comparing an input map to what actually resulted after gravity darkening and irradiation were layered on top.

### The spherical-harmonics machinery itself (`Utils/Spherical_harmonics.py`, called from here)
- `Ylmr(l,m,phi,theta)`: real spherical harmonics, `sqrt(2)*P_lm(cos theta)*cos(m*phi)` for `m>0`, `sqrt(2)*P_lm(cos theta)*sin(|m|*phi)` for `m<0`, `P_l0(cos theta)` for `m=0`, using **Schmidt semi-normalized** associated Legendre polynomials `P_lm` (`Legendre_assoc`, computed via the standard three-term recurrence relation for associated Legendre polynomials). "Schmidt normalization" (the module's default, `Normalization(1)`) is chosen specifically so that the spherical-harmonic *coefficients* are directly interpretable as the maximum/minimum physical amplitude the corresponding term contributes — convenient when the coefficients are literal fit parameters with physical units of Kelvin.
- `Composition(alm, phi, theta)`: evaluates `sum_lm A_lm * Y_lm(theta,phi)` — the forward spherical-harmonic transform (map from coefficients to a value at each point).
- `Decomposition(lmax, phi, theta, f, weights)`: the (numerically approximate, uses a direct-summation projection integral rather than a fast transform) inverse transform, `A_lm = <f, Y_lm> = sum_i(w_i * f_i * Y_lm(theta_i,phi_i)) * (2l+1)/sum(w_i)` — literally computing the projection of `f` onto each basis function `Y_lm` on the discrete tessellated grid, weighted by `weights` (facet areas, if given, so unequal-area tessellations like the icosahedron mesh are decomposed correctly).

---

## 4. `Core/Star_spots.py` — `class Star_spots(Star)`

Adds discrete **hot/cold spots** with a 2-D Gaussian temperature profile — motivated, per the docstring, by models where the pulsar's wind preferentially heats the companion near its magnetic poles rather than uniformly illuminating the whole day side.

- `__init__`: same as `Star_temperature`, precomputes `theta`, `phi` per facet.
- `_Calc_teff(temp, post_irr_gravdark, gravdark_threshold)`:
  1. Start from a spatially uniform base temperature `T = T_base`.
  2. Apply gravity darkening (`*(g/g_pole)^tempgrav`), *before* adding spots and irradiation by default (`post_irr_gravdark=False`).
  3. For each dict entry whose key contains the substring `"spot"` (so arbitrarily many spots, named `spot_1`, `spot_2`, ... can be supplied), add a **2-D angular Gaussian bump**:
     ```
     angsep = arccos[ cos(theta_spot)*cos(theta) + sin(theta_spot)*sin(theta)*cos(phi - phi_spot) ]
     T += T_spot * exp( -0.5 * (angsep / rad_spot)^2 )
     ```
     `angsep` here is the **great-circle angular distance** on the sphere between the facet and the spot centre (the spherical law of cosines), and the Gaussian falls off with that angular distance scaled by the spot's angular radius `rad_spot` — i.e. this is a genuine 2-D Gaussian on the sphere, not a naive flat-plane approximation.
  4. Apply irradiation using the same `(T^4 + coschi*T_irr^4/r2^2)^(1/4)` formula as the base class (on the *spotted, gravity-darkened* temperature).
  5. If `post_irr_gravdark=True`, gravity darkening is instead applied *after* spots+irradiation are added (steps 2 and 4 swap order) — the Romani-2021-style variant, same rationale as in the base class.

---

## 5. `Core/Star_diffusion.py` — `class Star_diffusion(Star)`

The most elaborate temperature model: spots + irradiation, **then** a physical heat-redistribution ("weather") step that smooths/advects the temperature pattern according to a diffusion+convection PDE solved on the sphere in spherical-harmonic space (the actual PDE solver lives in `Heat_redistribution.py`, §6).

### `__init__`
Reads four extra keyword arguments (with defaults) not understood by `Star.__init__`, so they're intercepted here before calling `Star.__init__(self, *args, **kwargs)`:
- `lmax` (default 10): maximum spherical-harmonic degree `l` used to represent the temperature field — a truncation/resolution parameter for the heat-redistribution solve (unrelated to the surface tessellation resolution `ndiv`).
- `SHMultiplicator_file`: path to a precomputed cache of spherical-harmonic "multiplication tensor" coefficients (see §6.5) — without it, this potentially very expensive tensor is recomputed from scratch every time.
- `polar_convection_profile`: a function `f(theta, phi, *args)` describing an assumed convective/zonal-wind profile as a function of latitude (see `Polar_convection_profile.py`, §7) — either passed directly or by name as a string, resolved via `getattr(pcp, name)`.
- `maxit`, `accuracy`: control the nonlinear-iteration stopping criteria of the heat-redistribution solve (see §6.2).

It then computes `theta, phi` per facet (as in the other variants) and instantiates `self.SolveHR = Redistribution_solver(lmax, polar_convection_profile, SHMultiplicator_file)` — one instance of the PDE solver is built once per `Star_diffusion` object and reused across every `_Calc_teff` call (the solver's internal matrices depend only on `lmax`, not on the temperature itself, so they're precomputed once for efficiency).

### `_Calc_teff(temp, post_irr_gravdark, gravdark_threshold)`

This method layers **five** physical steps:

1. **Direct-heating temperature** `T_dh`: exactly the same recipe as `Star_spots._Calc_teff` — uniform base temperature, gravity darkening, Gaussian spots, then the irradiation formula `(T^4 + coschi*T_irr^4/r2^2)^(1/4)` — computed on the visible/irradiated facets. If any facet ends up with negative temperature (numerically pathological spot parameters), the function prints a warning and bails out *before* running the diffusion solve.
2. **Normalize the diffusion coefficient**: the user-supplied `temp['diffusion']['kappa']` is defined relative to the maximum possible direct-heating temperature `T_max = (T_irr^4 + T_base^4)^(1/4)`, i.e. the model fits for a diffusion law `kappa*(T/T_max)^difindex`, but the PDE solver (§6.2) internally expects the coefficient in the form `kappa_internal * T^difindex` (no normalization by `T_max`), so here `kappa /= T_max^difindex` converts one convention to the other.
3. **Decompose** the direct-heating temperature map into spherical-harmonic coefficients `teff_lm` (`Spherical_coefficients`, see below) — this is the "before weather" state `T_dh` handed to the PDE solver as its boundary/source term, and stored as `self.tdh_lm` for diagnostics.
4. **Solve the nonlinear diffusion+convection PDE** via `self.SolveHR(kappa, difindex, teff_lm, args_convection_profile=conv_params, maxit=self.maxit, eps=self.accuracy)`, which returns `dteff_lm` — the spherical-harmonic coefficients of the **temperature correction** due to heat redistribution — and a boolean `converged` flag (stored in `self.warnings['diffusion_converged']`).
5. **Recompose** `T_dh + dT` back onto the tessellated surface grid (`Spherical_harmonics.Composition` for the icosahedron tessellation; for HEALPix, an equivalent round-trip through `healpy.alm2map` after converting between the code's own coefficient-ordering convention and pyshtools'/healpy's normalization conventions — see the `Convert_*`/`Healpix_to_my1D` helpers in §6.6). Finally, if `post_irr_gravdark=True`, gravity darkening is applied to this *final*, already-redistributed temperature instead of to the pre-diffusion base temperature.

### `Spherical_coefficients(lmax, ndigit, verbose)` / `Spherical_coefficients_custom(vals, lmax, ndigit, verbose)`

Decompose the current temperature map (or an arbitrary facet-valued quantity `vals`, for diagnostics — e.g. `coschi` in `Plot_temperature_maps`) into spherical-harmonic coefficients. Two code paths depending on tessellation:
- **icosahedron**: uses `Utils.Spherical_harmonics.Decomposition` directly (the same projection-integral machinery as `Star_temperature`).
- **HEALPix**: uses `healpy.map2alm` (a fast spherical-harmonic transform library built for HEALPix grids specifically) and then converts the resulting complex, `orthonormal`-normalized, `healpy`-ordered coefficient array into Icarus's own convention: real-valued, Schmidt-normalized, `csphase=-1`, and ordered `[00, 1-1, 10, 11, 2-2, ...]` — via `Healpix_to_my1D` (reindex) and `pyshtools`'s `SHCoeffs.convert()` (renormalize/change phase convention/switch complex↔real).

### `Plot_temperature_maps(...)`
A diagnostic-only plotting routine: renders the direct-heating map (`self.tdh_lm`), the redistribution correction (`self.dteff_lm`), and their sum, each as a 2-D colatitude/longitude image via `Heat_redistribution.Plot_SH_2D` (§6.6), optionally overlaying the irradiation terminator (`coschi=0` contour) for reference.

---

## 6. `Core/Heat_redistribution.py` — the diffusion+convection PDE solver

### 6.1 The physics problem

This module solves, on the surface of a sphere, a steady-state **nonlinear heat diffusion-with-convection equation**, in spherical-harmonic space rather than on a physical grid. Conceptually the PDE being solved (see the source terms built in `__call__`, §6.2) is a balance between:
- **radiative cooling**: `sigma * T^4` (Stefan-Boltzmann emission),
- **direct heating**: `sigma * T0^4` (the "input" temperature field before any redistribution — from irradiation/gravity darkening/spots — supplied as `T0lm`),
- **nonlinear thermal diffusion**: a term of the form `div( kappa*T^k * grad(T) )` on the sphere, with a power-law-temperature-dependent conductivity `kappa*T^k` (`k` = `difindex`), representing (per the module's physical motivation, heat redistribution models for irradiated exoplanets/companions) a temperature-dependent thermal conductivity,
- **advection by a prescribed zonal (longitude-only-varying-with-latitude) wind/convection field**, `polar_convection_profile`.

Rather than solving this on a physical grid (finite differences/finite elements), the code works entirely in **spherical-harmonic coefficient space**: differential operators (Laplacian, `d/dtheta`, `d/dphi`) become *matrices* acting on the coefficient vector, and products of fields (e.g. `T^k * grad(T)`) are handled via a precomputed **spherical-harmonic multiplication tensor** (§6.5) that expresses "multiply two functions given as SH coefficients" as a bilinear operation directly in coefficient space, without ever going back to a physical grid for that step (though the actual iteration *does* round-trip through a physical Gauss-Legendre-Quadrature grid for the nonlinear powers `T^n`, since raising to a fractional/negative power isn't linear in coefficient space).

### 6.2 `class Redistribution_solver`

#### `__init__(self, lmax, polar_convection_profile, SHMultiplicator_file)`
Precomputes everything that depends only on `lmax` (not on the actual temperature field), since it will be reused every time `__call__` runs during a fit:
- `self.multsp = MultiplySH_sparse(...)`: the multiplication tensor (§6.5), loaded from `SHMultiplicator_file` if given (this is by far the most expensive thing to compute from scratch, hence cacheable to disk — this is almost certainly what the large `SHmultiplicators_schmidt_csphase-*_lmax*.npz` files at the repository root are: precomputed multiplication tensors for specific `lmax` values, generated by the `Save_multiplicators` method (§6.5) and referenced from the `gen_SH_lmax*.out` batch-job log files also present at the repo root).
- `self.mat_Lapl = Matrix_Laplacian(lmax)`: the **spherical Laplacian operator** in coefficient space — diagonal, with the well-known eigenvalue `-l(l+1)` for each `Y_lm` (spherical harmonics are eigenfunctions of the Laplace-Beltrami operator on the sphere).
- `self.mat_dtheta`, `self.mat_dphi`: matrices implementing `d/dtheta` and `d/dphi` on a spherical-harmonic coefficient vector (§6.3).
- Gauss-Legendre-Quadrature (GLQ) grid colatitudes (`self.sinthetas`), needed to convert `d/dphi` into a proper physical gradient component (`(1/sin theta) * d/dphi`, the standard spherical gradient in the azimuthal direction).
- If a convection profile function is supplied, stores it as `self.fconv` (otherwise sets it `None`, disabling the convection term entirely).

#### `__call__(self, kappa, diffusion_index, T0lm, args_convection_profile, maxit, eps, verbose)`
The actual nonlinear solve. Physically, the code is finding the steady-state coefficient vector `T` (via successive linearization) satisfying (schematically, and dropping the diffusion term's various pieces for clarity — see below for the full expansion):
```
sigma*T^4  -  sigma*T0^4  -  kappa * div( T^k * grad T )  -  advection(T)  =  0
```
Rather than solving this nonlinear equation directly, the code **linearizes** it around the current guess `T_n` at each iteration and solves the resulting *linear* system for a correction `c` such that `T_{n+1} = T_n + c` is closer to satisfying the equation — a Newton-like fixed-point iteration on the coefficient vector:

1. Compute `T0 = T0lm` on a physical GLQ grid, and `T0^4` (both grid-space and coefficient-space versions) — the fixed "target"/source term.
2. `Tmax = max(T0)`, `kappamax = kappa * Tmax^difindex` — a normalization constant for the diffusion coefficient (so `kappa*T^k` is expressed relative to the hottest point on the star).
3. If a convection profile is set, evaluate it on the GLQ grid (`Create_SHGrid_from_func`) and decompose it into coefficients `self.coefconv`, then build the (fixed, independent of `T`) **convection matrix** `self.matconv` (§6.4).
4. The **outer loop** over `difindex` steps from `0` up to the requested `diffusion_index` in unit increments (or runs exactly once if `diffusion_index=0`) — this progressively "ramps up" the nonlinearity, using the converged solution at a lower power-law index as the starting guess for the next, which is a standard continuation/homotopy technique to help Newton-type iteration converge for a strongly nonlinear problem instead of attempting the full nonlinearity in one jump.
5. The **inner loop** (up to `maxit` iterations, or until the correction norm `nclm` drops below `eps`) does, at each step, given the current guess `T_n` (coefficients `Tnlm`):
   - Compute `T_n`, `T_n^3`, `T_n^4`, and the power-law diffusion terms `T_n^k`, `T_n^{k-1}`, `T_n^{k-2}` on the physical grid (`k` = current `difindex`), each transformed to coefficient space as needed.
   - Compute the coefficient-space derivatives `dT_n/dtheta`, `dT_n/dphi`, and `Laplacian(T_n)` via the precomputed matrices, then various physical-grid combinations needed for the (generalized, power-law-conductivity) diffusion operator: `(grad T_n)^2 = (dT/dtheta)^2 + (1/sin(theta) * dT/dphi)^2`, and products like `T_n^{k-1}*dT_n/dtheta`.
   - **Linearize the emission term**: `d(sigma*T^4)/dT ≈ 4*sigma*T_n^3`, giving `self.alphalm = -4*sigma*T_n^3` (in coefficient space) — this becomes the diagonal-ish "damping" term of the linear system.
   - **Source term** `slm`: the residual of the full nonlinear equation evaluated at the current guess, i.e. `sigma*(T_n^4 - T0^4) - kappamax*(T_n^k * Laplacian(T_n) + k*T_n^{k-1}*(grad T_n)^2)` (the second piece is the divergence-form expansion `div(T^k grad T) = T^k*Laplacian(T) + k*T^{k-1}*|grad T|^2`, a standard vector-calculus identity for a power-law-nonlinear diffusion operator), minus the convection contribution if enabled.
   - **Assemble the linear operator matrix** `mat`, combining: (a) the linearized emission term (`alphalm`, turned into a matrix via the SH-multiplication tensor, §6.5, since multiplying two SH-decomposed fields together isn't diagonal in coefficient space), (b) four diffusion-term pieces (`mat_dif1..4`, each built the same way — multiplying a power of `T_n` or its derivatives by the derivative/Laplacian *matrix operators* `mat_Lapl`/`mat_dtheta`/`mat_dphi`, combined with the `difindex` power-rule coefficients from differentiating `T^k` and `|grad T|^2`), and (c) the fixed convection matrix.
   - **Solve** the linear system `mat @ clm = slm` for the correction `clm = mat^{-1} @ slm` (direct dense-matrix inversion, `np.linalg.inv`, since the coefficient-space matrices are small — `(lmax+1)^2` square — even for fairly high `lmax`).
   - Accumulate the total correction `dTlm += clm` and update the guess `Tnlm += clm`; `nclm = |clm|` is the convergence metric.
6. After the loops finish, if `maxit > 1` (i.e. the caller actually wants iteration to convergence, not just the single linearized solve), print a convergence/non-convergence message and return `(dTlm + clm, converged)` — the **total temperature correction coefficients** (to be added to `T0lm`, as done in `Star_diffusion._Calc_teff`) and a success flag. If `maxit == 1`, the function is being used purely as a single linear solve of the *linearized* diffusion equation (no attempt at full nonlinear convergence), and returns just that single correction.

#### `Matrix_convection(self)`
Builds the (fixed, `T`-independent) linear operator representing advection by the prescribed convection/wind profile, delegating the actual heavy-lifting sparse-tensor contraction to the compiled `__Heat_redistribution__.Matrix_convection` Cython routine (§6.7) — this correspond to a term like `v(theta) * dT/dphi` (a purely zonal/longitudinal wind advecting temperature around lines of latitude, which is why `Polar_convection_profile.py`'s functions are all explicitly latitude-only in their physical intent even though they nominally accept a `phi` argument too — see §7).

### 6.3 `Matrix_Laplacian`, `Matrix_theta_derivative_realSH`, `Matrix_phi_derivative_realSH`

- `Matrix_Laplacian(lmax, kind)`: a diagonal matrix with entries `-l(l+1)` for the `(l,m)`-th coefficient — the exact eigenvalue of the Laplace-Beltrami operator on the unit sphere acting on `Y_lm` (a standard, exact result in spherical-harmonic analysis, needing no numerical approximation).
- `Matrix_theta_derivative_realSH(lmax)`: builds, column by column, the matrix representation of `d/dtheta` acting on a real-SH coefficient vector. It does this numerically-but-exactly by (a) computing `dP_lm(cos theta)/dtheta` analytically from the standard three-term recurrence for associated Legendre polynomial derivatives (`dP_lm/dtheta = [P_{l,m+1}*(l-m+1) - (l+1)*cos(theta)*P_lm] / sin(theta)`), (b) constructing the corresponding real-harmonic value on a GLQ grid, and (c) projecting that grid back onto the SH basis (`grid.expand(...)`) to read off which output coefficients each input basis function's `theta`-derivative maps to.
- `Matrix_phi_derivative_realSH(lmax)`: exact and purely algebraic — since `d/dphi` of `cos(m*phi)` is `-m*sin(m*phi)` and vice versa, the real-harmonic basis functions of `+m` and `-m` for the same `l` map into each other under `d/dphi`, scaled by `-m`; the matrix is built by directly placing `-m` at the `(i, i-2m)` "partner" index for every `(l,m)`.

### 6.4 The nonlinear-diffusion matrix assembly (inside `__call__`, §6.2 step 5)
Already covered above; the key conceptual point is that "multiply field A (in coefficient space) by field B (in coefficient space) and get the result in coefficient space" is *not* diagonal or simple, so it's implemented as `__Heat_redistribution__.Matrix_multiplication(...)`, turning a coefficient vector for one field into a matrix that, when applied to another field's coefficients, returns the SH-decomposition of their product — this is exactly what the SH-multiplication tensor of §6.5 encodes.

### 6.5 `class MultiplySH_sparse` and `SH_mult_coeffs_sparse`

**Problem**: given two functions on the sphere as SH coefficient vectors `sh1`, `sh2`, compute the SH coefficients of their product `sh1 * sh2` (as physical-space functions) — this requires **Gaunt-coefficient-like** structure constants `mu[l1,m1,l2,m2,l,m]` such that
```
Y_{l1,m1} * Y_{l2,m2} = sum_{l,m} mu[l1,m1,l2,m2,l,m] * Y_{l,m}
```
(this is exactly the spherical-harmonic analogue of a structure-constant/Clebsch-Gordan-like tensor for a triple product of spherical harmonics, i.e. related to Gaunt coefficients, though the code computes them numerically rather than via a closed-form 3j-symbol formula).

- `SH_mult_coeffs_sparse(lmax, ...)`: computes this tensor **numerically and brute-force**: for every pair `(l1,m1,l2,m2)` up to `lmax`, it sets a single-coefficient field `Y_{l1,m1}`, expands it to a physical GLQ grid, does the same for `Y_{l2,m2}`, multiplies the two grids pointwise (the actual physical-space product of the two basis functions), and decomposes the product back into SH coefficients — reading off the `(l,m)` entries above a numerical noise threshold `eps` as nonzero tensor entries. Because most `(l1,m1,l2,m2,l,m)` combinations vanish (angular-momentum "selection rules" — a product of degree-`l1` and degree-`l2` harmonics can only contain degrees `|l1-l2| <= l <= min(lmax, l1+l2)`), the result is stored **sparsely**: `mus` (nonzero coefficient values), `inds` (the corresponding `l` index), and `starts` (a CSR-style row-pointer array indexing into `mus`/`inds` for each `(i,j)` pair of input coefficients) — this is why the Cython/Fortran multiplication routines take exactly this `(mus, inds, starts)` triple as arguments (§6.7).
- `class MultiplySH_sparse`: a thin, reusable wrapper holding one such precomputed tensor (built fresh via `SH_mult_coeffs_sparse`, or loaded from a `.npz` file via `mult_coeff_file` — including logic to *truncate* a higher-`lmax` cached tensor down to a lower requested `lmax` on load, so one large precomputed file can serve multiple `lmax` values). Its `__call__(sh1, sh2)` performs the sparse tensor contraction directly in pure Python/NumPy (a slower reference implementation of the same operation the compiled `Matrix_multiplication` routine performs, but expressed as a direct vector product rather than assembling a full matrix — used only if one needs the *product itself* rather than the *matrix operator* form used inside the PDE solve). `Save_multiplicators(filename)` persists `mus`/`inds`/`starts` as a compressed `.npz` — almost certainly the origin of the large `SHmultiplicators_schmidt_csphase-*_lmax*.npz` cache files present in this repository.

### 6.6 Coefficient-format conversion & plotting utilities
- `Convert_psh_to_1Darray` / `Convert_1Darray_to_psh`: convert between `pyshtools`'s native `(2, lmax+1, lmax+1)` array layout (separate arrays for `m>=0` cosine-like and `m<0` sine-like terms) and this module's flat `[00, 1-1, 10, 11, ...]` 1-D ordering used everywhere else in the solver.
- `Healpix_to_my1D` / `My1D_to_Healpix`: convert between `healpy`'s complex `alm` packed-triangular-array convention (only non-negative `m` stored, since a real field's negative-`m` coefficients are the complex conjugate of the positive-`m` one) and the same flat real ordering, using the standard relation `a_{l,-m} = (-1)^m * conj(a_{l,m})` for a real spherical-harmonic expansion.
- `Grid_to_coeffs` / `Coeffs_to_grid`: convenience wrappers converting between a physical GLQ grid and the flat coefficient array, chaining through `pyshtools`.
- `Evaluate_coefs`, `Make_img_array`, `Plot_SH_2D`: diagnostic-only routines to evaluate an SH expansion at arbitrary points and render it as a 2-D colatitude/longitude image (used by `Star_diffusion.Plot_temperature_maps`).
- `Normfact(l,m)`: computes `(l+|m|)!/(l-|m|)!`, a normalization factor needed inside `Matrix_theta_derivative_realSH`'s real-harmonic basis-function construction (the standard normalization relating associated-Legendre-polynomial-based real harmonics to their un-normalized counterparts).

### 6.7 The compiled kernel — `Cython/__Heat_redistribution__.pyx` and `Heat_redistribution_tools.f90`

Both files implement **the same three routines twice**, once as a Cython extension (the one actually imported and used, per `from ..Cython import __Heat_redistribution__` at the top of `Heat_redistribution.py`) and once as an f2py-wrapped Fortran module (compiled separately, per CLAUDE.md, and not imported by `Heat_redistribution.py`, so this is an alternate/legacy compiled backend for the identical math rather than something actively dispatched between). All three routines perform the same sparse tensor contraction, just organized slightly differently:
- `Matrix_diffusion(mucoeffs, muinds, mustarts, alphalm)`: for each output `(i,j)` matrix entry, sums `mucoeffs[n]*alphalm[muinds[n]]` over the sparse-tensor entries `n` belonging to that `(i,j)` pair (i.e. directly implements the "multiply-tensor contracted against one field's coefficients gives a matrix" operation) — note per the fork's `Star.py`/`Heat_redistribution.py` audit this specific routine has no live Python-side caller today (`Heat_redistribution.py` only calls `Matrix_multiplication` and `Matrix_convection`); it's present in both compiled backends but currently unused.
- `Matrix_convection(mucoeffs, muinds, mustarts, coefconv, lmax)`: the same contraction, but additionally multiplies each result by `-m` (implementing the `d/dphi` piece of the advection term algebraically, folded directly into the tensor contraction rather than as a separate matrix multiply afterward, for efficiency) — this is the routine behind `Redistribution_solver.Matrix_convection`.
- `Matrix_multiplication(mucoeffs, muinds, mustarts, coefmultfunc)`: the generic version with no extra `-m` factor — the routine behind every `mat_dif*`/`mat` assembly step inside `Redistribution_solver.__call__`.

---

## 7. `Core/Polar_convection_profile.py`

A small library of candidate **zonal wind / convection velocity profiles as a function of latitude**, selected *by name* (a string looked up via `getattr`) in `Star_diffusion.__init__`, then passed into `Redistribution_solver` as `self.fconv`. Despite formally taking both `theta` (colatitude) and `phi` (longitude) as arguments (required by the `Create_SHGrid_from_func` calling convention, §6.6), every profile except `Gauss_flip` is explicitly latitude-only — physically representing a purely zonal (east-west) wind pattern whose strength varies with latitude but not longitude, consistent with the advection term in the PDE only involving `d/dphi` (§6.2/6.4):
- `Uniform_angular_velocity(theta,phi,amplitude)`: a constant `amplitude`, independent of position — solid-body zonal rotation.
- `Gauss(theta,phi,amplitude,width,centre)`: a Gaussian bump in colatitude, `amplitude*exp(-0.5*((theta-centre)/width)^2)` — a jet confined to one latitude band.
- `Gauss_flip(theta,phi,amplitude,width,centre)`: the same Gaussian belt, but with its sign flipped in the opposite (`phi >= pi`) hemisphere — a wind pattern that reverses direction across one meridian.
- `Bizone_opposite(theta,phi,amplitude,thetac)`: a step function — `+amplitude` within `|pi/2 - theta| < thetac` of the equator, `-amplitude` elsewhere — two zones of opposite-direction flow, explicitly noted to reproduce the model of Kandel & Romani (2020).
- `GaussHermite3(theta,phi,amplitude0..3,scale)`: a **Gauss-Hermite expansion** in the northward coordinate `y = (pi/2-theta)/scale`, `gaussian(y)*(A0 + A1*H1(y) + A2*H2(y) + A3*H3(y))` with `H1,H2,H3` the (physicists') Hermite polynomials built up via their standard recurrence `H_{n+1}=2y*H_n - 2n*H_{n-1}`. The docstring explains the physical motivation: Showman (2011) showed that in a shallow-water atmospheric-dynamics model, the meridional (north-south) structure of circulation is naturally expanded in exactly this basis, and the first few terms already capture the qualitative behaviour — so this profile is a physically-motivated low-order expansion of a real atmospheric-circulation solution, generalizing the single-Gaussian `Gauss` profile (recovered exactly when `amplitude1=amplitude2=amplitude3=0`).

---

## 8. `Core/Star_spectro.py` — `class Star_spectro(Star)`

The thinnest variant: identical to the base `Star` in every respect (uses `Star`'s default `_Calc_teff`, i.e. plain gravity-darkening + irradiation, no spots/diffusion) except that it overrides `Flux_doppler` to take an explicit `wav` (wavelength array) argument and pass it straight through to a spectroscopic atmosphere grid's `Get_flux_doppler`, since spectroscopic flux is inherently wavelength-resolved (a full spectrum per facet, Doppler-shifted per facet's line-of-sight velocity, then summed) rather than the single-number-per-facet photometric case. The velocity computation (`_Velocity_surface`) and the general Doppler-dispatch logic are otherwise identical to `Star.Flux_doppler` (§1.3), just narrowed to always assume a spectroscopic grid rather than branching on grid type.

---

## 9. `CoreBinary/StarBinary.py` — `class StarBinary(object)`

Where `Star` (and its variants) models **one** star, `StarBinary` combines **two** independent `Star` instances (`self.primary`, `self.secondary` — despite the names, either one can be the irradiated/tidally-distorted companion; "primary" here just means "the star passed as the first argument") into a full binary light curve, including **eclipses**.

### `__init__(self, ndiv1, ndiv2, atmo_grid, read)`
Builds `self.primary`/`self.secondary` as `Core.Star(...)` instances (constructed by name via `Core.Star`, so any `Star_*` subclass exposed through `Core.__init__`'s namespace could in principle be substituted, though as written this always builds the plain base class). Supports an optional **dual-resolution** scheme per star: if `ndiv1`/`ndiv2` is a 2-element `[low, high]` pair rather than a single integer, a second, finer-tessellated `Star` (`primary_hd`/`secondary_hd`) is also built, along with a **triangle-association map** (`ind_subsampling1`/`2`, built via the Cython `Utils.Tessellation.Match_triangles`/`Match_subtriangles`, which geometrically match each high-resolution facet to the coarser facet it subdivides) — this lets the code use the cheap coarse mesh for out-of-eclipse phases and the expensive fine mesh only during partial eclipses, where resolving the eclipsed boundary accurately actually matters.

### `Make_surface(q, omega1, omega2, filling1, filling2, temp1, temp2, tempgrav1, tempgrav2, tirr1, tirr2, porb, k1, incl, normalize)`
Calls `Make_surface` on `self.primary` (and `primary_hd`, if present) with the given `q, omega1, filling1, temp1, tempgrav1, tirr1, porb, k1, incl`, and on `self.secondary` (and `secondary_hd`) with the **inverted** mass ratio `1/q` and **inverted, rescaled** velocity `k1/q` (since if `k1` is defined as the *primary's* orbit's RV semi-amplitude, the secondary orbits with amplitude `K2 = K1/q` by the definition of the binary mass ratio and the constancy of the centre-of-mass -- from `M1*K1 = M2*K2 => K2 = K1*(M1/M2) = K1/q`).

If dual resolution is used, `normalize1`/`normalize2` (the `_hd`-to-regular flux ratio at a reference phase, `0.5`) are computed so that switching between the coarse and fine mesh mid-lightcurve doesn't introduce a visible flux discontinuity purely from tessellation-resolution differences.

Then it works out, **once per surface configuration** (not per phase — this is deliberately factored out of the per-phase flux evaluation for speed), whether the two stars' sky-projected disks can ever overlap at all, using the maximum/minimum radii (`r1max/min`, `r2max/min`, from `Star.rc`) of each star and the orbital inclination:
```
overlap = ( |cos(incl)| - r1max - r2max ) < 0
```
(geometrically: the closest possible sky-plane separation between the star centres, at superior/inferior conjunction, is `|cos(incl)|` in units of orbital separation; if that's smaller than the sum of the two stars' maximum apparent radii, an eclipse is geometrically possible at some phase). If an overlap is possible, `scipy.optimize.newton` is used to solve for the orbital phase at which the projected centre-to-centre separation `sqrt(cos²i + sin²i·sin²phase)` (the standard sky-plane separation formula for a circular orbit seen at inclination `i`, from "Kallrath & Milone", per the in-code comment) exactly equals `r1max+r2max` — this `overlap_phs` marks the phase range within which an eclipse is possible. A similar root-find determines whether a **total** eclipse (one star's disk entirely covering the other) ever occurs, and at what phase it begins, by comparing to `r_min` of the occulting star and `r_max` of the eclipsed one.

### `Occultation(self, phase, debug=False)`
A **fast, geometry-only** classifier — given the phase and the precomputed `overlap_phs`/`full_eclipse_phs1,2` from `Make_surface`, returns for each star one of `"none"`, `"full"`, `"partial"`, or `"partial_hd"` (partial, with a high-resolution mesh available) without doing any actual pixel-by-pixel occultation calculation — this cheap classification lets `Flux_eclipse` skip the expensive per-facet occultation geometry entirely outside of eclipse phases.

### `Flux(self, phase, atmo_grid, nosum)`
The **eclipse-blind** flux: simply sums `self.primary.Flux(phase, ...)` and `self.secondary.Flux(phase+0.5, ...)` (the `+0.5` phase offset for the secondary reflects the convention, stated in the class docstring, that the primary is at inferior conjunction at `phase=0` and the secondary at inferior conjunction exactly half an orbit later). No occultation/eclipse geometry is applied at all — useful for e.g. quickly checking the ellipsoidal-variation-only light curve shape, or for phases known in advance to be eclipse-free.

### `Flux_eclipse(self, phase, atmo_grid, ntheta, doppler1, doppler2, nosum)`
The eclipse-aware flux calculation, and the one actually used for realistic light-curve fitting. For each star, dispatches on the `Occultation()` classification:
- `"full"`: flux is exactly `0` (completely hidden).
- `"none"`: ordinary, unobstructed `Star.Flux(...)`, scaled by the dual-resolution `normalize` factor.
- `"partial"` / `"partial_hd"`: uses `Utils.Eclipse.Occultation_approx` — a hidden-surface-removal algorithm that computes, for every facet on the eclipsed star, a **weight from 0 to 3** indicating how much of that facet's small circular/triangular outline is covered by the other star's projected silhouette (`self.secondary.Outline(ntheta)`/`self.primary.Outline(ntheta)`, i.e. the eclipsing star's outline sampled at `ntheta` position angles — see `Star.Outline`, §1.3). Facets with weight `< 3` (not fully covered) contribute their flux scaled by `1 - weight/3` (a coarse "how much of me is still visible" fractional-coverage approximation); fully covered facets (weight `= 3`) are excluded via the `mu>0` and `weight<3` index mask before the sum. The `partial_hd` branch runs the identical occultation-weight calculation on the finer `_hd` mesh, then **downsamples** the per-facet weights back onto the coarse mesh via `Utils.Eclipse.Weights_transit` (using the `ind_subsampling` association map from `__init__`) before applying them — this is the payoff of building the dual-resolution mesh: eclipse-boundary geometry is computed at high resolution (where the boundary actually needs it) but the flux-per-facet lookup and summation still happens efficiently on/near the coarse mesh's facet count.

(Note: `Utils.Eclipse.Occultation_approx`/`Weights_transit` themselves live in `Utils/Eclipse.py`, outside this document's scope, and are only described here at the level needed to understand what `StarBinary` does with their outputs.)

### `Flux_doppler(self, phase, atmo_grid, velocity1, velocity2)`
The Doppler-aware analogue of `Flux`: calls `primary.Flux_doppler`/`secondary.Flux_doppler` with independent extra systemic `velocity1`/`velocity2` offsets and sums. (No eclipse handling — this method does not have an eclipse-aware counterpart in the current code, unlike photometric `Flux`/`Flux_eclipse`.)

---

## Summary of the overall data/call flow through this module group

```
Star.__init__            -> _Tessellate_healpix / _Tessellate_icosahedron   (once, fixed mesh)
Star.Make_surface(...)   -> _Surface()            (Roche potential shape: Utils.Binary.Get_potential/Saddle/Radii)
                          -> _Calc_teff(...)       (temperature map: overridden per Star_* subclass)
                                 Star:              gravity darkening + irradiation
                                 Star_temperature:  spherical-harmonic map + gravity darkening + irradiation
                                 Star_spots:        base + Gaussian spots + gravity darkening + irradiation
                                 Star_diffusion:    base + spots + irradiation -> Heat_redistribution.Redistribution_solver (nonlinear PDE) -> recompose
                          -> _Orbital_parameters()  (Kepler's laws: masses, separation from q, k1, porb, incl)
Star.Flux*/Mag_flux*/Keff(phase)  -> _Mu (visibility), _Velocity_surface (Doppler), atmo_grid.Get_flux* (Atmosphere module, out of scope)
StarBinary.Make_surface  -> Star.Make_surface x2 (mirrored q/k1 for the secondary) + eclipse-geometry precomputation
StarBinary.Occultation/Flux_eclipse(phase) -> Utils.Eclipse.Occultation_approx/Weights_transit (out of scope) + Star.Outline/Flux
```


---


# Part 2: Compiled Numerics and Atmosphere Models

## Icarus Documentation, Part 1: Compiled Numerics (`Cython/`) and Atmosphere Models (`Atmosphere/`)

This document explains, file by file, the compiled interpolation/root-finding kernels in `icarus/src/Icarus/Cython/` and the atmosphere-grid classes in `icarus/src/Icarus/Atmosphere/` that sit on top of them. Together these two folders form the "flux engine" of Icarus: given a star's surface (temperature, gravity, viewing angle, velocity at every little patch of its surface — computed by the `Core/` layer, documented separately), they answer the question *"how much light reaches the observer, and at what wavelengths?"*

## How to read this document

Each `.pyx` file compiles to a `.so` shared library that Python imports like a normal module (e.g. `Icarus.Cython.__Grid__`). None of the 6 Cython files define any classes — they are pure function libraries of tight numerical loops. The Atmosphere `.py` files define classes that *wrap* those raw arrays with physical meaning (axes labelled `logtemp`, `logg`, `mu`, `wav`) and *call* the Cython functions to do the actual arithmetic. So the natural reading order is: Cython math primitives first, then the atmosphere classes that assemble them into something astrophysically useful.

---

# PART 1 — `icarus/src/Icarus/Cython/`

## `__Binary__.pyx` — orbital geometry and the Roche potential

**Core functionality.** This file answers two geometric questions about a star in a binary: "how far from the star's centre does its surface extend in direction (x,y,z)?" and "where is the saddle point (the inner Lagrangian point, L1) between the two stars?" Both questions are solved not with a closed-form formula, but by numerically finding the root of an equation, using Newton's method.

**The physics and math.**

In a binary star system that has settled into a circular orbit with synchronous (or near-synchronous) rotation, it is convenient to work in a frame that co-rotates with the orbit. In this frame, gravity from both stars plus the centrifugal force from rotation combine into a single, time-independent "effective potential" — the **Roche potential**. Normalizing all distances by the orbital separation `a`, and letting `q = M2/M1` (mass of the companion divided by mass of the star we're modelling), the dimensionless Roche potential at a point `(x, y, z)` is:

```
Psi(x, y, z) = 1/r_c + q/r_x - q*x + (q+1)/2 * omega^2 * (x^2 + y^2)
```

where:
- `r_c = sqrt(x^2 + y^2 + z^2)` is the distance from the *modelled* star's centre,
- `r_x = sqrt(r_c^2 + 1 - 2x)` is the distance from the *companion* star (which sits at `(1,0,0)`),
- `omega` is the "co-rotation factor" (rotation period / orbital period; `omega=1` means the star is tidally locked, always showing the same face to its companion, like the Moon does to the Earth),
- the term `-q*x` is a "fictitious force" term that arises from working in a frame centred on star 1 rather than the true centre of mass (a standard trick in the Roche-lobe literature), and
- the `(q+1)/2 * omega^2 * (x^2+y^2)` term is the centrifugal potential from being in a rotating frame (only `x` and `y` appear because rotation is about the `z`-axis, so points along `z` feel no centrifugal force).

The surface of the star is defined as an *equipotential surface*: the set of points where `Psi(x,y,z) = Psi_0` for some constant `Psi_0` set by how "full" the star is relative to its Roche lobe (the maximum possible equipotential before mass would spill onto the companion). So, to find the radius of the star in a given direction `(cosx, cosy, cosz)` (a unit vector), you need to solve:

```
Psi(r*cosx, r*cosy, r*cosz) = Psi_0    for r
```

This is a 1D root-finding problem, solved here with **Newton-Raphson iteration**: starting from a guess `r_try`, repeatedly refine it using

```
r_new = r - (Psi(r) - Psi_0) / (dPsi/dr)
```

where `dPsi/dr` is computed via the chain rule from the partial derivatives `dPsi/dx`, `dPsi/dy`, `dPsi/dz` (which the code computes analytically — see the `dpsidx`, `dpsidy`, `dpsidz` lines) projected onto the direction `(cosx,cosy,cosz)`. The loop runs until the correction `dr` is smaller than `1e-5` or a maximum of 50 iterations is reached (in which case it gives up and returns the sentinel value `-99.99`, signalling "no convergence" to the caller). There's also a safety clamp: if a Newton step would send `r` negative (physically nonsensical), the step is halved instead (`r = 0.5*r`) — a simple damping trick to keep Newton's method from diverging.

The **saddle point** (`Saddle`) is a related but distinct problem: instead of finding where the potential equals a *given* value along a *given* direction, it finds the point *along the x-axis* (between the two stars, since that's where L1 lies) where the *derivative* of the potential vanishes — i.e., `dPsi/dx = 0`. This is the classic Lagrange L1 point: the point where the gravitational pulls of the two stars and the centrifugal force exactly balance. Since we're now finding a root of `dPsi/dx = 0` rather than of `Psi - Psi_0 = 0`, Newton's method here uses the *second* derivative `d²Psi/dx²` instead of the first:

```
x_new = x - (dPsi/dx) / (d²Psi/dx²)
```

The value of `Psi` at the saddle point is the maximum possible equipotential a star can have before it overflows onto its companion (Roche-lobe overflow) — this is what the `Star.py` code (documented separately) uses to define "the star exactly fills its Roche lobe."

**Functions in this file:**
- `Radius(cosx, cosy, cosz, psi0, rtry, q, omega=1.)` — solves for the radius in a *single* direction (returns a scalar). Used when only one surface point is needed.
- `Radii(cosx, cosy, cosz, psi0, rtry, q, omega=1.)` — the vectorized version: given arrays of directions, loops over all of them (in compiled C, so this is fast even for thousands of surface elements) and returns an array of radii. This is what `Star.py`'s `_Surface()` method calls to tessellate the whole stellar surface at once.
- `Saddle(x, q, omega=1.)` — finds the L1 point location and, indirectly (via evaluating `Psi` there), the critical Roche-lobe potential.

**Data flow.** These are the innermost geometry primitives. `Core/Star.py`'s `_Radius`, `_Saddle`, and `Make_surface` machinery calls `Icarus.Cython.__Binary__.Radii`/`Saddle` once per surface-recalculation, with `q` and `omega` coming from the fitted binary parameters and `psi0` coming from the filling factor times the critical Roche potential. Nothing calls back *into* Python from here — this is a leaf module with no dependencies beyond `numpy` and the C math library (`fabs`, `sqrt`).

---

## `__Grid__.pyx` — 3D photometric flux interpolation

**Core functionality.** Once `Core/Star.py` has computed, for every little patch ("surface element") of the visible stellar surface, its effective temperature and surface gravity, and once we know the viewing angle `mu = cos(angle to observer)` for that patch, we need to know how much light it emits toward us. That information lives in a **precomputed atmosphere model grid**: a 3D lookup table of `log(flux)` as a function of `(log T_eff, log g, mu)`, built ahead of time from stellar atmosphere physics codes (e.g. ATLAS9, PHOENIX/BTSettl). This file performs fast **trilinear interpolation** on that grid, and immediately sums (integrates) the contribution of every surface element into a single total flux.

**The physics and math.**

Trilinear interpolation is the natural 3D extension of "connect the dots with a straight line": given a value known at the 8 corners of a little cuboid in `(logT, logg, mu)` space, and a query point somewhere inside that cuboid, the interpolated value is a weighted average of the 8 corners, with weights that are products of 1D linear weights along each axis. If `w_x` is how far (as a fraction, 0 to 1) the query point sits between the grid points `j0x` and `j1x=j0x+1` along axis x (and similarly `w_y`, `w_z`), then for a cell with corner values `f(j0,j0,j0) ... f(j1,j1,j1)`:

```
f_interp = (1-w_x)(1-w_y)(1-w_z) f(j0x,j0y,j0z) + w_x(1-w_y)(1-w_z) f(j1x,j0y,j0z)
         + (1-w_x)w_y(1-w_z) f(j0x,j1y,j0z) + w_x w_y (1-w_z) f(j1x,j1y,j0z)
         + (1-w_x)(1-w_y)w_z f(j0x,j0y,j1z) + w_x(1-w_y)w_z f(j1x,j0y,j1z)
         + (1-w_x)w_y w_z f(j0x,j1y,j1z) + w_x w_y w_z f(j1x,j1y,j1z)
```

This is exactly what the nested expressions like
```
w1z*(w0y*(w0x*grid[j0x,j0y,j1z] + w1x*grid[j1x,j0y,j1z]) + w1y*(...)) + w0z*(...)
```
compute — just written as nested products instead of a flat 8-term sum (mathematically identical, just factored for fewer multiplications). Since the grid stores `log(flux)`, the actual flux contribution of one surface element is `exp(f_interp)`.

To get the *total observed flux*, you don't just add up the flux from each element — you need to weight by (a) the physical **area** of each surface element (bigger patches contribute more light) and (b) the projection factor `mu` (a patch tilted away from the observer contributes less light per unit area — this is Lambert's cosine law for an emitting surface, in the same spirit as `mu` weighting the visibility and foreshortening of each patch). So the summed flux is:

```
F_total = sum_i  exp(f_interp,i) * area_i * mu_i
```

which is exactly the line `flux += exp(tmp_interp_val) * area[i] * val_mu[i]` in `Interp_photometry`.

**Doppler boosting.** When surface elements move toward or away from the observer (due to orbital motion or stellar rotation), two relativistic effects change the flux even at fixed intrinsic emission: (1) the wavelength is Doppler-shifted, which for a fixed photometric bandpass changes how much flux falls inside that band, and (2) relativistic beaming (aberration) concentrates more light in the direction of motion. To first order in `v/c` these combine into a single linear "boosting" correction. This file implements the version where the boosting coefficient (`grid_doppler`, itself interpolated trilinearly just like the flux, since the size of the boosting correction can itself depend on temperature/gravity/angle) multiplies the velocity:

```
F_total = sum_i exp(f_interp,i) * area_i * mu_i * (1 + boost_i * v_i)
```

(see `Interp_photometry_doppler`). The full physical derivation of the boosting coefficient (`~5` for a flux-per-wavelength spectrum with a flat spectral index, from the Lorentz-invariance of `I_nu/nu^3`) is spelled out explicitly in `__GridSpectro__.pyx`'s docstring — see that section below for the equations.

**Functions in this file** (all take pre-computed interpolation weights `wteff/wlogg/wmu` and lower-corner indices `jteff/jlogg/jmu` — these come from `Utils.Series.Getaxispos_vector`, documented in `__Series__.pyx` below):
- `Interp_3Dgrid(grid, wx, wy, wz, jx, jy, jz)` — the generic trilinear interpolator with no physical weighting or summing; used for interpolating the Doppler-boosting-factor grid itself (`AtmoGridDoppler.Get_boost`).
- `Interp_photometry(...)` — the main "get total flux" routine: interpolate + weight by area/mu + sum over the whole surface. Returns one number (or a small array if evaluated for e.g. multiple photometric bands or times).
- `Interp_photometry_details(...)` — same as above but *also* returns flux-weighted radial velocity (`Keff`, i.e. what a spectrograph would report as the projected line-of-sight velocity of the whole star: the area/mu/flux-weighted average of each element's own velocity), an estimated `vsini` (from the flux-weighted *second moment* of velocity minus the square of the first moment — i.e. the standard deviation of velocity across the visible disc, a proxy for projected rotational broadening), and a flux-weighted effective temperature.
- `Interp_photometry_doppler(...)` / `Interp_photometry_doppler_nosum(...)` — same idea as `Interp_photometry`, but each element's flux contribution also gets multiplied by `(1 + boost*v)`. The `_nosum` variant returns the *per-element* array instead of collapsing it to one number (useful for diagnostics/plotting, or when the caller wants to do the sum itself after further processing).
- `Interp_photometry_nosum(...)` — plain per-element flux without Doppler boosting and without summing.

**Data flow.** Called exclusively from `Icarus.Atmosphere.Atmo.AtmoGridPhot`'s `Get_flux*` family of methods (see Part 2). Those methods are in turn called by the `Photometry` classes in `icarus/src/Icarus/Photometry/`, which orchestrate "take a surface from `Core.Star`, feed its temperature/gravity/mu/velocity arrays into an atmosphere grid, get back a flux, compare to observed data."

---

## `__GridSpectro__.pyx` — 4D spectroscopic interpolation with Doppler shifting

**Core functionality.** This is the spectroscopic sibling of `__Grid__.pyx`. Instead of a single flux number per surface element (as in one photometric band), each surface element now has an entire *spectrum* — flux as a function of wavelength. The atmosphere grid is therefore 4-dimensional: `(logT, logg, mu, wavelength)`. Additionally, each surface element's spectrum must be Doppler-*shifted* (not just boosted) according to its individual line-of-sight velocity before everything is summed, because different parts of the star move at different velocities (this is what produces the characteristic asymmetric, broadened spectral line shapes seen in eclipsing/irradiated binaries).

**The physics and math.**

For each surface element with velocity `v` (in units of `c`, positive = moving away/redshift), a photon that starts out at rest-frame wavelength `lambda'` in the star's atmosphere model is observed at wavelength `lambda = lambda' * (1+v)` (to first order in `v/c`, the non-relativistic Doppler formula). So, to know what flux the *observer's* wavelength grid `wav[k]` receives from this surface element, you must go and look up the *rest-frame* wavelength `lambda' = wav[k] / (1+v) approx wav[k] * (1-v)` in the atmosphere grid. That's exactly the line:

```python
tmp_wav = (wav[k]*(1-val_vel[i])-wav0)/dwav
```

which converts the Doppler-corrected rest-frame wavelength into a *fractional index* into the grid's regularly-spaced wavelength axis (`wav0` = first grid wavelength, `dwav` = grid spacing), using the C library function `modf` to split that fractional index into its integer part (`j0wav`, via `<long>tmp_jwav`) and fractional remainder (`w1wav`, the interpolation weight) in one call — this is a small but neat trick: `modf(x, &intpart)` returns the fractional part of `x` and simultaneously writes the integer part into `intpart`.

Having found the local wavelength-axis position, the code performs a full **quadrilinear** interpolation (4D generalization of the trilinear scheme above — 16 corners now: 8 in `(logT,logg,mu)` at the lower wavelength bin, 8 at the upper) to get the emergent specific intensity at that rest-frame wavelength.

**Why does the flux need boosting by `(1-5v)` and not just a wavelength shift?** The docstring in the code lays out the derivation explicitly, and it's worth walking through carefully. The key physical fact is that specific intensity per unit frequency divided by frequency cubed, `I_nu / nu^3`, is a *Lorentz invariant* — this is a standard result from special relativity / radiative transfer (it follows from the invariance of photon phase-space density). Converting to specific intensity per unit *wavelength* via `I_lambda = I_nu * |dnu/dlambda| = I_nu * (c/lambda^2)`, and using `nu proportional 1/lambda`, one finds that `I_lambda / nu^5` is the invariant quantity instead (there's a factor of `nu^2` from the two derivatives of `1/lambda` compared to `I_nu`). So:

```
I(nu) = (nu/nu')^3 * I'(nu')          [nu-invariant form]
I(lambda) = (nu/nu')^5 * I'(lambda')  [lambda-invariant form, note the exponent becomes 5]
```

Using the non-relativistic Doppler relation `nu/nu' ~ 1 + v/c` (photon frequency measured by observer over frequency in the source's rest frame — note the *frequency* ratio is `1+v/c` for a receding source's frequency being redshifted down when observed... here the code's sign convention has `nu/nu' = 1+v/c`) and the binomial approximation `(1+x)^n approx 1+nx` for small `x`:

```
(nu/nu')^5 approx 1 + 5v/c
```

So a spectral flux (flux per unit wavelength) observed from a source moving with velocity `v` gets multiplied by `(1 + 5*v/c)` relative to the same source at rest — this is the **Doppler boosting** correction, distinct from and in addition to the wavelength shift itself. The code applies this as `spec[k] += exp(tmp_interp_val) * area[i] * val_mu[i] * (1-5*val_vel[i])` — note the minus sign here versus the `+` sign in the docstring derivation; this is simply because of the specific sign convention Icarus uses internally for `val_vel` (this file defines positive `val_vel` as motion *toward* the observer/blueshift in its internal usage, opposite to the convention used when deriving the general formula in the docstring — the important physical content, the factor of 5 and its combination with the wavelength shift, is unambiguous and correctly implemented either way, since the two sign conventions are just used consistently with each other in the surrounding wavelength-shift formula too, `wav[k]*(1-val_vel[i])`).

There is also a numerical guard: `if not np.isnan(tmp_interp_val)`. Because the Doppler-shifted rest-frame wavelength can fall outside the atmosphere grid's tabulated range for extreme velocities, the interpolation can occasionally produce garbage; this check simply skips contaminated points rather than propagating `NaN` into the total sum.

**Functions in this file:**
- `Interp_spectroscopy(...)` — 4D interpolation and sum, *without* any Doppler shift (each surface element's spectrum sampled at the same rest wavelengths). Present in the compiled module but has no call sites elsewhere in the codebase in the current version — `AtmoGridSpectro` always uses the `_doppler` variants even when velocities happen to be zero.
- `Interp_spectroscopy_doppler(...)` — the full physics described above: per-element Doppler-shifted wavelength lookup, quadrilinear interpolation, boosting, and sum over the whole visible surface into one composite spectrum. This is the workhorse for synthesizing a model spectrum of an eclipsing/irradiated binary component.
- `Interp_spectroscopy_doppler_nosum(...)` — identical physics, but returns a 2D array `(wavelength, surface_element)` instead of summing over the surface — useful for surface Doppler-imaging-style diagnostics or when the caller needs the trailed spectrum (flux vs. wavelength vs. surface patch) rather than the composite.

**Data flow.** Called by `AtmoGridSpectro._Get_flux_doppler_CPU` (see Part 2), which is itself dispatched to by `AtmoGridSpectro.Get_flux_doppler` whenever the GPU backends (`cupy`/`pycuda`, documented below) are unavailable or not selected — which, on this particular machine (no GPU), is always. The `Spectroscopy`/`SpecRV` classes in `icarus/src/Icarus/Spectroscopy/` call `AtmoGridSpectro.Get_flux_doppler` when fitting spectroscopic/radial-velocity data.

---

## `__Heat_redistribution__.pyx` — sparse spherical-harmonic matrix assembly

**Core functionality.** This tiny (101-line) file provides three matrix-building subroutines used by the heat-redistribution PDE solver in `Core/Heat_redistribution.py` (documented in the Core/physics companion document). It is *not* about flux interpolation like the other Cython files — it's linear-algebra plumbing for solving a diffusion-and-convection equation for how absorbed irradiation flux spreads itself around a star's surface via spherical-harmonic expansion.

**The physics and math (brief, since the full PDE is documented alongside `Core/Heat_redistribution.py`).** The star's temperature-redistribution physics is represented in **spherical harmonic coefficient space**: rather than storing temperature as a value at each of thousands of surface grid points, it's stored as a few hundred spherical harmonic coefficients `a_lm` (indexed by degree `l` and order `m`). Multiplying two functions that are each expanded in spherical harmonics (e.g., "the current temperature field" times "the applied heating/convection profile") produces a *third* function whose spherical-harmonic coefficients are a specific bilinear (quadratic-like) combination of the two input coefficients' spectra — this is the spherical-harmonic analogue of a convolution theorem. Because the vast majority of these three-way coupling coefficients (traditionally called Gaunt coefficients or Wigner 3j-symbol-related quantities here computed and cached elsewhere as `mucoeffs`/`muinds`/`mustarts` — a sparse row/column/value storage format) are zero or negligible, the coupling is stored *sparsely*: for each output coefficient `(i,j)`, only a short list of nonzero multiplier values (`mucoeffs`) and the indices into the *other* coefficient array they multiply (`muinds`) are kept, with `mustarts` marking where each list begins/ends (a standard "compressed sparse row"-like format).

- `Matrix_diffusion(mucoeffs, muinds, mustarts, alphalm)` — builds a dense `(nsh, nsh)` matrix where each entry `[i,j]` is the sparse dot product `sum_k mucoeffs[k] * alphalm[muinds[k]]` over the nonzero-coupling entries for that `(i,j)` pair. This effectively "applies" the temperature-dependent diffusion coefficient function (`alphalm`, its own spherical-harmonic expansion) as a linear operator acting on temperature-coefficient space — i.e. it turns "multiplication by a spatially-varying function" into "matrix-vector multiplication in coefficient space," which is how nonlinear diffusion terms end up expressed as a (temperature-dependent, hence re-built every iteration) linear operator. (Present in the compiled module; the current Python-side solver builds this specific matrix a different, equivalent way and has no direct call site for this exact function, though the identically-shaped `Matrix_multiplication` below is used repeatedly for the same conceptual purpose with different input vectors.)
- `Matrix_convection(mucoeffs, muinds, mustarts, coefconv, lmax)` — similar sparse assembly, but for the convective heat-transport term, which couples to the *derivative* of temperature: the `(-m)` factor multiplying each entry comes from the fact that in real spherical harmonics, taking a derivative with respect to azimuthal angle `phi` of `Y_lm` produces `-m * Y_l,-m` (swapping the "companion" harmonic via the `jstar = j - 2*m` index trick) — i.e. this builds the discretized version of a `d/dphi` (longitudinal, i.e. rotational/convective) transport operator weighted by the local convection-profile coefficients.
- `Matrix_multiplication(mucoeffs, muinds, mustarts, coefmultfunc)` — the general-purpose version of the same sparse-coupling assembly (identical loop structure to `Matrix_diffusion`), used repeatedly inside the nonlinear iteration in `Heat_redistribution.py`'s `Redistribution_solver.__call__` to multiply various powers/derivatives of the temperature field (`T^k`, `T^{k-1} * grad T`, etc., each itself expressed as a spherical-harmonic coefficient vector) by other spherical-harmonic vectors, one iteration step at a time, to build up the full nonlinear diffusion operator matrix.

**Data flow.** These are pure math kernels with no astrophysical unit conversions inside them — they only manipulate abstract coefficient vectors and sparse coupling tables. All physical setup (what the temperature profile is, what `kappa`/convection-profile parameters mean, unit conversions to real temperatures in Kelvin) happens in the calling Python code, `Core/Heat_redistribution.py`.

---

## `__Series__.pyx` — 1D time-series and axis-lookup utilities

**Core functionality.** A grab-bag of generic 1D numerical routines used throughout Icarus wherever something needs interpolating, Doppler-shifting, or curve-fitting along a single axis (time, wavelength, or a physical-parameter axis like `log T_eff`). The single most important function here, used pervasively across the whole codebase, is `Getaxispos_vector`/`Getaxispos_scalar` — this is the *general-purpose grid-lookup* routine that every atmosphere-grid interpolation (documented above) relies on to convert a physical value (e.g. `log T_eff = 8.7`) into a (fractional index, weight) pair for linear interpolation.

**The physics and math.**

`Getaxispos_scalar`/`Getaxispos_vector` implement a **binary search** ("bisection") to locate where a query value `xnew` falls within a sorted reference array `xold`, then compute the linear-interpolation weight:

```
jl = 0; ju = n
while ju - jl > 1:
    jm = (ju+jl) // 2
    if (ascending == (xnew > xold[jm])):
        jl = jm
    else:
        ju = jm
weight = (xnew - xold[jl]) / (xold[jl+1] - xold[jl])
```

This is the textbook `locate`/bisection algorithm (as in *Numerical Recipes*): at each step, the search interval `[jl, ju]` is halved by checking which side of the midpoint `xold[jm]` the query falls on — this correctly handles both ascending and descending reference arrays via the `ascending` flag determined once from `xold[1] > xold[0]`. The result, `weight` and `jl`, is exactly the `(w1x, jx)`-style pair that `__Grid__.pyx`/`__GridSpectro__.pyx` consume directly. Binary search costs `O(log n)` per lookup rather than `O(n)` for a linear scan — important because this runs once per surface element (thousands) per axis (3 or 4) per model evaluation, and model evaluations happen millions of times during an MCMC/nested-sampling fit.

`Get_Doppler_shift_spectrum` and `Get_Doppler_shift_spectrum_integrate` implement the same Doppler-shift-and-boost physics explained in detail under `__GridSpectro__.pyx` (identical derivation reproduced in this file's docstring: `I_nu/nu^3` invariance leading to a `(1+5v/c)` flux-per-wavelength boosting factor), but applied to a single, already-computed 1D reference spectrum rather than interpolated fresh from a multi-dimensional atmosphere grid — i.e. these are for Doppler-shifting a *fixed template spectrum* (for instance, cross-correlation templates or an already-synthesized composite spectrum), not for synthesizing from the atmosphere grid directly. `_integrate` additionally performs proper flux-conserving *bin integration* rather than point sampling: for each output wavelength bin, it works out which reference-spectrum bins (partially or fully) overlap that observed bin and adds up their flux weighted by the overlapping length, so that if the observed bins are coarser than the reference sampling, the result is a genuine bin-averaged flux rather than an alias-prone single-point sample (a form of proper rebinning /flux-conserving resampling, similar in spirit to the trapezoid-based `Interp_linear_integrate_1D` further down the same file).

`General_polynomial_fit` performs weighted linear least-squares (via `numpy.linalg.lstsq`) to fit a generalized polynomial `y(x) = sum_k a_k * X_k(x)` where the basis functions `X_k` can either be plain powers of `x` (`x^k`, a standard polynomial fit) or powers of `x` multiplied by an arbitrary user-supplied function `Xfnct(x)` (optionally with an additive offset term) — this generalization lets the same machinery fit, e.g., "a polynomial trend times a known template shape" in one linear solve, minimizing chi-square `sum_i ([y_i - sum_k a_k X_k(x_i)] / err_i)^2`.

`Interp_linear` is a straightforward from-scratch 1D linear interpolator (bisection lookup + linear blend in one function, rather than calling `Getaxispos` then a separate evaluator — used where the two steps don't need to be separated). `Interp_linear_eval1D`/`Interp_linear_eval2D` are the "evaluation only" half of interpolation: given weights/indices *already computed* by `Getaxispos`, apply them to a data array (1D or, for `2D`, a 2D array interpolated along its first axis while keeping the second axis — e.g. interpolating a whole spectrum's flux array at once for a range of times).

`Interp_linear_integrate_1D` performs **bin-averaged resampling using the trapezoid method**: for each new sample point, it treats the surrounding half-bin width as a a small integration window, walks along the old x-axis accumulating the fraction of each old bin that falls inside the new bin's window (with special handling for bins that only partially overlap, are fully inside, or fully outside), then divides by the total width covered to get a proper *averaged* (not just point-sampled) new value — appropriate when the new sampling is coarser than the old one and a simple point-interpolation would risk missing/aliasing fine structure between old sample points.

**Functions in this file:**
- `Get_Doppler_shift_spectrum(fref, wref, wobs, v)` — Doppler shift + boost a reference spectrum via simple binary-search interpolation.
- `Get_Doppler_shift_spectrum_integrate(fref, wobs, v, refstart, refstep)` — same physics, but with proper bin-integration for coarser output sampling.
- `Getaxispos_scalar(xold, xnew)` / `Getaxispos_vector(xold, xnew)` — the core bisection-based axis lookup, scalar and vectorized versions. **This is the single most-used function in the whole compiled layer** — every atmosphere-grid `Get_flux*` call goes through it (via `AtmoGrid.Getaxispos`, see Part 2) three or four times per evaluation.
- `General_polynomial_fit(y, x, err, coeff, Xfnct, Xfnct_offset, chi2)` — generalized weighted polynomial least-squares fit.
- `Interp_linear(y, x, xnew)` — combined lookup+interpolate for a fresh 1D array pair.
- `Interp_linear_eval1D(y, weights, inds)` / `Interp_linear_eval2D(y, weights, inds)` — apply precomputed interpolation weights to 1D/2D data.
- `Interp_linear_integrate_1D(y, x, xnew)` — flux-conserving trapezoid-integration resampling for undersampling situations.

**Data flow.** `Getaxispos_vector`/`Getaxispos_scalar` are re-exported as `Utils.Series.Getaxispos_vector` etc. and called by `AtmoGrid.Getaxispos` (Part 2) — the single choke point through which *every* atmosphere-grid axis lookup passes. The other functions here are used more selectively by `Utils/Series.py`'s own higher-level helpers (Doppler-shifting template spectra, resampling data) and by fitting-related code in `icarus-local/`.

---

## `__Tessellation__.pyx` — matching triangular mesh elements across resolutions

**Core functionality.** Icarus represents a star's surface as a triangulated mesh (an icosahedron subdivided some number of times, or a HEALPix grid). Several parts of the code need to work with the *same* star at two different mesh resolutions simultaneously — for instance, a coarse mesh for the bulk of the fitting (fast) and a finer mesh just for the eclipse-ingress/egress geometry (accurate) — which requires knowing which coarse triangle each fine triangle "belongs to" (its parent), or which vertex is shared between meshes. This file provides the three lookup-table-building routines for that bookkeeping.

**The physics and math.** There isn't really "physics" here — it's discrete computational geometry:

- `Match_assoc(faces, n_vertices)` builds, for every mesh **vertex**, the list of triangular **faces** that touch it (typically 5 or 6 for a subdivided icosahedron, since most vertices of a geodesic sphere have valence 6, except the original 12 icosahedron vertices which keep valence 5 forever — hence the fixed-size `(n_vertices, 6)` array padded with `-99` when a vertex only touches 5 faces). This is a simple "invert the face-to-vertex list into a vertex-to-face list" operation, done by scanning every face's 3 vertices and recording that face's index in the first open slot (marked by `-99`) of each vertex's associated-face list.
- `Match_triangles(high_x, high_y, high_z, low_x, low_y, low_z)` takes the centre-direction unit vectors of every triangle at a high mesh resolution and every triangle at a low resolution, and for each high-resolution triangle finds the low-resolution triangle whose centre direction it is *closest to*, using the **dot product** between unit vectors as the similarity measure (dot product of two unit vectors is `cos(angle between them)`, maximized — closest to 1 — when the vectors point in nearly the same direction; this is a fast, robust way to find the nearest neighbour on a sphere without computing actual angles or arc lengths). Since the mesh subdivision scheme always splits one triangle into exactly 4 smaller ones, each low-resolution triangle should end up being the "nearest" for exactly `4^(n_high - n_low)` high-resolution triangles.
- `Match_subtriangles(inds_highres, inds_lowres)` chains two separately-computed matchings together: if you already know "resolution 5 maps to resolution 4" and "resolution 4 maps to resolution 3," this composes them into "resolution 5 maps to resolution 3" directly, by simple index-array lookup (`inds_lowres[inds_highres[i]]`), avoiding having to redo the (more expensive) dot-product nearest-neighbour search between resolutions that are more than one subdivision level apart.

**Data flow.** Used by the surface-tessellation setup code in `Core/Star.py`/`Core/Star_diffusion.py` and by `CoreBinary/StarBinary.py`'s high-resolution ("hd") eclipse-geometry machinery, wherever a "high-res star" and "low-res star" pair need their surface elements cross-referenced (e.g. computing an eclipse shape at high resolution but painting the result back onto the coarser mesh used for the rest of the flux calculation).

---

# PART 2 — `icarus/src/Icarus/Atmosphere/`

This package wraps the raw interpolation math above into classes with physical meaning: named axes (`logtemp`, `logg`, `mu`, `wav`), metadata (zero-points, filter descriptions), and file I/O (HDF5). It is how a fitting run actually gets numbers *into* the Cython interpolators.

## Package wiring (`__init__.py`)

Only two submodules are wired up: `Atmo` and `AtmoSpectro`. Seven other backend files exist in the directory (`Atmo_photo_BTSettl7.py`, `Atmo_photo_AGSS_COND_LIMBDARK.py`, `Atmo_spectro_AGSS_COND_A1FITS.py`, `Atmo_spectro_BTSettl7.py`, `Atmo_spectro_IRTF.py`, `Atmo_grid_lithium.py`, `Atmo_grid_lithium_doppler.py`) but their imports are commented out. **Important:** all seven of these files internally do `from .Atmo import Atmo_grid`, but the class in `Atmo.py` is today called `AtmoGrid` (capital G, no underscore) — there is no `Atmo_grid` defined anywhere. This looks like the leftover of a renaming that was never finished for these seven files; as a result, **every one of these seven files raises `ImportError` immediately if you try to import it**, which is presumably exactly why they were commented out of `__all__`/the package's own imports. They are documented below for completeness (per the request), but should be understood as currently non-functional legacy code, not part of the live flux-computation pipeline. The two live classes, `AtmoGrid` (in `Atmo.py`) and `AtmoGridSpectro` (in `AtmoSpectro.py`), are the ones actually used by every `Photometry`/`Spectroscopy` class elsewhere in the codebase.

## `Atmo.py` — the live photometric atmosphere-grid classes

### `class AtmoGrid(astropy.table.Column)`

**Core functionality.** This is the base data structure for *any* atmosphere grid in Icarus — an N-dimensional array of `log(flux)` (or a related quantity) together with a description of what each axis of that array actually represents (e.g. axis 0 = `logtemp` values `[8.0, 8.1, 8.2, ...]`, axis 1 = `logg` values, axis 2 = `mu` values). It is built by subclassing `astropy.table.Column` — this is a slightly unusual choice (a "column" is normally a single 1D labelled array inside a table) but it's used here mainly to inherit astropy's rich metadata (`unit`, `description`, `format`, arbitrary `meta` dict) and array-like behaviour "for free," while the `cols` attribute (a `TableColumns`, i.e. an ordered dict of 1D axis-value arrays) is bolted on as the extra piece of information needed to know what each array *index* physically means.

**The physics/math embedded here** is mostly about *why log-space is used*: the class docstring notes that storing `log(flux)` and `log(temperature)` makes *linear* interpolation between grid points much more physically accurate than it would be for the raw quantities, because for a blackbody-like source `flux propto T^4` — a strongly curved, non-linear relationship in linear space, but one for which `log(flux)` varies much more smoothly and closer to linearly with `log(T)` over the grid's typical spacing. This is the design decision that makes the *linear* interpolation performed in `__Grid__.pyx`/`__GridSpectro__.pyx` a good approximation rather than a source of large systematic error.

**Methods:**
- `__new__` — the constructor (astropy's `Column` subclasses override `__new__` rather than `__init__`, since numpy array subclasses have unusual instantiation semantics). Validates that the supplied `cols` (axis descriptions) match the actual shape of the data array, dimension by dimension, and builds default integer-index axes if none are supplied.
- `__copy__`/`__deepcopy__`/`copy` — standard copy-semantics plumbing, with `copy_data` controlling whether the underlying flux array is duplicated or shared by reference.
- `__getitem__` — slicing/indexing support; notably, if you ask for a column by a name that doesn't literally exist but a `log`-prefixed or `10**`-related version does (e.g. asking for `'temp'` when only `'logtemp'` is stored), it will automatically exponentiate and hand you the linear-space value — a small convenience so callers don't need to remember whether a given axis is stored in log space.
- `colnames` (property) — the list of axis names.
- `Getaxispos(colname, x)` — **the single most important method in this file**: looks up where a physical value `x` (or array of values) falls along a named axis, dispatching to `Utils.Series.Getaxispos_scalar` or `_vector` (i.e., the bisection lookup documented in `__Series__.pyx` above) depending on whether `x` is scalar or array-like. Every `Get_flux*` method below calls this three times (once per axis: `logtemp`, `logg`, `mu`) before handing the resulting weights/indices to the Cython interpolators.
- `IsFinite` (property) — a same-shaped integer array flagging which grid cells are finite (i.e., not `NaN`) — used to identify holes in the model grid (regions where the underlying stellar-atmosphere code failed to converge or wasn't computed) before filling them.
- `Pprint` — pretty-prints a 2D slice of the (potentially higher-dimensional) grid as an astropy `Table`, mainly a debugging/inspection aid.
- `ReadHDF5`/`WriteHDF5` — serialize to/from the on-disk HDF5 format used for the precomputed grids in the repo's `atmo/` and `mgb/` directories, preserving all metadata (name, description, unit, format) for both the flux array and every axis column.
- `SubGrid(*slices)` — extract a rectangular sub-region of the grid along any/all axes (e.g. restrict to a temperature range) while updating the axis-value arrays to match.
- `Trim(colname, low, high)` — a convenience wrapper around `SubGrid` that trims *one named axis* to a `[low, high]` range (computing default `low`/`high` as the axis min/max if not given), used to shrink a grid down to just the range of temperatures/gravities actually needed for a given fit, saving memory and interpolation time.
- `Fill_nan(axis, inds_fill, method, ...)` — for grid cells that are `NaN` (e.g. a model atmosphere that didn't converge at some `(T,logg)` combination), interpolates a replacement value along a chosen axis using one of three schemes: `'interp1d'` (linear/configurable interpolation, no extrapolation beyond the data unless configured to allow it), `'spline'` (a fitted smoothing spline, `scipy.interpolate.splrep`/`splev`, which can extrapolate), or `'pchip'` (a shape-preserving piecewise cubic Hermite interpolator that avoids the overshoot/ringing that plain cubic splines can introduce near sharp features).

### `class AtmoGridDoppler(AtmoGrid)`

**Core functionality.** A grid of pure Doppler-boosting-factor values — no separate flux physics, this exists purely to store the wavelength/bandpass-dependent boosting coefficient discussed under `__GridSpectro__.pyx`/`__Grid__.pyx` (the factor by which `(1+v/c)` should be raised, or more generally a tabulated correction factor computed once from the filter response and spectral shape) so it can be interpolated exactly like a flux grid.

- `Get_boost(val_logtemp, val_logg, val_mu)` — trilinear interpolation (via `Utils.Grid.Interp_3Dgrid`) to fetch the boosting coefficient at the requested surface conditions; called by `AtmoGridPhot.Get_flux_doppler`/`Get_flux_doppler_nosum` (as `atmo_doppler.data`, passed straight into the Cython `Interp_photometry_doppler*` functions rather than called as a Python method — the class mainly exists to hold and validate the grid data with the right shape/axes).

### `class AtmoGridPhot(AtmoGrid)`

**Core functionality.** The atmosphere grid class actually used for photometric (single-band or filter-integrated) flux calculations — this is what every `Photometry*` class in `icarus/src/Icarus/Photometry/` loads from an HDF5 file (`AtmoGridPhot.ReadHDF5(...)`) and repeatedly queries as the light-curve model is evaluated at each trial set of orbital parameters.

- `__new__` — ensures the required metadata keys `zp` (photometric zero-point, for converting flux to magnitude: `mag = -2.5*log10(flux) + zp`) and `ext` (the `A_band/A_V` extinction ratio for this filter, used elsewhere to apply interstellar reddening) exist, defaulting them to `0.0`/`1.0` if absent.
- `Get_flux(val_logtemp, val_logg, val_mu, val_area)` — looks up interpolation weights/indices on all three axes via `Getaxispos`, then calls `Utils.Grid.Interp_photometry` (documented above) to get the total observed flux summed over the whole visible surface. This is the single most commonly called method in the entire codebase during a photometric fit.
- `Get_flux_details(...)` — as above, but via `Interp_photometry_details`, additionally returning the flux-weighted `Keff` (effective radial velocity), `vsini`, and flux-weighted temperature.
- `Get_flux_doppler(...)`/`Get_flux_doppler_nosum(...)` — the Doppler-boosted flux variants (via `Interp_photometry_doppler`/`_nosum`), requiring an `atmo_doppler` (an `AtmoGridDoppler` instance) alongside the main grid. **Note:** `Get_flux_doppler_nosum` contains a typo — it calls `self.Getaxispos('ogtemp', val_logtemp)` (missing the leading "l") instead of `'logtemp'`. This is a pre-existing bug in the current codebase (not something introduced by recent cleanup); it would raise a `KeyError`/lookup failure if this specific method were ever invoked with the standard `'logtemp'` axis name, since no column named `'ogtemp'` exists in a normal atmosphere grid.
- `Get_flux_Keff(...)` — a convenience wrapper returning just `(flux, Keff)` from the same `Interp_photometry_details` call used by `Get_flux_details`.
- `Get_flux_nosum(...)` — per-surface-element flux array, un-summed, via `Interp_photometry_nosum`.

### `Vstack_AtmoGrid(grids, verbose=False)`

**Core functionality.** Merges several atmosphere grids that share the same axis *names* but cover different (possibly overlapping, possibly disjoint) ranges of those axes into one combined grid — for example, stitching together several temperature sub-ranges of a model atmosphere library that were computed/downloaded as separate files. It works out the union of unique axis values across all input grids, allocates a new grid filled with `NaN` (`Fill_nan`, above, is the natural next step after this to patch any gaps), and then copies each input grid's data into the appropriate slice of the new, larger array using `np.isin`/`np.meshgrid` to work out the correct index mapping.

**Data flow.** Called by `AtmoGridSpectro.ReadHDF5` when given a *list* of filenames rather than one — each file is read individually and then stacked together into a single grid object.

---

## `AtmoSpectro.py` — the live spectroscopic atmosphere-grid class

### `class AtmoGridSpectro(AtmoGrid)`

**Core functionality.** The 4D `(logtemp, logg, mu, wavelength)` spectroscopic counterpart of `AtmoGridPhot`, used by the `Spectroscopy`/`SpecRV` classes to synthesize model spectra (and radial-velocity curves derived from them) for comparison against observed spectra. Its distinguishing extra feature versus the photometric class is a **selectable compute backend**: the same interpolation can run on the CPU (via the `__GridSpectro__.pyx` routines documented above), or, when available, on a GPU via either the `cupy` or `pycuda` libraries — since spectroscopic interpolation over a full 4D grid at every wavelength, for every surface element, at every model evaluation, is far more computationally demanding than the 3D photometric case, and fitting typically requires many thousands to millions of model evaluations.

- `__new__(*args, backend='cpu', **kwargs)` / `__init_common(backend)` — construction and shared setup; selects and initializes the requested backend, and ensures the spectral-axis metadata (`wav0`, `dwav` or `R`) is present and self-consistent via `__Update_meta__`.
- `_init_GPU_cupy` / `_init_GPU_pycuda` — one-time setup that copies the (float32-cast, to save GPU memory and match typical GPU compute performance) flux grid onto the GPU and compiles/loads the corresponding custom CUDA kernel source (`interp_atmo_cupy.c` / `interp_atmo_pycuda.c`, plain C files bundled alongside this Python file rather than Cython, since they need to be compiled at runtime by `cupy`/`pycuda`'s own JIT compilers rather than ahead-of-time). If the requested GPU library isn't actually installed, these fall back to `backend='cpu'` with a printed message.
- `Get_flux_doppler(*args, backend-dispatch, **kwargs)` — the public entry point; simply looks at `self.backend` and forwards the call to `_Get_flux_doppler_GPU_cupy`, `_Get_flux_doppler_GPU_pycuda`, or `_Get_flux_doppler_CPU` accordingly.
- `_Get_flux_doppler_CPU(...)` — computes axis-lookup weights via `Getaxispos` (as always) and calls `Utils.GridSpectro.Interp_spectroscopy_doppler` or `_nosum` (the Cython routines documented in Part 1) depending on whether the `nosum` keyword is set.
- `_Get_flux_doppler_GPU_cupy(...)` / `_Get_flux_doppler_GPU_pycuda(...)` — reimplement the *identical* Doppler-shift-and-boost physics as the CPU path (note the shared expression `val_area * val_mu * (1 - 5*val_vel)` — exactly the same `(1-5v/c)` boosting factor derived above, precomputed as a single "flux scale" array before being sent to the GPU), but execute it as a custom CUDA kernel operating on all surface elements and wavelength points in parallel, transferring the relevant weight/index/velocity arrays to GPU memory, launching the kernel with an appropriately sized 2D grid-of-blocks (one dimension tiling over surface elements, the other over wavelength bins), and copying the result back. On a machine without a working GPU/library installation (such as the one this documentation was generated on), these paths are unreachable in practice and the `_CPU` implementation is what actually executes.
- `Get_flux_doppler_nosum(...)` / `Get_flux_doppler_nosum_nomu(...)` — un-summed spectroscopic flux (per surface element), the latter additionally skipping the `mu` axis entirely (used, per the naming, for grid types where limb-angle dependence isn't tabulated or isn't needed).
- `Degrade(pix_wav, oversamp, binning, seeing, slit, pix_scale, output_wav)` — takes a "perfect" theoretical model spectrum (infinite resolution) and degrades it to match the finite resolving power of an actual instrument+observing setup. It (1) resamples the model onto a finely oversampled version of the observed pixel grid (`Rebin`, from the `Spectroscopy` module), (2) convolves with a kernel combining the effects of atmospheric seeing (approximated as a truncated Gaussian, `exp(-0.5*(x/seeing)^2)`, cut off at whatever slit width is given) and/or a spectrograph slit (a top-hat/boxcar kernel of the slit's angular width) and CCD pixel binning (another top-hat convolution, since binning several physical pixels together effectively averages the signal within each new bin), and (3) resamples the convolved, degraded spectrum back onto the desired output wavelength grid. This is standard instrumental-response modelling: seeing and slit width set a point-spread function that blurs fine spectral features, and pixel binning further coarsens the sampling — both are well-approximated as convolutions.
- `Resample_spectral_axis(mode, dwav, R, oversamp)` — rebuilds the grid's wavelength axis to be evenly spaced either in wavelength itself (`mode='dwav'`, constant `Δλ`) or in resolving power (`mode='R'`, constant `λ/Δλ`, which corresponds to *logarithmically* spaced wavelength points — useful because a spectrum that's evenly sampled in `log(λ)` has the convenient property that a Doppler shift becomes a simple *linear shift* of the sample index, since `log(λ(1+v/c)) approx log(λ) + v/c`, which is exactly the property `__Series__.pyx`'s log-linear resampling utilities and the (legacy/broken) lithium-grid classes below try to exploit for fast Doppler-shifting).
- `Trim(colname, low, high)` — as in the base class, but additionally re-validates/updates the spectral-axis metadata afterward (since trimming the wavelength axis changes `wav0` and possibly which of `dwav`/`R` applies).
- `__Update_meta__(force=False)` — inspects the wavelength axis and works out (and caches in `self.meta`) whether it is currently evenly spaced in wavelength (`dwav` constant) or in resolving power (`R` constant, i.e. logarithmically spaced), raising an exception if it is neither — since the Cython interpolators assume one of these two regular spacings to convert a wavelength value directly into a fractional grid index without a full search.
- `warn_once(logger, msg)` (module-level, `@lru_cache`-decorated) — a small utility that ensures a given warning message (e.g. "CUPY not found...") is only ever logged once per process, no matter how many times the corresponding code path is hit — since without this, a fallback-to-CPU warning would otherwise print on every single one of potentially millions of model evaluations during a fit.

**Data flow.** `AtmoGridSpectro` instances are constructed by `icarus-local` data-preparation scripts (`Specint_*.py`, `Generate_HiRes_Specint_Gottingen.py` — see the icarus-local documentation) that build HDF5 spectral grids from raw synthetic-spectrum files, then loaded via `ReadHDF5` inside the `Spectroscopy`/`SpecRV` classes for the actual model-fitting loop.

---

## The seven orphaned/broken Atmosphere backend files

These files are cataloged for completeness. **None of them can currently be imported** (`from .Atmo import Atmo_grid` fails, since `Atmo.py` no longer defines a class by that name — see "Package wiring" above). They represent an earlier generation of one-off, hand-built atmosphere-grid readers, later superseded by the generic `AtmoGrid`/`AtmoGridPhot`/`AtmoGridSpectro` classes plus the standalone `icarus-local/Make_Photometry_Files_*.py` and `Specint_*.py` scripts that build HDF5 grids readable by those generic classes.

### `Atmo_photo_BTSettl7.py` — `class Atmo_phot_BTSettl7(Atmo_grid)`
Reads a plain-text `(temp, logg, flux)` table for the BT-Settl model family, reshapes it into a rectangular `(temp, logg)` grid, applies limb darkening (either via a Claret & Bloemen 2011 coefficient lookup table, or a fallback `Utils.Flux.Limb_darkening` formula) across a fixed array of `mu` values (`linspace(0,1,16)`), and stores the result. `Flux_init` builds the grid; `Limb_darkening` reads and bilinearly interpolates the Claret & Bloemen limb-darkening coefficient table, applying the four-parameter limb-darkening law `I(mu)/I(1) = 1 - a1(1-mu^0.5) - a2(1-mu) - a3(1-mu^1.5) - a4(1-mu^2)` (the "Claret four-parameter law," a common empirical fit for stellar limb darkening more flexible than the simpler linear or quadratic laws). Besides the broken import, this file separately uses `xrange` (Python 2 only; would also raise `NameError` under Python 3 even if the import were fixed).

### `Atmo_photo_AGSS_COND_LIMBDARK.py` — `class Atmo_photo_AGSS_COND_LIMBDARK(Atmo_grid)`
Intended to read AGSS-COND model-atmosphere FITS files (parsing temperature/log g from filenames of the form `lteXXXX-Y.YYY...`). Beyond the broken import, this file has an independent bug: `__init__` calls `self.Flux_init(flns, ...)` but `flns` is never defined in `__init__` (only `fln`, singular, is a parameter) — a `NameError` waiting regardless of the import issue. `Flux_init` also references undefined names (`oversample`, `sigma`, `tophat`, `thin`, `wave_cut`, `convert`, `linlog`) that were evidently meant to be parameters but are missing from its signature, and calls a `Read_BTSettl7` function that is not defined anywhere in this file (it exists only in the separate `Atmo_spectro_BTSettl7.py`). The two module-level functions `Read(fln)` and `Read_multiple(flns, ...)` are similarly unfinished: `Read` returns `logtemp` without ever computing/assigning it (only `temp` and `logg` are computed), and `Read_multiple` calls `Read(fln)` with an undefined `fln` (should presumably be `flns[i]`) and references `self` despite being a plain module-level function.

### `Atmo_spectro_AGSS_COND_A1FITS.py` — `class Atmo_AGSS_spectro(Atmo_grid)`, function `Read_AGSS`
Reads AGSS-COND spectral models from FITS files, extracting `PHXTEFF`/`PHXLOGG` header keywords for the temperature/gravity axes and a `CRVAL1`/`CDELT1`-defined linear wavelength axis from the FITS WCS header convention (`wav = CRVAL1 + arange(NAXIS1)*CDELT1`, the standard FITS linear-dispersion convention). `Get_flux_doppler` converts a velocity into a number of grid bins to shift by (`val_vel / z0`, where `z0` is the grid's fixed fractional wavelength spacing, itself computed by the sibling reader functions) and calls a `Utils.Grid.Interp_doppler` function that does not exist anywhere in the current `Utils.Grid` module (that module, documented under `__Grid__.pyx` above, only exports the `Interp_3Dgrid`/`Interp_photometry*` family) — so this method would fail with an `AttributeError` even independent of the top-level import problem. `Read_AGSS` performs the same optional oversampling/smoothing/thinning/log-rebinning pipeline seen in the BTSettl7 reader below.

### `Atmo_spectro_BTSettl7.py` — `class Atmo_spectro_BTSettl7(Atmo_grid)`, function `Read_BTSettl7`
The most complete of the seven orphaned files. Reads BT-Settl `.7` spectral files named with an embedded `lteTTT-G.GGG...` pattern, builds a `(temp, logg, wavelength)` grid, and computes limb-darkening coefficients directly from the **Neckel (2005)** empirical fitting formulae rather than a lookup table (three separate polynomial-in-`1/wavelength^n` fits for three different wavelength ranges — `0.300-0.372 μm`, `0.372-0.4226 μm`, `0.4226-1.100 μm` — each providing six coefficients `a_0...a_5` that feed a fifth-order polynomial-in-`mu` limb-darkening law, `Limb_darkening(mu) = a_0 + mu(a_1 + mu(a_2 + mu(a_3 + mu(a_4 + mu*a_5))))`, evaluated via Horner's method for numerical efficiency). `Read_BTSettl7` performs an optional pipeline of: wavelength-range cut, cubic-spline oversampling, Gaussian/tophat smoothing (`Utils.Series.Convolve_gaussian_tophat`, approximating the combined effect of seeing and instrumental resolution), thinning (keeping every Nth point), and log-linear rebinning (`Utils.Series.Resample_linlog`, so that a Doppler shift becomes a simple index shift — see the discussion under `AtmoGridSpectro.Resample_spectral_axis` above for why constant-`R` sampling has this property). `Get_flux_doppler` relies on a `savememory`-mode interpolator (`Utils.Grid.Interp_doppler_savememory`) that, like the AGSS-COND file above, does not exist in the current `Utils.Grid` module — another independent breakage layered on top of the `Atmo_grid` import failure.

### `Atmo_spectro_IRTF.py` — `class Atmo_spectro_IRTF(Atmo_grid)`, function `Read_IRTF`
Near-identical to `Atmo_spectro_BTSettl7.py` (same class structure, same triplicated Neckel-2005 limb-darkening closures, same `Flux_init`/`Get_flux_doppler`/`Make_limb_grid` method set), differing mainly in the reader function: `Read_IRTF` stores `log(flux)` directly (natural log) rather than applying the BTSettl7 reader's `(2/pi/sqrt(3))` disc-integration prefactor, since the IRTF spectral library files are evidently already calibrated per-steradian specific intensities rather than raw model-atmosphere output requiring that particular normalization. This is the one file among the seven that is *nominally* referenced elsewhere in the repository: `icarus-local/Specint_IRTF.py` does `import Icarus.Atmosphere.Atmo_spectro_IRTF as IRTF`, which — since this module is broken — would itself raise `ImportError` if that script were run as-is.

### `Atmo_grid_lithium.py` — `class Atmo_grid_lithium(Atmo_grid)`
An older, standalone atmosphere-grid class apparently built specifically for modelling a lithium absorption line (or a similarly narrow spectral region), predating the generic `AtmoGridSpectro` class. It shares the same Neckel-2005 limb-darkening scheme as the BTSettl7/IRTF spectro classes above (a third copy of the identical `L_300_372`/`L_385_422`/`L_422_1100` closures) and a similar `Flux_init`/`Flux_init_singlefile` reading pipeline for plain-text `(wavelength, flux)` files parsed via filename convention. It additionally contains two methods, `Interp_orig` and `Interp_orig_nomu`, whose docstrings are literally just `"Obsolete!!!"` — the author's own note that these hand-rolled trilinear-interpolation implementations (functionally a pure-Python/numpy re-implementation of the same math as `__Grid__.pyx`'s `Interp_photometry`, predating that compiled version) were superseded and should not be used, independent of the file's current broken-import status.

### `Atmo_grid_lithium_doppler.py` — `class Atmo_grid_lithium_doppler(Atmo_grid_lithium)`
A Doppler-aware subclass of the lithium grid above, intended to resample the wavelength axis to be linear in `log(λ)` (again, so that Doppler shifts become simple index shifts) via a private `__Make_log` method — however, the call to `self.__Make_log()` in `__init__` is itself commented out, so even if the base class's import problem were fixed, this resampling step would never actually run as currently written; the class would silently behave as though it were still on a linear (not log) wavelength grid, which would make its `Get_flux_doppler`'s bin-shift-based Doppler treatment (`val_vel / self.z`) numerically incorrect, since that shortcut specifically depends on constant-`R` (log-linear) sampling to be valid. `Get_flux_doppler`/`Get_flux_doppler_nomu` both call `Utils.Grid.Interp_doppler*` functions that, as with the other legacy readers above, do not exist in the current `Utils.Grid` module.

---

## Summary: how a flux number gets computed, end to end

To tie Parts 1 and 2 together, here is the full call chain for a single photometric flux evaluation, as it actually executes today:

1. `Core/Star.py` (documented separately) computes, for every surface element, `logteff[i]`, `logg[i]` (via gravity darkening), `mu[i]` (viewing-angle cosine, via `_Mu`), `area[i]`, and, if needed, `v[i]` (line-of-sight velocity).
2. A `Photometry` class (in `icarus/src/Icarus/Photometry/`) holds an `AtmoGridPhot` instance loaded from an HDF5 file, and calls `atmo_grid.Get_flux(logteff, logg, mu, area)`.
3. `AtmoGridPhot.Get_flux` calls `self.Getaxispos('logtemp', logteff)` (and similarly for `logg`, `mu`) three times — each call is `AtmoGrid.Getaxispos`, which dispatches to `Utils.Series.Getaxispos_vector`, which is the compiled `__Series__.pyx` bisection-search routine, returning fractional weights and integer indices for every surface element at once.
4. Those weights/indices, plus `area` and `mu`, are handed to `Utils.Grid.Interp_photometry` — the compiled `__Grid__.pyx` routine that does the trilinear interpolation and area/mu-weighted sum in a single tight C loop.
5. The returned scalar flux propagates back up through the `Photometry` class to whatever fitting code (e.g. `icarus-local/Spectro_Core.py`'s `IcarusMCMC.phot_loglike`) is comparing it to observed data and computing a likelihood.

The spectroscopic path is identical in spirit, just one dimension larger (4D grid, `wav` axis added) and with the extra Doppler-shift-and-boost physics folded into the interpolation itself (`__GridSpectro__.pyx`'s `Interp_spectroscopy_doppler`) rather than applied as a separate step.


---


# Part 3: Photometry, Spectroscopy, and Utils

## Icarus: Photometry, Spectroscopy, and Utils — Exhaustive Documentation

This document covers `icarus/src/Icarus/Photometry/`, `icarus/src/Icarus/Spectroscopy/`, and `icarus/src/Icarus/Utils/`. Together these three packages form the "outer layer" of Icarus: they read observational data, drive the `Core` surface-physics engine (documented separately) to produce a model, and turn that model into a number (chi-square or log-likelihood) that a fitting/sampling routine in `icarus-local` can optimize.

A one-sentence mental model for the whole codebase: **`Core` builds a 3-D tessellated stellar surface and computes a temperature at every little triangular patch; `Atmosphere` turns (temperature, gravity, viewing angle) into a flux at some wavelength; `Photometry`/`Spectroscopy` sum that flux over the visible surface at a given orbital phase and compare it to real data; `Utils` is the shared toolbox (unit conversions, geometry, spherical harmonics, numerical fitting) that all of the above lean on.**

---

## PART 1 — `Utils/`

### `Utils/import_modules.py`

**What it does.** This is not really a module of functions — it's a "load everything I'll need" header that almost every other file in Icarus starts with via `from ..Utils.import_modules import *`. It imports `numpy` (as `np`), the relevant `scipy` submodules (`optimize`, `interpolate`, `constants`, `stats`, `ndimage`), a handful of `scipy.linalg` Cholesky-decomposition helpers (`cholesky_banded`, `cho_solve_banded`, `cho_factor`, `cho_solve` — these come up again and again in the spectroscopic log-likelihood code), and `matplotlib`/`matplotlib.pyplot as plt`.

**The physics/math.** It also builds the constants table used everywhere in the codebase: `cts = scipy.constants`, then it bolts on extra attributes that `scipy.constants` doesn't provide natively:
- `cts.Msun`, `cts.Mjup`, `cts.Mearth` — masses of the Sun/Jupiter/Earth in kg.
- `cts.Rsun`, `cts.Rjup`, `cts.Rearth` — radii in m.
- `cts.g_earth = 9.80665 m/s²`, and `cts.logg_earth = log10(g_earth * 100)` — surface gravity in cgs `log(g)` units (the ×100 converts m/s² to cm/s², which is the convention atmosphere-model grids use for `log g`).
- A full set of angle/time conversion constants: `RADTODEG`, `DEGTORAD`, `RADTOARCSEC`, `SECTORAD`, `RADTOHRS`, etc., plus `cts.PI`, `cts.TWOPI = 2π`, `cts.PIBYTWO = π/2`, and `cts.SECPERDAY`/`cts.SECPERJULYR`.

Because `cts` is literally the `scipy.constants` module object with extra attributes hung on it, `cts.c` (speed of light), `cts.G` (gravitational constant), and `cts.sigma` (Stefan-Boltzmann constant) are all available for free from `scipy.constants` — these show up constantly in the binary-mechanics and radiative-physics equations elsewhere in the codebase.

**Data flow.** Every file that does `from ..Utils.import_modules import *` gets `np`, `scipy`, `cts`, `plt`, and `Pprint` (imported at the bottom from `.Misc`) injected into its namespace without an explicit import line. This is why, if you grep a random Icarus file for `import numpy`, you often won't find it — `np` just "appears" via this wildcard import.

---

### `Utils/Binary.py`

**What it does.** Binary-star orbital mechanics: converting between observable quantities (radial-velocity semi-amplitude `K`, orbital period `P`) and physical ones (mass ratio `q`, component masses, orbital separation), plus low-level Roche-potential math used by `Core.Star` to build the distorted stellar surface.

**The physics/math**, function by function:

- **`Err_velocity(chi2, vels, dof, ...)`** — Given a grid of χ² values against trial radial velocities (e.g. from a cross-correlation search), fits a parabola to the points near the minimum and reports the best-fit velocity and its 1σ uncertainty. If χ²(v) ≈ a·v² + b·v + c near the minimum, the vertex is at `v_fit = -b/(2a)`, and because χ² increases by 1 at the 1σ boundary for a Gaussian likelihood, the uncertainty is `σ_v = sqrt(1/a)` (optionally rescaled so the reduced χ² is forced to 1, i.e. `σ_v *= sqrt(χ²_fit/dof)`, a common practical trick when your error bars might be underestimated). Called from `SpecRV.py`'s spectral cross-correlation grid search (`gen_vel_grid`/`model_to_obs_chi2_grid`).

- **`Get_potential(x, y, z, q, omega)`** — Computes the Roche potential ψ at a point (x,y,z) in units of the orbital separation, for a synchronously- or asynchronously-rotating star (`omega` = spin/orbital frequency ratio) with mass ratio `q = M_companion/M_star`. The Roche potential (in the rotating, co-orbiting frame, with the modelled star at the origin and the companion at x=1) is
  ```
  ψ(x,y,z) = 1/r_c + q/r_x − q·x + (q+1)/2 · ω² · (r_c² − z²)
  ```
  where `r_c = sqrt(x²+y²+z²)` is the distance from the modelled star's center and `r_x = sqrt((x-1)²+y²+z²)` is the distance from the companion. The three terms are: (1) the modelled star's own gravity, (2) the companion's gravity, (3) the centrifugal potential from rotating about the system's rotation axis, with the `-q·x` term correcting for the fact that the coordinate origin (the star's center, not the system barycenter) is itself accelerating in the inertial frame. `Get_potential` also returns the potential's first partial derivatives (`dpsidx`, `dpsidy`, `dpsidz`) analytically, since these are the local "effective gravity" components needed elsewhere (e.g. `Core.Star._Geff`).

- **`Get_radius(r, cosx, cosy, cosz, psi0, q, omega)`** — Given a direction (unit vector `cosx,cosy,cosz`) and a target equipotential value `psi0` (the value of ψ on the star's surface), performs one Newton-Raphson correction step: `dr = -(ψ(r)-ψ0) / (dψ/dr)`, where `dψ/dr` is just the potential gradient projected onto the radial direction. `Core.Star._Radius` iterates this to convergence to find where the equipotential surface actually is in each direction — this is literally how the shape of the tidally- and rotationally-distorted star is computed.

- **`Get_saddle(x, q, omega)`** — Locates the L1 Lagrange (saddle) point along the line joining the two stars: the point where the potential gradient `dψ/dx` vanishes. It Newton-Raphson-steps `x_new = x - dψ/dx / d²ψ/dx²`, using the analytic second derivative `d²ψ/dx² = dψ + 3·(x²/r_c^5 + q·(x-1)²/r_x^5) + 2·(q+1)/2·ω²`. This is used to set the maximum possible stellar radius before the star "overflows" its Roche lobe.

- **`Get_K_to_q(porb, asini)`** — Converts a measured `K` (RV semi-amplitude, really here a projected semi-major axis `asini` in light-seconds) and orbital period into the multiplicative factor that converts `K1` into mass ratio `q`, via `K_to_q = P / (2π · asini · c)`. This is Kepler's third law rearranged; it's a convenience so that other code can just do `q = K1 * K_to_q` (used in `Photometry_disk`, `Photometry_legacy`, `Spectroscopy_legacy`-style code, wherever the historical parameterization used `K` directly rather than `q`).

- **`Mass_companion(mass_function, q, incl)`** — Given the classic binary mass function `f(M) = M_comp³ sin³i / (M_star+M_comp)²` (in solar masses) and a mass ratio, solves for the companion mass: `M_comp = f(M) · (1+q)² / sin³i`.

- **`Mass_function1(asini, porb)`** — The observational mass function directly from Kepler's third law: `f(M) = (2π/P)² · a³ / G = 8015123.4 · asini³/porb²` (asini in light-seconds, porb in seconds; the numeric constant folds in the unit conversions and the `4π²/G` prefactor).

- **`Mass_function2(M1, M2, incl)`** — The mass function computed the other way, from known masses: `f(M) = (M2 sin i)³ / (M1+M2)²`. (Note: this function references a bare name `i` instead of the `incl` parameter — a pre-existing bug that predates this documentation pass and would raise a `NameError` if this specific function were ever called; it is not fixed here per the behavior-preservation constraint on this documentation task.)

- **`Mass_ratio1(mass_function, M_ns, incl)`** — Solves the cubic equation for `q` that comes from combining the mass function with `q=M_ns/M_comp`. The code sets up the cubic in "depressed" form (`x³ + px + r = 0` via Cardano's method: `q=-1/9`, `r = 0.5·M_ns·sin³i/f(M) + 1/27`, and returns `s+t-2/3` where `s,t` are the two cube-root terms of Cardano's formula) — this is the closed-form real root of the binary mass function cubic in `q`.

- **`Mass_ratio2(M_ns, porb, incl, k1)`** — An alternative closed form for the mass ratio starting directly from Kepler's third law with the companion's mass fixed: sets up `A = P/(2πG·M2) · K1³/sin³i` and solves the resulting quadratic `(A-1)q² + 2Aq + A = 0` for the physically valid (negative-discriminant-avoiding) root `q = (-A - sqrt(A))/(A-1)`. The docstring itself derives this algebra in a comment.

- **`Orbital_separation(asini, q, incl)`** — `a = asini · (1+q)/sin(i) · c` — converts a projected semi-major axis (as measured from RVs, in light-seconds) into a physical orbital separation in meters, accounting for the fact that `asini` is only the *modelled star's* orbit around the barycenter, so the total separation is `(1+q)` times that (in units where `asini` already includes `1/q` scaling — this is the standard `a1·(1+M1/M2)` relation).

- **`Roche_lobe(q)`** — Eggleton's (1983) analytic approximation for the volume-averaged Roche-lobe radius (in units of the orbital separation): `R_L/a = 0.49·q^(2/3) / (0.6·q^(2/3) + ln(1+q^(1/3)))`. This is one of the most widely used formulas in binary-star astrophysics; here `q` is the mass ratio of the star whose Roche lobe is being computed to its companion.

**Data flow.** `Get_potential`/`Get_radius`/`Get_saddle` are the low-level Roche-geometry primitives called deep inside `Core.Star._Surface`/`_Radius`/`_Saddle` when building the tessellated stellar mesh — they are the actual mathematical content behind "the star is tidally distorted." `Roche_lobe`, `Mass_ratio*`, `Mass_function*`, `Get_K_to_q`, `Orbital_separation` are higher-level convenience functions called from `icarus-local` fitting code and from `Photometry_legacy`/`Photometry_disk` (which use the older `K`-based rather than `q`-based parameterization) to turn fit parameters into physical binary properties for reporting (e.g. `Pretty_print` methods print `Roche_lobe(q)` and derived masses).

---

### `Utils/Eclipse.py`

**What it does.** Computes what fraction of the modelled star's surface is hidden behind the companion at a given orbital phase — i.e. eclipse/transit geometry. This is projection + 2-D polygon-overlap geometry, not stellar physics per se, but it directly determines the observed flux during eclipse ingress/egress.

At import time this module tries (and, on this Python 3 environment, fails) to import `scipy.weave` — a long-defunct just-in-time C-compilation package used by two legacy functions (`Hsr_c`, `Occultation_approx`, `Weights_transit`, `Point_source_eclipse_width`... actually just the ones with inline C `code` strings) to inline-compile fast C loops. The failure is caught and only produces a warning; the module still imports and works because a complete, pure-Python/`shapely`-based fallback path exists (`Occultation_shapely`).

**The physics/math**, function by function:

- **`Hsr(y1, z1, y2, z2, faces)`** — "Hidden Surface Removal," pure-Python version. For each vertex of the back (eclipsed) star's mesh, checks whether it falls inside a triangle formed by the three nearest vertices of the front (eclipsing) star, using barycentric coordinates (`inside_triangle`, imported implicitly from elsewhere — see note below). If a vertex is hidden, all faces sharing that vertex get their hidden-weight incremented. The final weight per face ranges 0 (fully visible) to 1 (fully hidden), based on how many of its 3 vertices are occulted.

- **`Hsr_c` / `Occultation_approx` / `Weights_transit`** — The `scipy.weave`-accelerated C versions of the same hidden-surface-removal idea, plus a "transit weight" redistribution helper (`Weights_transit`) that maps weights computed on a coarse, low-resolution mesh onto the indices of a higher-resolution mesh (`weight_lowres[inds_highres[i]] += weight_highres[i]`) — used when Icarus computes the eclipse geometry on a lower-detail "hi-def" mesh for speed and then needs to redistribute those weights back onto the full-resolution surface array (`Core.StarBinary` keeps both a normal-resolution and "_hd" high-resolution mesh for exactly this purpose).

- **`Occultation_shapely(vertices, faces_ind, incl, orbph, q, ntheta, radii)`** — The maintained, pure-Python occultation calculation. Projects the front star's outline (approximated as a polygon with `ntheta` vertices at radii `radii`, one radius per angle around the star as seen in projection) onto the sky plane at the current orbital phase via `Observer_2Dprojection`. Projects the back star's mesh faces similarly, builds a `shapely.geometry.Polygon` for each face, and for every face that geometrically intersects the front star's silhouette, computes the *fractional uncovered area* as `1 − (intersection area)/(face area)` using `shapely`'s polygon intersection routine. This is a much more accurate area-based occultation weight than the vertex-counting `Hsr`/`Occultation_approx` schemes, at some computational cost — which is why the surrounding `StarBinary.Flux_eclipse` machinery uses a coarser high-def/low-def mesh strategy to keep it fast.

- **`Observer_2Dprojection(x,y,z,incl,orbph,xoffset)` / `Observer_3Dprojection(...)`** — The core geometric transform: rotates a point from the binary's own orbital-plane coordinate system into the observer's sky-plane frame. Given orbital inclination `i` and orbital phase `φ` (in cycles, 0=inferior conjunction), the transform first rotates by orbital phase about the orbital angular-momentum axis:
  ```
  x' = x·cos(2πφ) + y·sin(2πφ)
  y' = -x·sin(2πφ) + y·cos(2πφ)
  ```
  then tilts by the inclination to project onto the sky:
  ```
  z_sky = z·sin(i) + x'·cos(i)      (2-D version: y_sky = y', z_sky as above)
  ```
  For the 3-D version, the full rotated 3-vector `(x,y,z)_sky` is returned (used for e.g. terminator/limb 3-D visualisations). An optional `xoffset` recentres coordinates measured from a star's own center onto the binary barycenter, by recursively projecting the offset itself and adding it (handles the fact that neither star sits exactly at the coordinate origin).

- **`Point_source_eclipse_width(term_x, term_y, term_z, incl, ntheta=None)`** — Given the 3-D coordinates of the star's *terminator* (the day/night boundary curve, computed by `Core.Star.Terminator()`), computes what fraction of the orbital period a hypothetical point-source companion (e.g. a pulsar) would spend eclipsed behind the star. It converts the terminator into polar coordinates `(ρ,φ)` around the sub-companion point, projects it onto the sky (`sin ρ cos φ`, `sin ρ sin φ`, `cos ρ`), and then works out the maximum angular extent `y_max` the terminator subtends *along the observer's circular sky-track* (an observer at inclination `i` traces a circle of angular circumference `2π sin(i)` on the sky as seen from the companion over one orbit). The fractional eclipse duration is then `w = 2·arcsin(y_max) / (2π sin i)`.

**Data flow.** `Occultation_shapely`/`Hsr_c`/`Occultation_approx` are called from `CoreBinary.StarBinary.Flux_eclipse` (the live eclipse-flux method) to weight each surface element's contribution during eclipse. `Observer_2Dprojection`/`Observer_3Dprojection` are used throughout — by the eclipse functions above, and directly by `icarus-local/Plot_star_surface.py` for visualisation. `Point_source_eclipse_width` is a standalone diagnostic used to estimate pulsar eclipse durations from a computed stellar model.

*(Note: `Inside_triangle`, `Overlap`, and `System_2Dprojection` — dead, unreferenced helper functions that used to live in this module — are not present in the current version of this file.)*

---

### `Utils/Flux.py`

**What it does.** Pure unit-conversion and physics-of-light functions: magnitude ↔ flux, "asinh" (softened) magnitudes for faint-source photometry, interstellar dust extinction, and stellar limb darkening.

**The physics/math**, function by function:

- **`Asinh_to_flux` / `Flux_to_asinh`** — Implements the Lupton, Gunn & Szalay (1999) "asinh magnitude" (a.k.a. Luptitude) system, designed so that faint or negative-flux measurements (which are unavoidable in noisy photometry) don't produce undefined `log`-based magnitudes. Standard Pogson magnitudes are `m = -2.5·log10(F/F0)`; asinh magnitudes replace the log with an inverse hyperbolic sine:
  ```
  m = zp − (2.5/ln10)·[ asinh(F/2b) + ln(b) ]
  ```
  implemented here as `m = (zp − 2.5·log10(b)) − pogson·arcsinh(F/2b)` where `pogson = 2.5·log10(e) = 2.5/ln(10) ≈ 1.0857`, and `b` is the "softening parameter" that sets the flux scale below which the asinh magnitude smoothly flattens out instead of diverging (as a normal log-magnitude would for `F→0` or `F<0`). If not supplied, `b` is inferred from the flux uncertainty as `b = σ_F·sqrt(pogson)` — a standard SDSS-style choice tying the softening to the noise level. Error propagation follows from differentiating: `σ_m = pogson/(2b) · σ_F / sqrt(1+(F/2b)²)`.

- **`Flux_to_mag` / `Mag_to_flux`** — Standard Pogson (1856) magnitude system: `m = -2.5·log10(F/F0) + zp`, and its inverse `F = F0 · 10^(-(m-zp)/2.5)`. Error propagation via `dm/dF = -2.5/(F·ln10)` gives `σ_m = 2.5·log10(e)·σ_F/F`, and for the inverse, `σ_F = σ_m·F/(2.5·log10(e))`.

- **`Extinction(w, Rv=3.1, cardelli=False)`** — The interstellar dust extinction law, giving `A(λ)/A(V)` (extinction at wavelength λ relative to the V-band extinction) as a function of wavelength for a given total-to-selective extinction ratio `Rv = A_V/E(B-V)`. Implements **both** the Cardelli, Clayton & Mathis (1989) law and the O'Donnell (1994) revision (a small correction to Cardelli's optical/near-IR polynomial coefficients), selected by the `cardelli` flag (default `False`, i.e. O'Donnell). The extinction curve is built piecewise in `x = 1/λ` (inverse microns):
  - Far-IR (`0.3 ≤ x < 1.1`, roughly λ > 0.9 μm): power laws `a(x) = 0.574 x^1.61`, `b(x) = -0.527 x^1.61`.
  - Optical/near-IR (`1.1 ≤ x < 3.3`): 6th/8th-order polynomials in `y=x-1.82` (the coefficients differ between the Cardelli and O'Donnell variants — this is exactly the piece O'Donnell revised).
  - Near-UV (`3.3 ≤ x < 5.9`): Lorentzian-like forms, `a(x) = 1.752 - 0.316x - 0.104/((x-4.67)²+0.341)`, similarly for `b(x)`.
  - Far-UV (`5.9 ≤ x < 8.0`): the same near-UV form plus an extra cubic "FUV bump" correction (`f_a`, `f_b`).
  - Extreme UV (`8.0 ≤ x ≤ 10.0`): a different cubic polynomial in `(x-8)`.
  In every regime, the final extinction is `A(λ)/A(V) = a(x) + b(x)/Rv` — this `a + b/Rv` structure is the defining feature of the CCM-family laws, separating a nearly-universal shape `a(x)` from an `Rv`-dependent correction `b(x)/Rv`. Outside `0.1–10 μm⁻¹` the function returns `NaN` (undefined).

- **`Limb_darkening(lam, mu)`** — Neckel (2005) limb-darkening law for the Sun, valid for `0.37–1.1 μm`. `mu = cos(θ)` is the cosine of the angle between the line of sight and the local surface normal (`mu=1` at disk center, `mu→0` at the limb). Three wavelength-dependent 5th-order polynomials in `mu` (`L_300_372`, `L_385_422`, `L_422_1100`, selected by wavelength range) each have the form
  ```
  I(mu)/I(1) = a0 + (a1 + (a2 + (a3 + (a4 + a5·mu)·mu)·mu)·mu)·mu
  ```
  (a nested/Horner-scheme polynomial evaluation) where the coefficients `a_i` themselves depend weakly on wavelength via terms like `a_i = a_i0 + a_i1/λ + a_i5/λ⁵`. This limb-darkening law appears in `icarus-local/Limb_darkening_Claret.py` too (a different, more general limb-darkening parameterization based on Claret's tables); this `Utils/Flux.py` copy is the Neckel solar-specific version.

**Data flow.** `Flux_to_mag`/`Mag_to_flux`/`Asinh_to_flux`/`Flux_to_asinh` are called from `Photometry._Setup` to convert whatever units (magnitude or flux) the user's data file used into the other, so that both representations are always available for `Calc_chi2`. `Extinction` is a standalone utility for computing extinction curves — note that the live model-fitting code path in `Spectroscopy.Get_flux` actually uses the `dust_extinction` third-party package's `F99` (Fitzpatrick 1999) law instead of this module's `Extinction` function, so this function is more of a general-purpose utility than something wired into the main fitting pipeline today.

---

### `Utils/Filter.py`

**What it does.** Passband/filter-integration utilities: given a spectrum and a filter transmission curve, compute the effective (band-integrated) flux, following the standard photometric-system conventions.

**The physics/math**, function by function:

- **`Band_integration(band_func, w, f, input_nu, AB, mask, method)`** — Integrates a spectral flux `f(w)` against a filter response `S(w) = band_func(w)` to get the single band-averaged flux value a photometer would measure. Implements the equations from Bessell & Murphy (2012), appendix A. In the **AB system** (flux density per unit frequency, ⟨f_ν⟩):
  ```
  ⟨f_ν⟩ = ∫ f_ν · S_ν / ν dν   /   ∫ S_ν/ν dν       (input in frequency, their eq. A12a)
  ⟨f_ν⟩ = ∫ f_λ · S_λ · λ dλ   /   ∫ S_λ·c/λ dλ      (input in wavelength, their eq. A12b)
  ```
  In the **ST system** (flux density per unit wavelength, ⟨f_λ⟩), the analogous eq. A11 forms are used. The integral itself is done either by Simpson's rule (`scipy.integrate.simps`, the default) or a simple trapezoid sum, and an optional boolean `mask` can zero out both numerator and denominator at masked wavelengths (e.g. to exclude a telluric absorption feature from the band integral).

- **`Doppler_boosting_factor(band_func, w, f, velocities, ...)`** — Computes the fractional change in a band-integrated flux due to a line-of-sight velocity `v` (the "Doppler boosting" effect: a moving source's spectrum is both wavelength-shifted and relativistically beamed/de-beamed). For each trial velocity, the wavelength axis is Doppler-shifted (`w_shifted = w·sqrt((1±v/c)/(1∓v/c))`, the relativistic Doppler formula) and the band flux is recomputed at the shifted wavelengths, then divided by `(1+v/c)^5` — the "boost = 5" here is the standard bolometric+spectral-slope combination for flux-calibrated broadband photometry (photon-counting + relativistic beaming + the usual `(1+z)³` volume/time-dilation factors combine to a `(1+v/c)^n` scaling whose exponent depends on the source spectral index; Icarus uses the conventional `n=5` approximation used throughout this codebase, e.g. also in `Utils.Series.Doppler_shift_spectrum`).

- **`Load_filter(band_fln, conv, kind, provide_bounds)`** — Reads a two-column ASCII filter-response file and returns a `scipy.interpolate.interp1d` callable (the `band_func` used by the two functions above), sorted by wavelength and zero-padded outside the tabulated range.

- **`Pivot_wavelength(band_func, w)`** — The "pivot wavelength" of a filter (Bessell & Murphy 2012, eq. A15): `λ_pivot = sqrt[ ∫S(λ)λ dλ / ∫S(λ)/λ dλ ]` — the wavelength at which converting between `f_ν` and `f_λ` units introduces no systematic bias for a flat-in-`f_ν` source, commonly quoted alongside a filter's effective wavelength.

- **`Resample_grid(w, f, resample, wrange, axis)`** — General-purpose linear resampling/trimming of a (possibly multi-dimensional) grid along one axis, using `Series.Getaxispos_vector` to find fractional interpolation indices and blending `f_new = f[pos]·(1-weight) + f[pos+1]·weight`.

**Data flow.** These are the building blocks used to precompute photometric band-integrated fluxes when generating the HDF5 atmosphere grids used by `Photometry` (see the `icarus-local/Make_Photometry_Files_*.py` scripts, documented separately). `Doppler_boosting_factor` specifically underlies the precomputed "Doppler boosting coefficient" grids consumed by `Photometry_doppler`/`Atmosphere.AtmoGridDoppler`.

---

### `Utils/Spherical_harmonics.py`

**What it does.** A from-scratch (non-`healpy`, non-`pyshtools`) implementation of real and complex spherical harmonics, decomposition and re-composition of a scalar field on a sphere, used by the `Star_temperature`/`Star_diffusion` variants to represent non-uniform surface temperature distributions.

**The physics/math.** Spherical harmonics `Y_l^m(θ,φ)` are the natural orthogonal basis functions for scalar fields on a sphere, parameterized by degree `l≥0` and order `-l≤m≤l`.

- **`Legendre_assoc(l, m, x)`** — Computes the associated Legendre polynomial `P_l^m(x)` (with `x=cos θ`) using the standard stable recursion: start from `P_m^m(x) = (-1)^m · Xfact(m) · (1-x²)^(m/2)` (with `Xfact(m) = (2m-1)!!/sqrt((2m)!)`, a normalization factor computed iteratively to avoid overflow), then `P_{m+1}^m(x) = x·sqrt(2m+1)·P_m^m(x)`, then climb up in `l` via the three-term recurrence `P_l^m = [x(2l-1)P_{l-1}^m - sqrt((l-1)²-m²)P_{l-2}^m] / sqrt(l²-m²)`.

- **`Ylm(l,m,phi,theta)` / `Ylmr(l,m,phi,theta)`** — The complex and real spherical harmonics respectively, built from the associated Legendre function times an azimuthal factor: `Y_l^m = P_l^m(cosθ)·e^{imφ}` for `m>0` (complex form, including the Condon-Shortley phase `(-1)^m`), or, for the **real** form used everywhere else in Icarus, `Y_l^m = sqrt(2)·P_l^m(cosθ)·cos(mφ)` for `m>0` and `sqrt(2)·P_l^{|m|}(cosθ)·sin(|m|φ)` for `m<0` (the standard real spherical-harmonic basis obtained by taking `√2·Re` and `√2·Im` of the complex `m>0` harmonics).

- **`Normalization(val)` / `Norm_type` (module-level global)** — A global toggle between two normalization conventions: `val=0` gives coefficients normalized so `∫|Y_lm|² dΩ = 4π/(2l+1)` isn't unity (a "4π" convention), while the default `val=1` ("Schmidt semi-normalization") makes the spherical harmonic coefficients directly interpretable as the min/max value the corresponding term can contribute to the field — this is the convention consistently used in the `Core.Star_temperature`/`Core.Heat_redistribution` code, which is why `Core/Heat_redistribution.py` explicitly converts between "Icarus' Schmidt normalization" and Healpix's "orthonormal" convention when interfacing with `healpy`.

- **`Decomposition(lmax, phi, theta, f, weights)` / `Composition(alm, phi, theta)`** — The forward and inverse spherical-harmonic transforms for a *pixelized* (already-sampled-on-a-grid) function `f`. `Decomposition` computes each coefficient by a discrete quadrature `A_lm ≈ norm/N · Σ_pixels [w · f · Y_lm(pixel)]` (using `Almr`, the per-mode helper), while `Composition` sums `f(θ,φ) = Σ_lm A_lm · Y_lm(θ,φ)` back up from a flat list of coefficients `[A00, A1,-1, A10, A11, A2,-2, ...]`.

- **`Xfact(m)`** — Just the helper `(2m-1)!!/sqrt((2m)!)` computed via an iterative product-and-sqrt loop to control numerical overflow for large `m` (rather than computing the double factorial and the factorial separately and dividing, which would overflow much sooner).

- **`Pretty_print_alm`** — A diagnostic printer, arranging the coefficient list either inline (`l=2,m=-1: 0.123 ...`) or as a triangular/diamond matrix display.

**Data flow.** This module is the pure-Python spherical-harmonics engine that `Core.Star_temperature` uses directly (its `_Calc_teff`/`Spherical_coefficients` methods call `Composition`/`Decomposition` to go from a set of temperature spherical-harmonic coefficients to an actual per-surface-element temperature and back). `Core.Heat_redistribution.py` uses a *different*, `pyshtools`-based spherical-harmonic engine for its sparse-matrix heat-diffusion solver (for performance reasons), but explicitly converts between the two normalization conventions where the two systems interface.

---

### `Utils/Series.py`

**What it does.** Time-series / 1-D array utilities: convolution, resampling, and Doppler-shifting spectra. Several functions here are thin Python-side wrappers around routines actually implemented in compiled Cython (`Icarus.Cython.__Series__`), imported here via `from ..Cython.__Series__ import *` — so functions like `Getaxispos_vector`, `Interp_linear`, `General_polynomial_fit` that other files call as `Utils.Series.X` are really living in compiled code, re-exported through this module.

**The physics/math**, function by function:

- **`Convolve_gaussian_tophat(arr, sigma, top)`** — Builds a combined instrumental-response kernel: a Gaussian of width `sigma` (representing, e.g., seeing/PSF blurring) convolved with a tophat of width `top` (representing, e.g., a finite spectrograph slit or pixel binning), then applies that combined kernel to the input array via `scipy.ndimage.convolve1d`. This is the standard way to simultaneously model both a smooth PSF and a finite-width instrumental sampling window in one pass.

- **`Doppler_shift_spectrum(fref, wref, wobs, v)`** — Doppler-shifts a reference spectrum onto a new (observed) wavelength grid, including **Doppler boosting**. The physical basis (spelled out in the docstring): specific intensity per unit frequency cubed, `I_ν/ν³`, is a Lorentz invariant, and equivalently `I_λ/ν⁵` is invariant for per-wavelength intensity. So a source moving with `v/c` (positive = redshift) has its *flux* boosted/dimmed by `(ν/ν')ⁿ ≈ 1+n·v/c` for the corresponding invariant power `n` — here, working in `F_λ`, the boosting factor is `(1+5v/c)`. The actual interpolation onto the new wavelength grid is delegated to the compiled `Get_Doppler_shift_spectrum` (imported from Cython).

- **`Doppler_shift_spectrum_integrate(fref, wobs, v, refstart, refstep)`** — Same physical idea as above but performs a proper flux-conserving integration (rather than a simple interpolation) when the observed bins are wider than the reference spectrum's native sampling — appropriate when the model spectrum needs to be degraded to match a coarser instrumental resolution. Delegates to compiled `Get_Doppler_shift_spectrum_integrate`.

- **`FFTConvolve1D(in1, in2, axis)`** — A same-length ("same"-mode) 1-D convolution implemented via the convolution theorem (`FFT(conv) = FFT(in1)·FFT(in2)`), padded to the next power of 2 for FFT efficiency, then center-cropped back to the input's original shape.

- **`Resample_linlog(xold)` / `Resample_loglin(xold)`** — Convert a wavelength array between linear and logarithmic sampling while trying to preserve spectral resolution: `Resample_linlog` computes the (nearly constant, since input is linear) fractional-step `z = λ_{n-1}/λ_n - 1` at the high-wavelength end (which is the *coarsest* relative sampling of a linear grid) and builds a geometric (i.e. constant-velocity-step, since a log-spaced wavelength grid corresponds to a linear grid in velocity via the non-relativistic Doppler relation `z ≈ v/c`) grid with that same relative step everywhere, so no spectral information is lost anywhere along the range. `Resample_loglin` does the reverse using the *finest* (low-wavelength) step size of the log-spaced input as the new fixed linear step.

- **`Constrained_lstsq_fit(data, M, Pinv, mu, L_b)`** — A Bayesian linear regression with a Gaussian prior, solved via Cholesky decompositions for numerical stability (used by `Spectroscopy.Rescale_spectra`'s "Fourier" rescaling mode). Given a linear model `data ≈ M·s` with data covariance `C` (its banded Cholesky factor `L_b` precomputed) and a Gaussian prior on the parameters `s ~ N(mu, Pinv⁻¹)`, this computes:
  - The posterior precision `P̄ = Pinv + Mᵀ C⁻¹ M`.
  - The posterior mean `s = P̄⁻¹ (Mᵀ C⁻¹ data + Pinv·mu)`.
  - The **marginal log-likelihood** (marginalizing over the posterior of `s`, i.e. the Bayesian "evidence" for this particular rescaling given the prior), which for a Gaussian linear model has the closed form
    ```
    logL = -0.5·[ yᵀC⁻¹y + muᵀPinv·mu − sᵀP̄s ] − 0.5·log|C| + 0.5·log|Pinv| − 0.5·log|P̄|
    ```
    computed here using `logdetC = 2·Σlog(diag(L_b))` etc. (the standard `log|A| = 2Σlog(diag(chol(A)))` identity). This lets `Spectroscopy.Get_flux`/`Rescale_spectra` penalize overly-wiggly "smooth continuum rescaling" functions in a principled Bayesian way rather than with an ad-hoc regularization term.

**Data flow.** `Doppler_shift_spectrum`/`Doppler_shift_spectrum_integrate` are called from `Spectroscopy.Rebin`/`Process_flux` and from `SpecRV.gen_vel_grid` whenever a model spectrum needs to be shifted to a trial radial velocity. `Constrained_lstsq_fit` is the computational core of `Spectroscopy.Rescale_spectra`'s Fourier-basis continuum-normalization mode. `Getaxispos_vector`/`Interp_linear*`/`General_polynomial_fit` (compiled, re-exported here) are used pervasively for all the resampling/interpolation done throughout `Photometry` and `Spectroscopy`.

---

### `Utils/Misc.py`

**What it does.** Grab-bag of small numerical helpers used across the fitting code.

- **`Fit_linear(y, x, err, m, b, output, inline)`** — Weighted linear least-squares fit `y = m·x + b`, delegating to `scipy.linalg.lstsq`. Notably flexible: either `m` or `b` (or neither) can be held fixed, in which case the corresponding column is dropped from the design matrix and the fixed value substituted in. This is the workhorse used repeatedly in `Photometry.Calc_chi2` to fit for the best photometric zero-point offset between model and data in each band, and in `Photometry.Get_Keff` to fit `K_eff·sin(2πφ)` to a computed velocity curve.
- **`Pprint(arr, show_index, max_lines)`** — Pretty-prints a 2-D array using `astropy.table.Table`'s formatter, optionally with a row-index column.
- **`Sort_list(lst, cols)`** — In-place multi-key sort of a list of tuples, sorting by the *last* key in `cols` first and the *first* key last, which (because Python's sort is stable) produces the correct lexicographic multi-column ordering.

**Data flow.** `Fit_linear` is imported directly by name (`from .Misc import Pprint` in `import_modules.py`, and `Utils.Misc.Fit_linear` used explicitly elsewhere) into essentially every `Photometry`-family class's `Calc_chi2` method.

---

### `Utils/Grid.py`, `Utils/GridSpectro.py`, `Utils/Tessellation.py`

**What they do.** These three files contain **no Python logic of their own** — each is a two-line shim, e.g. `Grid.py` is just `from ..Cython.__Grid__ import *`. They exist purely so that code can write `Utils.Grid.Interp_photometry(...)` or `Utils.Tessellation.Match_triangles(...)` instead of reaching into the `Cython` subpackage directly; the real implementations (photometric-grid interpolation, spectroscopic-grid interpolation, and mesh-triangle-matching respectively) are compiled Cython routines documented in the `Core`/`Cython` section of this codebase's documentation. **Data flow:** anywhere `Utils.Grid.*`/`Utils.GridSpectro.*`/`Utils.Tessellation.*` is called (mostly inside `Atmosphere.Atmo*` classes' flux-interpolation methods and inside `Core.Star._Tessellate_*`), it is calling straight into compiled code via this thin re-export.

### `Utils/Logger.py`

**What it does.** Sets up Python's standard `logging` module for the whole package: registers custom low-numbered debug levels (`DEBUG5`–`DEBUG8`, used throughout the codebase's `logger.log(9, "start")`/`logger.log(9, "end")` tracing calls that bracket most methods) and configures a console log handler with a fixed format string. Every other module does `logger = logging.getLogger(__name__)` and then `import_modules.py`'s wildcard import brings in the already-configured root logger setup. There is a dead branch (`if False:`) showing how one *would* set up file+console logging, kept as a reference/template but never executed.

---

## PART 2 — `Photometry/`

All classes in this package answer one question: "given a set of binary-star parameters, what magnitude/flux does the model predict at each observed orbital phase, and how well does that match the data?" They differ only in *how the companion star's temperature/flux is computed* (constant vs. spotted vs. spherical-harmonic vs. diffusion-redistributed vs. Doppler-boosted vs. with-a-disk), by delegating to a different `Core.Star_*` subclass.

### `Photometry/Photometry.py` — the base class

**What it does — plain language.** `Photometry` reads (1) a list of photometric bands with their pre-computed atmosphere grids, and (2) light-curve data files (phase, magnitude-or-flux, error) for each band. Given a trial set of binary parameters, it asks the `Core.Star` object to build the companion's surface, evaluates the model flux at each observed orbital phase, and returns a chi-square comparing model to data.

**The physics/math**, method by method:

- **`__init__(atmo_fln, data_fln, ndiv)`** — Reads the atmosphere-grid list file and the data file (see `_Read_atmo`/`_Read_data` below), checks the counts match, builds a plain `Core.Star` mesh with `ndiv` surface subdivisions, and calls `_Setup()`.

- **`Calc_chi2(par, do_offset, ...)`** — The central chi-square function. `par` is the physical parameter dictionary: `q` (mass ratio), `porb` (period, s), `incl` (inclination, rad), `k1` (RV semi-amplitude, m/s), `omega` (corotation factor = spin/orbital), `filling` (Roche-lobe filling fraction), `tempgrav` (gravity-darkening exponent β; 0.25 for radiative envelopes per von Zeipel's law, 0.08 for convective per Lucy 1967), `temp` (a dict giving the base/irradiation temperatures — the effective temperature combines them as `T_eff⁴ = T_base⁴ + T_irr⁴`, applied per-surface-element with projection/distance geometry baked into `Core.Star`), `dm` (distance modulus), `av` (V-band extinction). Two modes:
  - `do_offset=False`: model is directly compared to data with the given `dm`/`av` baked in: `χ² = Σ_i Σ_j [(data_ij − (model_ij+DM+A_i))/σ_ij]²` (band `i`, point `j`, `A_i` the band's extinction coefficient times `av`).
  - `do_offset=True` (the default, used for real fitting): for **each band**, an arbitrary flux offset is first fitted independently (`Utils.Misc.Fit_linear` with slope fixed to 1, or fixed to 0 in flux space with a multiplicative rather than additive offset), giving a per-band `χ²_data` and a best-fit `offset_i`. Then a *second* linear fit is done across bands, fitting the model `offset_i = DM + av·A_i` (a straight line in extinction-coefficient space, with `DM` as intercept and `av` as slope!) — this exploits the fact that `A_i` is itself basically a wavelength-dependent quantity, so fitting distance modulus and extinction is literally a linear regression of "band-offset vs. band-extinction-coefficient." The total chi-square is `χ² = χ²_data + χ²_band` where `χ²_band` is this second fit's residual sum-of-squares. This two-stage "offset then fit-the-offsets" scheme lets each band's flux calibration float (accounting for absolute-calibration systematics between different telescopes/instruments/epochs) while still constraining a single global `(DM, A_V)`.

- **`Get_flux(par, ...)`** — Calls `Make_surface`, then for each dataset evaluates `star.Flux(phase)` (physical flux) or `star.Mag_flux(phase)` (magnitude) at every observed phase (or at `nsamples` evenly-spaced phases, followed by a **cubic** phase-interpolation back onto the actual data phases — the four-point cubic-convolution weights `(-w³+3w²-2w)/6` etc. are hand-coded here for speed, avoiding recomputing the expensive surface-flux integral at every single observed phase when many points share nearly the same phase). Datasets sharing the same band (`self.grouping`) are computed only once and copied, since the flux curve shape is identical — only the extinction/zero-point offset differs.

- **`Get_flux_theoretical(par, phases, ...)`** — Same as `Get_flux` but evaluated at arbitrary user-supplied phases rather than the data's own phases (used for plotting smooth model curves), with no cubic-interpolation shortcut.

- **`Get_Keff(par, nphases, atmo_grid, ...)`** — Computes the luminosity-weighted effective radial velocity semi-amplitude `K_eff` (as opposed to the dynamical `K1` you put in): evaluates `star.Keff(phase)` at `nphases` evenly-spaced phases (this integrates the flux-weighted line-of-sight velocity over the visible surface — the "center-of-light" velocity, as opposed to the "center-of-mass" velocity `K1`, exactly analogous to the `CoL`/`CoM` distinction documented under `SpecRV.get_surface` below) and fits `K_eff·sin(2πφ)` to the resulting curve via `Utils.Misc.Fit_linear`.

- **`Make_surface(par, ...)`** — Thin wrapper that unpacks `par` (dict or list) and calls `self.star.Make_surface(...)`, forwarding `post_irr_gravdark`/`gravdark_threshold` flags that control *when* gravity darkening is applied relative to irradiation (see `Core.Star._Calc_teff`, documented separately).

- **`Pretty_print(par, ...)`** — Diagnostic printer: recomputes derived quantities (Roche-lobe size via `star.Roche()`, volume-averaged radius via `star.Radius()`, component masses) and prints a human-readable summary.

- **`_Read_atmo(atmo_fln)`** — Parses a simple text file: one line per band, `band_name band_filename [extinction_coefficient]`, loading each band's HDF5 atmosphere grid via `Atmosphere.AtmoGridPhot.ReadHDF5`.

- **`_Read_data(data_fln)`** — Parses the light-curve data file, supporting 3 historical column-count formats (7/8/9 columns) for backward compatibility, ultimately populating `self.data` with per-band arrays of `phase`, `mag`/`mag_err` or `flux`/`flux_err`, a `calib` (band calibration error), and a `softening` parameter (0 → standard magnitudes; nonzero → asinh magnitudes, see `Utils.Flux.Asinh_to_flux`).

- **`_Setup()`** — Post-processes the read-in data: computes each dataset's extinction-coefficient array, fills in whichever of `mag`/`flux` wasn't directly provided (via `Utils.Flux.Mag_to_flux`/`Flux_to_mag`, or the asinh variants if `softening≠0`), and builds the `self.grouping` array that flags which datasets share the same band (for the `Get_flux` caching shortcut above).

**Data flow.** `Photometry` is instantiated and driven from `icarus-local`'s `IcarusMCMC`-family classes (`Spectro_Core.py` etc.), whose `phot_loglike`/`phot_loglike`-equivalent methods call `Calc_chi2`. Internally it drives `Core.Star` (surface/flux physics) and `Atmosphere.AtmoGridPhot` (band flux interpolation), and leans on `Utils.Misc.Fit_linear`, `Utils.Flux.*`, and `Utils.Series.Getaxispos_vector` throughout.

### `Photometry/Photometry_diffusion.py`, `Photometry_spots.py`, `Photometry_temperature.py`

**What they do.** Thin subclasses of `Photometry` that override only `_Init_lightcurve` (to build a `Core.Star_diffusion`/`Star_spots`/`Star_temperature` instead of a plain `Star`) and `Make_surface` (to forward the extra constructor/temperature-dict parameters each variant needs). No new physics lives in these files — the actual temperature-distribution math (heat redistribution PDE, discrete spot Gaussians, spherical-harmonic temperature field) lives in the corresponding `Core.Star_*` class (documented separately). Specifically:
- `Photometry_diffusion` additionally accepts `lmax`, `polar_convection_profile`, `SHMultiplicator_file`, `maxit`, `accuracy` — all forwarded straight to `Core.Star_diffusion.__init__` and re-used at every `Make_surface` call; its `temp` dict additionally carries `diffusion`/`convection` sub-dicts.
- `Photometry_spots`'s `temp` dict carries `spot_N` sub-dicts, each with `temp` (temperature excess/deficit at spot center), `rad` (Gaussian σ), `theta`/`phi` (spot center co-latitude/longitude).
- `Photometry_temperature`'s `temp['tbase']` can be a *list* of spherical-harmonic coefficients `[A00, A1-1, A10, A11, ...]` instead of a scalar, letting the base temperature itself vary non-uniformly, decomposed/recomposed via `Utils.Spherical_harmonics`.

### `Photometry/Photometry_doppler.py`

**What it does.** Adds relativistic Doppler-boosting to the photometric flux calculation. Reads an *extra* atmosphere-grid column per band — a "Doppler boosting coefficient" grid (`Atmosphere.AtmoGridDoppler`, precomputed via `Utils.Filter.Doppler_boosting_factor` — see above) — and calls `star.Flux_doppler`/`star.Mag_flux_doppler` (which fold in the `(1+v/c)^n` boosting factor per surface element, using each element's own line-of-sight velocity) instead of the plain `Flux`/`Mag_flux`. Otherwise byte-for-byte the same offset-fitting/chi-square machinery as the base class (the `Get_flux`/`Get_flux_theoretical` methods here are near-verbatim copies of `Photometry.py`'s, just swapping in the Doppler-aware Star methods) — `Get_Keff` explicitly warns that it ignores Doppler boosting since the base-class `Keff` computation doesn't know about it.

### `Photometry/Photometry_disk.py`

**What it does — plain language.** A standalone (not a `Photometry` subclass — it re-implements the whole pipeline independently, predating the current `Photometry` class) variant that adds a **constant flux contribution from an accretion disk** around the companion (in most Icarus use-cases, a neutron star/pulsar), on top of the irradiated-star flux.

**The physics/math:**
- The constructor takes `porb`, `x2sini` directly (rather than `q`) and derives `K_to_q = Utils.Binary.Get_K_to_q(porb, x2sini)`, so parameter vectors here use `K` (RV semi-amplitude) directly rather than `q`; every `Make_surface`/`Get_flux` call does `q = par[5]*self.K_to_q` and `tirr = (T_day⁴ − T_night⁴)^0.25` inline (the irradiation temperature is derived from front/back temperatures rather than specified directly).
- **`Get_flux`** calls `star.Mag_flux_disk(phase, disk=D)` which is (per `Core.Star_disk`, documented separately) simply `mag_from(flux_star + D)` — i.e. the disk contributes as a constant additive term in *flux* space before the log/magnitude conversion, physically modelling an unresolved, phase-independent extra light source.
- **`Calc_chi2_disk`** fits for the best disk flux `D` (and optionally a term `D·(1 + slope·phase)`, "a hack... especially handy for [specific-date] data" per the code comment, i.e. a linearly-time-varying disk contribution for one specific dataset flagged by an `_` in its ID) via `scipy.optimize.leastsq`, minimizing magnitude residuals; it also optionally folds in prior-constraint chi-square terms for previously-measured `DM`, `A_V`, and `K_eff` (`chi2DM = ((DM_prior−DM)·1/σ_DM)²` etc. — classic Gaussian-prior "soft constraint" terms bolted onto the data chi-square).
- **`Pretty_print`** computes and prints the irradiation efficiency `η = L_irr/Ėdot` (spin-down-power-to-irradiation-luminosity ratio, a key diagnostic for pulsar-companion systems) where `L_irr = σ·T_irr⁴·(4π·a²)` (`a` = orbital separation) is the actual pulsar luminosity intercepted, converted from SI to cgs (`×1e3` for `σ`, `×100²` for the area) then to solar units (`/3.839e33`).
- Uses PGPLOT (`ppgplot`) for its `Plot` method — a plotting backend that has been superseded by matplotlib elsewhere in the codebase (this file's `Plot` method references `ppgplot`/`plotxy` symbols that are not imported anywhere in this file, a pre-existing latent bug: it would raise a `NameError` if `Plot` were ever actually called; not fixed here).
- Its `_Read_atmo` references `Atmosphere.Atmo_grid`/`Atmo_grid_BTSettl7` classes — these no longer exist under those names in the current `Atmosphere` package (a historical `Atmo_grid`→`AtmoGrid` rename was never propagated to this file), so this class's atmosphere-reading path is not currently functional; this is a pre-existing condition, left untouched per the project's constraints.

### `Photometry/Photometry_legacy.py`

**What it does.** The predecessor of `Photometry.py`, explicitly deprecated in favor of it (`DeprecationWarning` raised in `__init__`) but kept for backward compatibility with old fitting scripts. Structurally near-identical to `Photometry.py` — same `Calc_chi2` two-stage offset-fitting logic, same `_Read_atmo`/`_Read_data`/`_Setup` pattern — with three real differences: (1) its constructor takes `porb`, `x2sini` and computes `q` via `K_to_q` exactly like `Photometry_disk` above, rather than taking `q` directly; (2) every method accepts an optional `func_par` callback that can transform/constrain the parameter vector before use (a generic hook for imposing parameter relationships or bounds that predates the more modern prior-transform machinery in `icarus-local`); (3) its `Plot`/`Plot_theoretical` methods use PGPLOT (`ppgplot`) rather than matplotlib.

---

## PART 3 — `Spectroscopy/`

Where `Photometry` compares model vs. data one broadband number at a time, `Spectroscopy`/`SpecRV` compare entire model spectra (flux vs. wavelength) to observed spectra, phase by phase — used for measuring things like line-strength variations, radial-velocity curves, and equivalent widths as a function of orbital phase.

### `Spectroscopy/Spectroscopy.py`

**What it does — plain language.** Reads a set of observed spectra (each tagged with an orbital phase and its own atmosphere-grid file), and for a trial parameter set, generates model spectra (accounting for each surface element's own Doppler shift due to orbital + rotational motion) and computes a log-likelihood comparing model to data, after fitting out a smooth "continuum rescaling" function per spectrum (to absorb flux-calibration/continuum-normalization systematics that aren't part of the physical model).

**The physics/math**, method by method:

- **`Gaussian_line(wav, amp, mean, width, flux_scale)`** — A simple Gaussian emission-line profile `amp·flux_scale·exp(-(λ-λ0)²/2σ²)`, used for fitting an optional extra emission-line component on top of the stellar model (e.g. Hα emission from an accretion disk/wind not captured by the stellar atmosphere model).

- **`Whitened_chi2(data, model, L_b)`** — `resids^T · C⁻¹ · resids`, computed efficiently via the banded-Cholesky-factor solve `cho_solve_banded` rather than forming the full covariance matrix `C` and inverting it — this is the "whitened" (i.e., de-correlated by the noise covariance) chi-square that appears throughout this file wherever data has correlated (not just diagonal/independent) noise, e.g. from a squared-exponential correlated-noise model (see `Calc_logL`'s `data_cov_hyp` below).

- **`Emission_line_dchi2(amp, mean, width, wav, data, L_b, flux_scale)`** — The objective function minimized (via `scipy.optimize.minimize`) to fit an optional emission line: change in whitened chi-square from adding the line, `Δχ² = χ²(data−line) − χ²(data)`, plus a **Jeffreys-like prior** term `2·ln(amp+1)` that discourages the fit from inventing an arbitrarily large emission-line amplitude when the data don't strongly demand one (a soft, scale-invariant-ish regularization; the `+1` avoids the log diverging at `amp=0`).

- **`__init__(data_fln, ndiv)`** — Reads a "line list" data file (see `__Read_data`), builds a `Core.Star` mesh, and initializes cache flags (`data_cov_hyp`, `rescale_powspec_hyp`, `powspec_min_freq/max_freq`, `cached_velocity`) used to avoid recomputing expensive covariance-matrix Cholesky factorizations when hyperparameters haven't changed between calls (a real performance concern, since this is called at every likelihood evaluation inside an MCMC/nested-sampling loop).

- **`Make_surface`** — Same pattern as `Photometry.Make_surface`.

- **`Calc_logL(par, mode, velres, velocities, mask, data_cov_hyp, rescale_powspec_hyp, absorption_lines, emission_lines, ...)`** — The central log-likelihood function (spectroscopy's analogue of `Photometry.Calc_chi2`, but in `logL` rather than `χ²` form since spectroscopic likelihoods here explicitly include the `log|C|` normalization term for the correlated-noise model, which a plain χ² doesn't). Steps:
  1. Get the raw model flux at each observed phase (`Get_flux`, see below — this is where per-exposure orbital-phase "smearing" is handled).
  2. Optionally multiply in extra fixed absorption lines (e.g. interstellar/telluric lines that don't vary with orbital phase): `flux *= 1 − depth·exp(-(λ-λ0)²/2σ²)`.
  3. Call `Rescale_spectra` (see below) to fit a smooth continuum-normalization function per spectrum and get back a whitened log-likelihood.
  4. Optionally add one or more **Doppler-shifted emission lines** whose wavelength tracks the companion's orbital motion (`wav_shift = λ0·sqrt((1+v/c)/(1-v/c))` with `v = K1·sin(2πφ)+γ`), fit via the `Emission_line_dchi2` minimization above, and subtract the resulting `0.5·Δχ²` from the log-likelihood.

- **`Fit_flux`** — A simpler, older alternative to `Rescale_spectra`/`Calc_logL`: rebins model spectra to the data grid and computes per-spectrum chi-square via the module-level `Process_flux` function.

- **`Get_flux(par, wav, orbph, dorbph, velres, velocities, gravscale, atmo_grids, dm, av, Rv)`** — Generates model flux spectra. The interesting physics here is **orbital-phase (velocity) smearing**: since a real exposure integrates over a finite span of orbital phase `dphase` (not an instant), the companion's velocity — and hence Doppler shift — changes during the exposure. The code estimates the worst-case velocity change during the exposure (`V_exposure = K1·sin(2π·φ_exposure)` sampled across the exposure's phase range, `Vsmear = max−min`), and if that's larger than a reference velocity resolution `velres`, it computes several (`≥5`, enough for Simpson's-rule integration) sub-exposure spectra spanning the phase range and **numerically integrates them (Simpson's rule) to get the exposure-averaged spectrum**, rather than treating the whole exposure as if it happened at a single instant — this correctly blurs sharp spectral features (like an RV-shifting absorption line) by the velocity smear during the exposure, which otherwise would bias RV/line-shape measurements for long exposures. Finally, interstellar extinction is applied per-wavelength using the `dust_extinction` package's `F99` (Fitzpatrick 1999) reddening law, and the distance modulus scales the whole spectrum by `10^(-0.4·DM)`.

- **`Rescale_spectra(flux_model, flux, x, flux_err, mask, coeffs, ncoeff, mode, data_cov_hyp, rescale_powspec_hyp, powspec_min/max_freq)`** — The workhorse continuum-normalization + whitened-likelihood engine, in three modes:
  - **`'polynomial'`** (default): fits a low-order polynomial (order `ncoeff`, default 3) multiplicatively to the ratio of data to model, via `Utils.Series.General_polynomial_fit` (a compiled weighted-polynomial fit), then computes `logL = -0.5·(log|C| + χ²)` with `χ²` from the (correlated-noise-)whitened residuals.
  - **`'fourier'`**: instead of a low-order polynomial, fits a **Fourier-series** rescaling function with a Bayesian smoothness prior (a broken power-law prior spectrum `P(f) = amp² for f<fc, amp²·(f/fc)^-γ for f≥fc` — i.e., low frequencies are free/unconstrained up to `fc`, and higher frequencies are progressively penalized, enforcing smoothness while still allowing broad flux-calibration curvature), solved via `Utils.Series.Constrained_lstsq_fit` (documented above under `Series.py`) which returns the fully marginalized Bayesian log-likelihood.
  - **`'none'`**: no rescaling at all, straight whitened chi-square/log-likelihood on the raw model.
  - Throughout, when `data_cov_hyp` is provided, a **correlated-noise covariance model** is built: `C(λ1,λ2) = h²·exp(-0.5·((λ1-λ2)/l)²) + σ_data²·δ(λ1,λ2)` — a squared-exponential (Gaussian-process-style) kernel with amplitude `h` and length scale `l`, added to the diagonal data-error variance. This models the fact that real spectroscopic noise (from flat-fielding, sky-subtraction residuals, imperfect continuum normalization, etc.) is often correlated between nearby wavelength bins, not independent pixel-to-pixel — ignoring this correlation would make the fit overconfident. The covariance is stored in **banded** form (only the first `max_l` off-diagonals, since the Gaussian kernel decays to negligible values beyond a few correlation lengths) and Cholesky-factorized via `scipy.linalg.cholesky_banded` for efficient repeated solves.

- **`Pretty_print`** — Diagnostic printer, analogous to `Photometry.Pretty_print`.

- **`__Read_atmo` / `__Read_data`** — Parse the per-band-file / per-line data file formats (documented in the docstrings reproduced in the code); supports both FITS and plain-ASCII spectrum files, with automatic byte-order fixing for FITS data (`.byteswap().newbyteorder()`) to handle big/little-endian mismatches between FITS files (traditionally big-endian) and the host machine.

- **`Trim_data(wave_cut)`** — Simple wavelength-range cropping of the loaded data.

**Module-level utility functions:**
- **`Process_flux(flux_obs, flux_obs_err, flux_model, wave_obs, wave_model, z, ...)`** — Rebins a model spectrum onto the observed wavelength grid (optionally after a Doppler shift `z=v/c`) via `Rebin`, then normalizes/compares it to the observed spectrum (delegating to a `Normalize_spectrum` helper — used by the legacy `Fit_flux` code path).
- **`Process_flux1`** — Wraps `Process_flux` inside a `scipy.optimize.fmin` search over the Doppler velocity `z`, i.e. "find the best-fit RV by brute-force chi-square minimization" — an older, simpler alternative to the cross-correlation approach used in `SpecRV.py`.
- **`Doppler_shift(flux, z, z0)`** — A simple bin-shifting Doppler-shift for a spectrum that is sampled on a *log-wavelength* (i.e. linear-in-velocity) grid: shifting by a fractional velocity `z` is then just a fractional-pixel roll of the array (`int(floor(z/z0))` whole bins plus a linear-interpolation fractional part `ws`), which is much cheaper than a full resampling since the log-wavelength grid makes "shift" and "index-roll" equivalent operations.
- **`Mask_build(mask_intervals, x, invert)`** — Converts a list of `[low, high]` wavelength intervals into a boolean mask array over `x`, for excluding (or, if inverted, exclusively including) spectral regions from a fit — e.g. masking out a cosmic ray hit or a telluric absorption band.
- **`Rebin(flux, x, xnew, interpolate)`** — Resamples a spectrum from one wavelength grid to another, either via fast linear interpolation (default, using compiled `Getaxispos_vector`) or via a flux-conserving integration (`Interp_linear_integrate_1D`) when `interpolate=False`.

**Data flow.** Called from `icarus-local`'s `IcarusMCMC.spec_loglike`-style methods. Internally drives `Core.Star.Flux_doppler` (per-surface-element Doppler-shifted flux) and `Atmosphere.AtmoGridSpectro` (the spectroscopic atmosphere-grid interpolator, with its own GPU-acceleration backends), and leans on `Utils.Series` (resampling/fitting), `scipy.linalg`'s banded-Cholesky routines (correlated-noise handling), and the `dust_extinction` package (interstellar reddening).

### `Spectroscopy/Spectroscopy_diffusion.py`, `Spectroscopy_spots.py`, `Spectroscopy_temperature.py`

Exactly the same relationship to `Spectroscopy.py` as the `Photometry_*` variants have to `Photometry.py`: thin subclasses overriding `__init__`/`Make_surface` to build `Core.Star_diffusion`/`Star_spots`/`Star_temperature` instead of a plain `Star`, forwarding the appropriate extra temperature-model parameters. No new physics beyond what's documented for those `Core.Star_*` classes and for the base `Spectroscopy` class above.

### `Spectroscopy/SpecRV.py`

**What it does — plain language.** A more specialized, "lightweight" (per its own docstring) spectroscopy class purpose-built for measuring and fitting **radial-velocity curves and individual spectral line strengths**, rather than full broadband spectral fitting. Supports both simple RV time-series data and full per-phase spectra, computes model spectra the same way `Spectroscopy` does, but adds a substantial cross-correlation and equivalent-width toolkit tailored to specific named absorption lines (Mg b triplet, Hα, Hβ, Hγ — see `EW_BANDPASSES`).

**Module-level constants and helpers:**
- **`EW_BANDPASSES`** — A dictionary of `[low_pseudocontinuum, high_pseudocontinuum, line_bandpass]` wavelength-interval triplets (each a `[start,end]` pair) for four named lines: Mg b (`'MgB'`), Hβ (`'HB'`), Hα (`'HA'`), Hγ (`'Hy'`) — the standard "pseudo-continuum on either side of the line, integrate the dip in between" recipe for measuring equivalent widths.
- **`sin_curve(x,a,b) = a·sin(2πx)+b`** — the RV-curve model function fit throughout this file: a pure sinusoid in orbital phase, amplitude `a` (= `K`) and offset `b` (= systemic velocity `γ`).
- **`wav2rv(wavs, rest_wavelength) = ((wavs/rest_wavelength) − 1)·c`** — converts a (possibly Doppler-shifted) wavelength axis into a radial-velocity axis relative to a rest wavelength, via the non-relativistic Doppler formula.
- **`pseudo_continuum(wavs, dwav, flux, wav_range, take_max)`** — Estimates the "continuum level" near a line either as the mean flux in a nearby wavelength window, or (if `take_max=True`, used for the Mg b line specifically, since that region can have systematically depressed nearby continuum) as the local maximum flux value.
- **`index_EW(wavs, flux, low_continuum, high_continuum, bandpass, take_max)`** — Measures a line's equivalent width: (1) get the pseudo-continuum flux on either side of the line via `pseudo_continuum`, (2) draw a straight line between those two continuum points (`continuum(λ) = gradient·λ + intercept`), (3) integrate the fractional flux deficit relative to that local continuum across the line bandpass: `EW = Σ_bandpass (1 − flux/continuum) · dλ`. This is the textbook equivalent-width definition, just with a *locally linear* (rather than globally fitted) continuum estimate, appropriate when measuring line strength as a function of orbital phase where the true continuum shape could itself vary (e.g. due to gravity darkening across the visible hemisphere).

**Class `SpecRV` methods**, beyond the ones structurally identical to `Spectroscopy.py` (`Make_surface`, `Get_flux`, `Rescale_spectra`, atmosphere/data readers):

- **`gen_vel_grid(mwav, mflux, owav, oflux, odflux, grid_width, vel_res, central_vel)`** — Brute-force chi-square-vs-velocity grid search: Doppler-shifts the model spectrum to a grid of trial velocities spanning `[central_vel − grid_width/2, central_vel + grid_width/2]` at resolution `vel_res`, rescales each to the observed spectrum's continuum via `Rescale_spectra`, and computes `χ²(v) = Σ[(obs−shifted_model)/σ]²` at each trial velocity — the basic ingredient for `model_to_obs_chi2_grid`'s two-stage coarse-then-fine RV search below.

- **`model_to_obs_chi2_grid(line, refwav, models, search_width, norm_chi2)`** — For each model spectrum, runs `gen_vel_grid` twice: first a coarse search over `±search_width` km/s at 500 km/s resolution to find the rough minimum, then a fine search over `±500` km/s around that minimum at 5 km/s resolution. The final velocity and its uncertainty are extracted by fitting a parabola to the fine chi-square grid around the minimum (same "vertex of a fitted parabola" logic as `Utils.Binary.Err_velocity`, but re-derived here inline via the quadratic formula on `q1·x² + q2·x + q3 = 0` where the "+1" in `q3` encodes the standard "χ² increases by 1 at the ±1σ boundary" definition).

- **`cross_correlate_RV(line, ip, systemic_velocity, find_brightest, phase_key, save_name)`** — The main RV-measurement method: measures the *apparent* radial velocity of a spectral line as a function of orbital phase by cross-correlating each phase's model spectrum against a single reference ("template") spectrum, then compares the recovered RV curve to the true underlying `K1·sin(2πφ)+γ` curve. Key physics/steps:
  1. Compute model spectra at every observed phase.
  2. Pick a **template** spectrum: either the phase where the line is strongest (measured via `index_EW`, `find_brightest=True` — the idea being that a stronger, higher-S/N line makes a better cross-correlation template), or a specific phase near `phase_key`.
  3. Cross-correlate (`scipy.signal.correlate`, FFT method) every phase's model against the template, restricting the correlation-peak search to a physically sensible velocity window around the phase's expected RV (`vels[count]·c ± K1`) to avoid the correlation locking onto a spurious sidelobe.
  4. If working with full spectra (rather than pre-extracted RV points), an additional absolute-velocity correction (`model_to_obs_chi2_grid`) is applied, since cross-correlation alone only gives *relative* shifts between model and template, not the model's own absolute velocity zero-point.
  5. Fits a global systemic-velocity offset `γ` between the recovered "observed" RVs and the model's cross-correlation RVs via inverse-variance weighting: `γ = Σ[(obs−model)/σ²] / Σ[1/σ²]` (the maximum-likelihood estimator for a constant offset between two noisy series).
  6. Returns the final chi-square of observed vs. (model+γ) RVs — this is what a fitting/sampling loop in `icarus-local` would use as the RV-curve part of a joint photometric+spectroscopic likelihood.
  7. Optionally produces a multi-panel diagnostic figure (surface-temperature snapshots via `Utils.PlotSpectro.Plot_companion`, the RV curve with model/observed/corrected points, and a residuals panel) — most of the method's line count is this plotting code.

- **`CoL_correction(line, ip, systemic_velocity, nphase, ...)`** and **`get_surface(line, ip, phases, systemic_velocity)`** — These implement and diagnose the **"Center-of-Light" vs. "Center-of-Mass" velocity** effect, a well-known systematic in irradiated-binary spectroscopy: the line-strength-weighted average of the visible surface's individual velocities (the "Center-of-Light," what a real cross-correlation measurement actually recovers) is *not* the same as the true orbital center-of-mass velocity semi-amplitude `K1`, because the line strength is not uniform across the irradiated hemisphere (the strongly-irradiated, hotter day-side often has weaker absorption lines than the cooler night-side, biasing the flux/line-strength-weighted velocity centroid away from the geometric center). `get_surface` computes, for each surface element and each phase, the local Doppler-shifted equivalent width (`index_EW`, evaluated with the local element's own velocity applied to the bandpass edges) and then the flux-weighted average velocity:
  ```
  CoL(φ) = Σ_elements [ v_element(φ) · EW_element(φ) ]  /  Σ_elements [ EW_element(φ) ]
  ```
  restricted to the visible hemisphere (`mu > 0`). `CoL_correction` does the same calculation but across a synthetic RV curve (via cross-correlation of the phase-dependent full-disk spectrum against a template, exactly like `cross_correlate_RV`), reporting the ratio `K_CoL/K_CoM` (peak-to-peak of the recovered curve divided by two, over the input `K1`) — a direct estimate of how much a real cross-correlation RV measurement would be biased relative to the true dynamical `K1` for a given set of irradiation/gravity-darkening parameters.

- **`line_strength_surface`, `paper_surface` (module-level function), `double_surface` (module-level function)** — Visualization-heavy methods/functions producing publication-style figures of the line-strength or CoL/RV-curve structure across the visible stellar surface and orbital cycle (including animated GIF output via a `gif_path` argument in some cases). No new physics beyond what's used in `get_surface`/`cross_correlate_RV` above; they exist to visualize those quantities across many phases/lines at once.

**Data flow.** `SpecRV` is used from `icarus-local` code specifically focused on RV-curve/line-shape analysis (as opposed to the full-spectrum-fitting `Spectroscopy` class), and is the class underlying the `spec_RV_curve`/`specrv_cross_correlate` functionality referenced in `icarus-local/Spectro_Utils.py` and `Spectro_Nested_Base.py`. It depends on `Core.Star.Flux_doppler`/`_Velocity_surface`/`_Mu` for the per-surface-element physics, `Atmosphere.AtmoGridSpectro` for flux interpolation, and `Utils.PlotSpectro` for its diagnostic surface plots.

### `Spectroscopy/SpecRV_diffusion.py`, `SpecRV_spots.py`

Thin subclasses of `SpecRV`, structurally identical in relationship to the `Photometry_diffusion`/`Photometry_spots` pattern: override `__init__`/`Make_surface` to build `Core.Star_diffusion`/`Star_spots` instead of a plain `Star`. No independent physics.

---

## Cross-cutting summary: how a single likelihood evaluation flows through these packages

For a concrete end-to-end picture (tying this document to the `icarus-local` fitting layer documented separately): when a nested-sampling or MCMC loop in `icarus-local/Spectro_Core.py` evaluates `IcarusMCMC.LogLikelihood(x)` for a trial parameter vector `x`:

1. `x` is unpacked into the physical parameter dictionary (`q, porb, incl, k1, omega, filling, tempgrav, temp, dm, av, ...`).
2. For the photometric part: `Photometry.Calc_chi2(par)` (or a `Photometry_*` variant) calls `Make_surface` → `Core.Star*.Make_surface` (builds the tessellated, temperature-mapped surface — documented under `Core`), then `Get_flux` → `star.Flux`/`Mag_flux` per surface element per phase (using `Atmosphere.AtmoGridPhot` to turn temperature+gravity+viewing-angle into a flux — documented under `Atmosphere`), producing a per-band lightcurve, which `Calc_chi2` compares to data using `Utils.Misc.Fit_linear`/`Utils.Flux.*` for the two-stage offset-and-DM/AV fit described above.
3. For the spectroscopic part: `Spectroscopy.Calc_logL` (or `SpecRV.cross_correlate_RV`) similarly drives `Core.Star*.Flux_doppler` and `Atmosphere.AtmoGridSpectro`, then uses `Rescale_spectra`/`Utils.Series.Constrained_lstsq_fit` (continuum normalization with a Bayesian smoothness prior) and the banded-Cholesky correlated-noise machinery to get a whitened log-likelihood.
4. The two (or more) log-likelihood/chi-square contributions are summed by the `icarus-local` layer into a single scalar returned to the sampler.

Every one of the physics building blocks in that chain — Roche geometry, extinction laws, magnitude conversions, spherical harmonics, eclipse projection, Doppler shifting, and the correlated-noise/continuum-rescaling statistics — lives in this `Utils/` package, which is why nearly every file in `Photometry/` and `Spectroscopy/` begins with `from ..Utils.import_modules import *` and `from .. import Utils`.


---


# Part 4: The icarus-local Fitting Pipeline

## Exhaustive Documentation: `icarus-local/` — Custom Fitting Pipeline for Icarus

This document explains, file by file, every script in `icarus-local/` — the custom
layer of code built on top of the vendored `Icarus` package to fit stellar-binary
light curves and spectra (mostly "spider" pulsars: neutron stars irradiating and
evaporating a small companion star) using Bayesian inference.

**How to read this document.** Each file gets three things: (1) what it does in
plain language, (2) the physics/statistics behind it with equations spelled out,
(3) how it plugs into the rest of the pipeline (inputs/outputs/callers/callees).
Files that share an obvious pattern (e.g. the `Make_Photometry_Files_*.py` family)
are grouped so the shared physics is explained once.

---

## Part 1 — Conceptual overview: the Bayesian fitting machinery

Before diving file-by-file, here is the big picture that ties `Spectro_Core.py`,
`Spectro_Nested_Base.py`, `Spectro_Nested_Samplers.py`, and `Spectro_Utils.py`
together, since they form one coherent statistical engine.

### 1.1 The physical model

The system being fit is a binary: a compact object (usually a millisecond pulsar)
and a low-mass companion star that is tidally distorted into a Roche-lobe-filling
(or near-filling) teardrop shape by the pulsar's gravity, and whose day side is
strongly heated by the pulsar's irradiating flux (relativistic particle wind
and/or gamma rays). As the system orbits, we see this asymmetric, distorted,
variably-illuminated star at different orientations, producing:

- **A photometric light curve**: brightness in various filters (e.g. `u,g,r,i,z`)
  as a function of orbital phase — brightest when the irradiated day-side faces us
  (superior conjunction), faintest when the cool night-side faces us.
- **A radial-velocity (RV) curve**: the companion's spectral lines are
  Doppler-shifted sinusoidally with orbital phase, giving the companion's velocity
  semi-amplitude K₂.
- **Time-resolved spectra**: full absorption/emission-line spectra at each orbital
  phase, which can be fit directly (not just reduced to RV points).

All of this synthetic data is generated by the underlying `Icarus` package (this
repository's `icarus/` — see the separate audit of that package) — `icarus-local/`
supplies the **statistical wrapper**: turning "guess some binary parameters" into
"synthetic light curve / spectrum / RV curve" (forward model), comparing it to
real data (likelihood), and searching parameter space efficiently (samplers).

### 1.2 Bayesian posterior

Every fit is, at heart, evaluating

```
P(θ | data) ∝ P(data | θ) · P(θ)
```

i.e. **posterior ∝ likelihood × prior**, or in log form (used everywhere in code
since likelihoods are extremely small numbers):

```
log P(θ | data) = log L(data | θ) + log P(θ) + const.
```

θ is the parameter vector (mass ratio q, orbital inclination i, irradiation
temperature, filling factor, distance, etc. — see `ICARUS_PARS` in
`Spectro_Utils.py`). The "const." (evidence/normalisation Z) is unknown and
irrelevant for standard MCMC, but nested sampling (see §1.4) computes it
explicitly.

### 1.3 Gaussian chi-square likelihoods

For real-valued data with independent Gaussian errors, the likelihood of the data
given a model prediction `m_i` for each measurement `d_i ± σ_i` is:

```
L = ∏_i  (1 / (σ_i √(2π))) exp( -0.5 · ((d_i - m_i)/σ_i)² )

log L = -0.5 Σ_i ((d_i - m_i)/σ_i)² - Σ_i log(σ_i √(2π))
```

Since the second term is a constant that doesn't depend on the parameters
(as long as errors aren't being simultaneously fit), most of this codebase's
log-likelihood functions boil down to:

```
log L = -0.5 · χ²        where χ² = Σ_i ((d_i - m_i)/σ_i)²
```

This exact expression appears, with variations for extra nuisance parameters
(calibration offsets, error rescaling factors), in `phot_loglike`, `spec_loglike`,
and `rv_loglike` in both `Spectro_Core.py` and the legacy `Emcee_Multinest_Utils*`
files. When photometric, spectroscopic, and RV data are combined, the *total*
log-likelihood is (optionally weighted) sum:

```
log L_total = w_phot · log L_phot + w_spec · log L_spec + w_rv · log L_rv
```

with weights `w` either fixed at 1 or exposed as fittable "likeweights"
parameters (see `derive_pars(target='Wphot'/'Wspec'/'Wrv', ...)` in
`Spectro_Utils.py`), which lets you deliberately down-weight one dataset's
influence on the joint fit (useful when one dataset has far more data points
than physical information content, which would otherwise dominate the posterior).

### 1.4 Nested sampling and the Bayesian evidence

`Spectro_Nested_Samplers.py` wraps three nested-sampling packages: `dynesty`,
`pymultinest`, and `ultranest`. Nested sampling is an alternative to standard
MCMC that is particularly good at exploring multi-modal posteriors and,
critically, computes the **Bayesian evidence**:

```
Z = ∫ L(θ) P(θ) dθ
```

Conceptually, nested sampling works by maintaining a set of "live points" spread
throughout the prior volume, iteratively discarding the point with the *lowest*
likelihood and replacing it with a new point drawn from the prior but restricted
to the region with likelihood higher than the one just discarded. Each discarded
point corresponds to a known, shrinking fraction of the remaining prior volume
(the prior volume shrinks by a factor of roughly `exp(-1/N_live)` each iteration,
where `N_live` is the number of live points), so the evidence integral can be
approximated as a sum:

```
Z ≈ Σ_i  L_i · ΔX_i
```

where `ΔX_i` is the (estimated) prior-volume "shell" between iteration `i-1` and
`i`. The nice side effect of this algorithm is that the *final* set of discarded
points, weighted by `L_i · ΔX_i`, forms a set of posterior samples — this is
where `self.samples`, `self.weights` (importance weights ∝ `L_i · ΔX_i`), and
`self.prob` come from in `DynestySampler`/`PymultinestSampler`/`UltraNestSampler`.
The evidence `Z` itself is useful for **Bayesian model comparison**: e.g.
comparing a model with spots vs. one with a smooth temperature profile by
comparing their evidences, `Z_1/Z_2` being the Bayes factor.

### 1.5 The unit-cube prior transform (why `cube_to_pars` / `inv_CDF_prior_transform` exist)

Both `pymultinest` and `dynesty`/`ultranest` (in their standard, most efficient
mode) don't sample directly in physical parameter space with an explicit prior
probability. Instead, they sample uniformly in an N-dimensional **unit hypercube**
`u ∈ [0,1]^N`, and require the user to supply a **prior transform function**
`θ = T(u)` that maps the unit cube into physical parameter space such that, if
`u` is uniform on `[0,1]^N`, then `θ = T(u)` is distributed according to the
desired prior `P(θ)`.

The mathematical trick is the **inverse CDF (quantile function) transform**: if
`F(θ)` is the cumulative distribution function (CDF) of the desired prior, then

```
θ = F⁻¹(u)
```

produces samples distributed as `P(θ) = dF/dθ`, when `u ~ Uniform(0,1)`. This is
exactly what `inv_CDF_prior_transform` in `Spectro_Core.py` implements,
parameter-by-parameter, for each supported prior shape:

- **Uniform prior** between `[a,b]`: `θ = u·(b-a) + a` (the trivial case, `F⁻¹`
  of a uniform distribution is linear).
- **`sine_i` prior** (used for inclination, since for an isotropically-oriented
  population of binaries, `cos(i)` is uniform, not `i` itself — this is the
  standard "isotropic inclination" prior): the CDF of `P(i) ∝ sin(i)` is
  `F(i) = 1 - cos(i)`, so `F⁻¹(u) = arccos(1-u)`. The code computes this on the
  *restricted* range `[i_min, i_max]` by first mapping `u` into `[F(i_min),
  F(i_max)]` linearly, then inverting.
- **`sine_theta` prior**: same idea but for `P(θ) ∝ sin(θ)`/2 (a colatitude-type
  angle, e.g. for a hot spot's position on the stellar surface, where solid-angle
  weighting means the polar angle is not uniform); CDF is `F(θ) = 0.5(1-cos θ)`.
- **`gauss` prior**: a (possibly truncated) normal distribution. Uses
  `scipy.stats.norm.cdf`/`.ppf` (`ppf` = "percent point function" = the inverse
  CDF) directly, renormalising for the truncation range if `limits` are given:
  `θ = Φ⁻¹(u·(Φ(b)-Φ(a)) + Φ(a))` where `Φ` is the standard normal CDF.
- **`flat_gauss` prior**: a custom shape defined in `Spectro_Utils.py` (see
  §2.1 below), inverted via `flat_gauss_inv_CDF`.
- **`msp_prior`** (distance prior): a numerically tabulated Galactic-model
  distance prior (see §2.2, `distance_prior`), inverted via a pre-computed
  spline `self.dist_prior_invCDF`.

`value_to_CDF_prior` does the *forward* transform (physical value → CDF/unit-cube
value) — needed to convert e.g. a best-fit physical value back into unit-cube
coordinates for diagnostic purposes, or to seed samplers.

Parameters flagged `'action': 'derive'` (e.g. `M_psr`, deduced from `q`, `k1`,
`incl` via Kepler's third law) cannot be transformed this way (there is no simple
analytic inverse-CDF for an arbitrary derived quantity), so their priors are
instead evaluated directly as `log P(θ_derived)` and *added* to the log-likelihood
inside `logprior_derivedpars` — mathematically equivalent, just less efficient
for the sampler (see the long comment in `inv_CDF_prior_transform`'s docstring).

---

## Part 2 — File-by-file documentation

### `Spectro_Utils.py` — shared utilities: priors, unit system, physics helper functions

**What it does.** This is the toolbox imported by nearly every other file: unit
definitions for every physical parameter Icarus understands, custom prior shapes,
the master `derive_pars()` dispatcher that computes any "derived" (non-fit)
parameter from the others via physical relations, plotting-colour helpers, MPI
helpers, and a large collection of spectroscopy-analysis functions
(equivalent widths, cross-correlation).

**Physics & Math.**

- **`ICARUS_PARS` / `ICARUS_UNITS` / `DEFAULT_UNITS`**: the canonical 10-parameter
  Icarus binary vector (`q, porb, incl, k1, omega, filling, tempgrav, temp, dm,
  av` — see the top-level CLAUDE.md) plus `astropy.units` for every parameter
  this pipeline can fit or derive (masses, radii, distances, temperatures,
  angles, densities, etc.), so that unit conversions happen automatically and
  safely via `astropy.units.Quantity` arithmetic.

- **`flat_gauss(x, minx, maxx, width)`** — a "flat-topped, Gaussian-tailed"
  probability density: constant inside `[minx, maxx]`, falling off as a Gaussian
  with standard deviation `width` outside that range, and *never exactly zero*
  anywhere (this matters because a hard cutoff to `P=0` makes `log P = -∞`, which
  breaks gradient-based fitters like Minuit that expect a finite, differentiable
  objective). Mathematically:

  ```
  H = φ(0; 0, width)              (height of a N(0,width) pdf at its peak)
  norm = 1 / (1 + H·(maxx-minx))  (renormalising constant so total prob = 1)

  p(x) = norm · ⎧ φ(x; minx, width)   if x < minx
                ⎨ H                    if minx ≤ x ≤ maxx
                ⎩ φ(x; maxx, width)   if x > maxx
  ```
  where `φ(x; μ, σ)` is the standard normal pdf. This is literally "take a flat
  box of height `H` (matched to a Gaussian's peak height so there's no
  discontinuity at the boundary) and glue Gaussian tails onto both ends," then
  renormalise so the whole thing integrates to 1. The "extra volume" added by
  the flat top (`H·(maxx-minx)`, the area of the rectangle) is subtracted out
  via the `norm` factor.

- **`flat_gauss_CDF`** — closed-form CDF of the above, needed for the
  MultiNest-style prior transform (§1.5). Derivation: the CDF of the left
  Gaussian tail contributes `Φ(x; minx, width)` for `x<minx`; inside the flat
  region the CDF grows *linearly* at rate `H` per unit `x`, starting from
  `Φ(minx;minx,width)=0.5`, giving `0.5 + H·(x-minx)`; the right tail picks up
  from `0.5 + H·(maxx-minx)` and adds the right Gaussian's CDF measured from
  `maxx`. All divided by the same `1+H·(maxx-minx)` normalisation.

- **`flat_gauss_inv_CDF`** — the inverse of the above (used directly as the
  MultiNest/dynesty prior-transform branch for `'flat_gauss'`-type priors, see
  §1.5), constructed by literally undoing each of the three CDF branches:
  `norm.ppf` for the tails, and `(p-0.5)/H + minx` for the linear flat-top
  branch (solving the linear CDF segment for `x`).

- **`Galactic_Acceleration(l, b, z, d, F0)`** — computes the *Galactic
  gravitational acceleration correction* to a pulsar's observed spin-down. This
  matters because a pulsar's *observed* period derivative `Ṗ` (or frequency
  derivative `Ḟ`) includes not just the intrinsic spin-down (which encodes the
  pulsar's magnetic-dipole energy loss rate `Ėdot`, used for irradiation-flux
  calculations — see `derive_pars(target='Edot')`) but also a purely kinematic
  contribution from the pulsar's acceleration in the Galactic gravitational
  potential (perpendicular-to-the-disk acceleration `Kz`, and a
  differential-rotation term for the in-plane, "Galactic-plane" component). The
  formula follows the standard Galactic potential model (e.g. Nice & Taylor
  1995, Lazaridis et al. 2009):
  ```
  K_z(z) = (2.27|z| + 3.68(1 - e^(-4.31|z|))) × 10⁻⁹ cm/s²   (z in kpc)
  F1_gal_perp = F0 · K_z·|sin b| / c
  ```
  for the perpendicular (vertical) term, and for the Galactic-plane component
  (using the Sun's Galactocentric radius `R_sun=8.34 kpc` and circular velocity
  `Ω_sun=240 km/s`, and defining `β = (d/R_sun)cos(b) - cos(l)`):
  ```
  F1_gal_par = F0 · (Ω_sun²/(R_sun·c)) · [cos(l) + β/(β² + sin²(l))] · cos(b)
  ```
  The sum `F1_gal_perp + F1_gal_par` is subtracted from the observed `Ḟ`
  in `derive_pars(target='Edot')` before deriving the true spin-down luminosity
  `Ėdot = -4π² × 10⁴⁵ g·cm² · F₀·Ḟ_corrected` (the `10⁴⁵ g·cm²` is the assumed
  neutron-star moment of inertia).

- **`derive_pars(target, psr_ephem, p, star, ndatasets)`** — the single biggest
  "physics dispatcher" function in the whole pipeline: given a `target` string
  naming a parameter (e.g. `'incl'`, `'M_psr'`, `'tirr'`, `'dist'`, `'vsini'`,
  ...) it computes that parameter's value from whichever *other* parameters are
  currently available in dictionary `p`, using the appropriate physical
  relation. This lets the user pick *any* convenient subset of physically
  independent parameters to actually "fit," and derive everything else. Key
  relations implemented (each `elif target == ...` branch):
  - **`incl`** from Kepler's third law applied to the *pulsar's* orbit:
    `sin³i = P_b K₁³(1+1/q)² / (2π G M_psr)` (the "mass function" equation,
    solved for `sin i` given `q`, `k1` and `M_psr`) — or trivially `arcsin(sin i)`
    if `sini` is fit directly.
  - **`k1`** (pulsar's RV semi-amplitude) — either scaled by mass ratio from the
    ephemeris-derived `K1` and `q`, or via the mass-function equation solved for
    `k1` given `M_psr`, `sin i`, `q`, `porb`.
  - **`A1`** (projected semi-major axis in light-seconds) from
    `a₁ = P_b K₁ / (2πq)`.
  - **`M_psr`** (pulsar mass) from the same mass-function equation, solved for
    mass instead: `M_psr = [P_b K₁³/(2πG)] (1+1/q)²/sin³i`.
  - **`q`** (mass ratio) — computed 4 different ways depending on which
    parameters are available, including a full **Newton-Raphson root find**
    (`scipy.optimize.newton`, with analytic first/second derivatives supplied)
    of the cubic `q³ + 2q² + q - C = 0` (arising from solving the mass function
    for `q` when parametrised by `A1`, `M_psr`, `incl` instead of `k1`).
  - **`Edot`** — pulsar spin-down luminosity, including the **Shklovskii
    correction** (an apparent extra `Ḟ` caused purely by the pulsar's transverse
    proper motion `μ` increasing the *observed* orbital period via light-travel
    time — the formula is `Ḟ_Shklovskii = -μ²·d·F₀/c`) and the Galactic
    acceleration correction from `Galactic_Acceleration` above.
  - **`epsilon`** (irradiation efficiency) — from
    `ε = 4π·a²·σ_SB·T_irr⁴ / Ėdot`, i.e. the fraction of the pulsar's spin-down
    power intercepted and re-radiated as the companion's irradiated flux over
    its illuminated hemisphere; `a` is the binary separation
    `a = A1/sin(i) · (1+q)` and `σ_SB` is the Stefan-Boltzmann constant.
  - **`temp`** — assembles the full nested `temp` dictionary Icarus expects
    (base night-side temperature, irradiation temperature, spherical-harmonic
    coefficients `SH00..SH07` for a temperature-map decomposition, discrete hot
    spots, heat-diffusion/convection parameters) from flat fit parameters.
  - **`*_integral`** — analytically integrates a 2D circular Gaussian "hot spot"
    temperature bump (`T⁴ ∝ exp(-0.5(Δθ/ρ)²)`) over the surface of a sphere,
    i.e. computes `∫∫ T⁴·exp(-½(Δθ/ρ)²)·sinθ dθ dφ`, using the **imaginary error
    function** `erfi` (this integral over a sphere with a Gaussian bump doesn't
    have an elementary closed form in real functions alone; it's expressed via
    complex-argument error functions, hence the combination of `erfi` terms with
    imaginary offsets `±iπ`).
  - **`tnight`/`tday`/`tdusk`/`tdawn`** — call `hemispheric_temperature`, which
    rebuilds the Icarus `Star` surface at a given orbital phase/viewing angle and
    reads off `star.Hemispheric_temperature()` — i.e. these "derived" quantities
    require running the actual surface-physics code, not just algebra.
  - **`va_filling`** ("volume-averaged" filling factor) — ratio of the star's
    actual mean radius to its Roche-lobe radius, computed by making the surface
    twice: once at `filling≈1` (defining the Roche lobe radius) and once at the
    fit `filling` value.
  - **`psr_eclipse_width`** — computes the fractional orbital phase during which
    the pulsar is eclipsed by the companion, via the star's `Terminator()`
    outline and `Eclipse.Point_source_eclipse_width`.
  - **`R_c`, `rho`, `logrho`, `vsini`** — companion radius (`Star.Radius()` ×
    separation), mean density (`M_comp / (4/3 π R_c³)`), log-density, and
    projected rotational velocity assuming tidal (co-rotating) spin
    (`vsini = k1(1+1/q)·R_c/a`).
  - **`Wphot`/`Wspec`/`Wrv`/`likeweights`** — the joint-likelihood mixing
    weights mentioned in §1.3, each computed so the three weights sum to 1
    (whichever one isn't explicitly fit is `1 - (sum of the others)`).

- **`get_filter`, `separate_filename`** — string-parsing utilities: strip a
  trailing digit suffix from a band name (so `'g0'` → `('g', 0)`, letting
  multiple *g*-band datasets from different instruments share one filter
  identity for plotting/calibration purposes), and split a file path into
  directory/basename/extension.

- **`Calc2DGMM`, `calc_level`, `plot_GMM_prior`** — machinery to slice a
  fitted N-dimensional Gaussian Mixture Model (from `sklearn.mixture`) down to
  a 2D marginal (any pair of dimensions) for overlaying a prior density on a
  corner-plot panel, and to compute credible-region contour levels from a
  normalised 2D probability grid (by sorting probabilities descending and
  accumulating until the cumulative sum first exceeds
  `1 - exp(-σ²/2)` — the fraction of a 2D Gaussian enclosed within `σ`
  standard deviations, i.e. converts "1σ/2σ/3σ" into the corresponding
  probability-mass fraction for an arbitrary, possibly non-Gaussian, 2D
  density).

- **`sin_curve`, `guass` (sic), `double_peak_gauss`, `wave2rv`,
  `spectral_line_fit`, `spec_line_rv_fit`** — a self-contained radial-velocity
  pipeline for measuring RVs from individual spectral lines by
  Gaussian-profile fitting (`scipy.optimize.curve_fit`) in velocity space
  (converted from wavelength via the non-relativistic Doppler formula
  `v = c(λ_obs/λ_rest - 1)`), then fitting the resulting RV-vs-phase points
  with a sinusoid `RV(φ) = K·sin(2πφ) + γ` to recover the velocity
  semi-amplitude `K` and systemic velocity `γ`. `double_peak_gauss` handles
  blended/asymmetric lines as a sum of two Gaussians offset by a fixed
  `half_offset`.

- **`create_spec_template`** — builds a synthetic time-series of Doppler-shifted
  template spectra from a single high-resolution stellar template spectrum
  (e.g. a library dwarf-star spectrum) and a *given* RV curve, writing out a
  Spectro_Core-compatible spectroscopic data file — used to simulate what a
  future/hypothetical spectroscopic dataset would look like, or to construct
  cross-correlation templates.

- **`is_mpi_master`, `comm_world_size`, `mpi_master_exec`** — thin
  `mpi4py`-based helpers so that expensive I/O (writing output files) only
  happens once, on rank 0, when running a fit in parallel across an MPI
  cluster (used as the `@mpi_master_exec` decorator throughout
  `Spectro_Nested_Base.py` / `Spectro_Nested_Samplers.py`).

- **`profiler_wrapper`** — a `cProfile`-based decorator for performance
  profiling of any wrapped function (dumps a `profile.log` and prints
  cumulative-time-sorted stats); a developer debugging tool, not used in the
  physics.

- **`check_plot_params`, `get_suggested_plotpars`** — given the dictionary of
  fit parameters, auto-suggest a sensible, de-duplicated list of parameters
  worth putting in a corner plot (expanding multi-dataset suffixed parameters
  like `tirr_0`, inserting heat-redistribution/spot parameters near the
  irradiation temperature in the ordering, etc.).

- **`DynestyResults`** (`@dataclass`) — a minimal shim class exposing
  `.samples`/`.weights`/`.logvol` with a dict-like interface, so that
  PyMultiNest's raw output (which lacks `dynesty`'s rich `Results` object) can
  be fed into `dynesty`'s plotting functions (`dyplot.traceplot`,
  `dyplot.cornerplot`) unmodified — see `PymultinestSampler.plot_run`.

- **`wav2rv`, `find_continuum_egde`, `cal_equivalent_width`,
  `specrv_cross_correlate`** — a second radial-velocity toolkit, this one
  based on **cross-correlation** rather than line-profile fitting (more robust
  for lower signal-to-noise or blended features): for each phase's model
  spectrum, find the (band-limited) equivalent width, identify the "brightest"
  (highest-EW) phase as a cross-correlation template, then cross-correlate
  every other phase's model spectrum against that template using FFT-based
  correlation (`scipy.signal.correlate(..., method='fft')`), converting the
  lag-of-peak-correlation into velocity via `dvval` (the per-pixel velocity
  spacing) and reporting the resulting model RV curve and its χ² against
  observed RVs. `cal_equivalent_width` computes the classic
  `EW = ∫(1 - F_line/F_continuum) dλ` with the local continuum level
  determined by linearly interpolating between the mean flux level in the
  `low_continuum`/`high_continuum` sidebands flanking the line.

**Data flow.** Imported by `Spectro_Core.py`, `Spectro_Nested_Base.py`,
`Spectro_Nested_Samplers.py`, and all three `Emcee_Multinest_Utils*.py` files.
It has no dependents outside `icarus-local/` other than the `Icarus` package
itself (for `Icarus.Core.Star`, `Icarus.Utils.Eclipse`/`Series`). It never
calls back into `Spectro_Core.py` (no circular import).

---

### `Spectro_Core.py` — `IcarusMCMC`: the primary fitting object

**What it does.** Defines `IcarusMCMC`, the class that (a) owns one or more
Icarus `Photometry`/`Spectroscopy`/`SpecRV` objects (one per dataset), (b) knows
how to turn a flat parameter vector into physical Icarus inputs, (c) computes the
total log-posterior (`LogLikelihood`), and (d) provides plotting/diagnostic
methods. This is the base class that `IcarusNestedBase` (and hence all three
nested samplers) inherits from — it is *sampler-agnostic*: it doesn't know or
care whether dynesty, pymultinest, or ultranest is calling `LogLikelihood`.

**Physics & Math.**

- **`__init__`** — stores file paths for however many photometric datasets
  (`phot_data_fln`/`phot_atmo_fln`, one atmosphere-grid file per photometric
  dataset, since different instruments/filters need different
  precomputed-flux grids), spectroscopic datasets, and RV data (either as
  "spec_rv" cross-correlation-line datasets, full time-resolved spectra, or
  simple `rv`/`drv`/`rv_times` point measurements). It also loads a Gaussian
  Mixture Model file if `gmm_prior` is given (`pickle.load`) — this is used as
  a data-driven joint prior on a subset of parameters (e.g. a GMM fit to a
  previous run's posterior, used as an informative prior for a follow-up fit).
  `self.separate_datasets` becomes `True` whenever there's more than one
  dataset of any kind, which switches the parameter-naming convention to
  per-dataset suffixes (`q_0`, `q_1`, ... — see `cube_to_pars`).

- **`calc_phot_times`** — reads the actual observation *times* (not just
  phase-folded phases) out of each photometric data file, needed when
  `phot_refold=True` so that the orbital phase can be recomputed from a
  time-dependent ephemeris (`tasc`, `porb`) during the fit, rather than using a
  fixed pre-folded phase — this matters if `tasc`/`porb` themselves are free
  parameters (phase-connection fitting).

- **`param_priors(x, par)`** — evaluates `P(x)` (not log) for a parameter's
  *named* prior shape: `sine_i` (`sin(x)`, unnormalised — see §1.5),
  `sine_theta` (`0.5 sin(x)`), `msp_prior` (interpolated distance-prior spline,
  §2.2 below), `gauss` (`scipy.stats.norm.pdf`), `cosine` (`|sin(x)|` — used
  for e.g. a spot's azimuthal angle where the geometry naturally weights by
  `sin`), `flat_gauss` (§2.1). Used both inside `logprior_derivedpars` (adding
  priors for *derived* parameters not already accounted for by the sampler's
  own prior-transform sampling) and for overlaying prior curves on corner
  plots.

- **`distance_prior(rscale, zscale, vtm, px, dpx, dm_dist)`** — builds a fully
  numerical (tabulated + spline-interpolated) prior on distance `d`, combining
  up to four physically-motivated factors, each evaluated on a `d` grid
  (`np.logspace(-2, 2, 10000) kpc`):
  1. **Galactic stellar-density prior**: `ρ(R,z) ∝ exp(-|z|/z_scale) ·
     Gaussian(R; 0, R_scale)` (an exponential disk in height `z` times a
     Gaussian radial profile — a common simplified Galactic density model for
     millisecond pulsars, since MSPs trace an old, dynamically-relaxed disk
     population), multiplied by the geometric volume factor `d²` (since a fixed
     solid-angle cone of sky subtends more physical volume at larger distance,
     the *number* of possible sources per unit `d` scales as `d²ρ(d)`, exactly
     like the classic "volume ∝ r²dr" prior in cosmological source-count
     statistics).
  2. **Parallax likelihood** (if a Gaia/timing parallax measurement `px ± dpx`
     is available): `N(1/d_to_mas; px, dpx)` — a Gaussian in parallax space,
     evaluated at each trial `d`'s corresponding parallax via
     `d.to(u.mas, equivalencies=u.parallax())` (astropy's small-angle parallax
     conversion `π[mas] = 1/d[kpc]`).
  3. **Transverse-velocity prior** (if proper motion is known): downweights
     distances implying implausibly large transverse velocity
     `v_t = μ·d`, via `exp(-v_t/v_tm)` (an exponential cutoff at the
     characteristic velocity scale `vtm`, default 100 km/s — a soft prior
     against unphysically fast pulsars).
  4. **Dispersion-measure (DM) distance prior** (if a DM-based distance
     estimate `dm_dist`, e.g. from the YMW16 Galactic electron-density model,
     is supplied): modelled as **log-normal** in `d`, since YMW16-type
     DM-distance fractional errors are roughly symmetric in log-space; the
     code sets `s=0.45` from "95% of YMW16 fractional errors are below 0.9" (a
     one-sided 95% bound of a folded/half-normal-like error distribution
     corresponds to about `1.96σ ≈ 0.9`, so `σ≈0.45`), and derives the
     log-normal's `μ, σ` parameters accordingly (`μ = ln(d_dm/√(1+s²))`,
     `σ = √(ln(1+s²))` — the standard moment-matching formulas converting a
     linear-space mean/fractional-scatter into log-normal parameters).

  All active factors are multiplied together, normalised (`prior /= ∫prior dd`
  via `np.trapz`), and both the prior itself and its CDF/inverse-CDF are
  returned as `scipy.interpolate.interp1d` splines (using
  `scipy.integrate.cumulative_trapezoid` for the CDF) — the inverse-CDF spline
  is exactly what §1.5's `inv_CDF_prior_transform` uses for the `'msp_prior'`
  branch on the `dist` parameter.

- **`update_PSR_ephem`** — stores pulsar-timing ephemeris values (from e.g. a
  `TEMPO`/`TEMPO2`/`PINT` timing solution) as `astropy.units.Quantity` objects,
  and immediately derives `K1` (the "pulsar radial-velocity constant"
  `K1 = 2π·A1/P_b`, i.e. what the pulsar's own RV semi-amplitude *would be* if
  `q=1`; actual `k1 = K1·q`) and `Edot` (uncorrected, pre-Galactic-acceleration
  spin-down luminosity, `4π²×10⁴⁵ g cm² F₀|Ḟ|`) as soon as enough of `A1, PB,
  F0, F1` are provided.

- **`_prepare_params`** — a large bookkeeping pass over the user-supplied
  `self.params` dictionary: sorts parameters into `fitpars`/`derivedpars`/
  `fixedpars` by their `'action'` key, infers missing `'units'` entries from
  `DEFAULT_UNITS`, converts `'value'`/`'limits'`/`'step'` into proper
  `astropy.units.Quantity` in the right units, identifies which *derived*
  parameters need an explicit prior contribution (`priorpars`), and — if a
  `dist` parameter uses the Galactic `msp_prior` — pre-computes the
  `distance_prior` splines described above. Sets `self.ndim` = number of
  free-fit parameters (the dimensionality the sampler actually explores).

- **`_prepare_Icarus`** — instantiates the actual Icarus model objects, one
  per dataset, choosing the *physics variant class* by inspecting which
  parameters are present: `Photometry_diffusion`/`Spectroscopy_diffusion` if
  heat-redistribution parameters (`tkappa`, `conv_amp`) are being fit,
  `Photometry_spots`/`Spectroscopy_spots` if discrete hot-spot parameters
  (`spot1_rad`) are present, `Photometry_temperature` if spherical-harmonic
  temperature-map parameters (`SH00`) are present, else the plain
  `Photometry`/`Spectroscopy` class. All datasets after the first share the
  *same* underlying `Star` surface object (`self.Phot[o].star =
  self.Phot[0].star`) since it's physically the same star — only the
  atmosphere-grid/filter differs between datasets.

- **`value_to_CDF_prior` / `inv_CDF_prior_transform`** — the forward/inverse
  prior-transform pair described in full in §1.5.

- **`get_dataset_star`, `isinlimits`** — small helpers: locate which internal
  `Star` object corresponds to dataset index `o` (needed because
  photometry/RV/spectroscopy datasets are stored in separate lists but share
  physical `Star` objects), and check a proposed parameter value against its
  configured hard `limits` (printing a diagnostic and returning `False`, which
  callers turn into `logL = -1e90`, i.e. an effectively-zero-probability
  rejection, rather than `-inf`, to avoid numerical issues in some samplers).

- **`cube_to_pars(x, return_ds_params=False)`** — converts a flat numeric
  vector `x` (physical-space, already post-prior-transform — despite the name
  echoing "cube," this function does *not* do the unit-cube transform itself;
  that's `inv_CDF_prior_transform`'s job) into a full physical parameter
  dictionary `p`, handling: fixed parameters (copied straight from config),
  fit parameters (unit-converted from `x`, limit-checked), and derived
  parameters (computed via `derive_pars`, propagated in dependency order since
  `self.derivedpars` is expected to already be topologically sorted by the
  user when they build the `params` config). For multi-dataset fits, it
  additionally builds `po[o]`, one parameter dictionary *per dataset*, handling
  the `_0`/`_1`/... suffix convention and "fall back to dataset 0's value if
  dataset `o` doesn't override this parameter" logic.

- **`logprior_derivedpars`** — sums `log P(θ)` over every *derived* parameter
  that has an explicit prior configured (fit parameters already have their
  prior baked into the unit-cube transform, so adding it again here would
  double-count it — the docstring explicitly warns about this).

- **`get_icarus_params(p, o)`** — extracts just the 10 canonical `ICARUS_PARS`
  from the (possibly much larger, dataset-specific) parameter dictionary `p`,
  in plain (unit-stripped) values, ready to hand to
  `Icarus.Photometry.*.Get_flux`/`Make_surface`.

- **`curve_fit_rv_loglike`** — an alternative RV likelihood path (used only
  when a full spectroscopic dataset exists but *not* a dedicated RV-line
  dataset): synthesises a model spectrum, rescales it to match observed flux
  via `Spec.Rescale_spectra` (a polynomial continuum fit + linear least
  squares — implemented in `Icarus.Spectroscopy`, not here), and computes a
  chi-squared RV fit via `spec_line_rv_fit` (§ above, Gaussian line-profile
  fitting) between the resulting spectrum and the observed RV curve.

- **`spec_rv_loglike`** — computes, for each dedicated `SpecRV` dataset and
  each stored absorption-line, `-0.5 × χ²` from `SpecRV.cross_correlate_RV`
  (defined in the vendored `Icarus.Spectroscopy.SpecRV` — the
  cross-correlation-based RV extraction), summed over lines and datasets.

- **`rv_loglike(p)`** — the "simple" RV likelihood: if no full-spectrum RV
  data exists, computes the model radial velocity purely from **effective
  velocity** `K_eff` (the intensity-weighted mean line-of-sight velocity of the
  visible, temperature/limb-darkening-weighted stellar disk, computed by
  `Star.Keff(phase, atmo_grid)` — this correctly accounts for "K1
  effective-velocity anomalies" caused by irradiation making one side of the
  star much brighter than the other, so the *emission-weighted* RV amplitude
  differs from the naive centre-of-mass RV amplitude), and forms
  `χ² = Σ((RV_obs - (K_eff + γ))/σ_RV)²`, with an important **temperature
  sanity check** (`teff < 1000 K` or NaN/inf anywhere on the surface → reject
  with `-1e90`) guarding against unphysical Icarus surface solutions (e.g.
  runaway heat-redistribution solutions) silently corrupting the fit.

- **`phot_loglike(p, full_output=False)`** — the most elaborate likelihood
  function in the codebase. For each photometric dataset, computes the model
  flux via `Icarus.Photometry.Get_flux`, then — because different
  instruments/nights often have their own uncalibrated zero-point offset and
  potentially over/under-estimated error bars — performs a **nested
  iterative maximisation** *inside* the likelihood evaluation, for each unique
  photometric band across all datasets:
  1. Given current guesses for the per-dataset band offset `a_j` (a
     multiplicative flux calibration factor) and error-rescaling factor
     `err_fac_j`, compute `χ²_j` for that dataset/band.
  2. Analytically/numerically re-solve for the best-fit `a_j` by Newton's
     method on the derivative of a *penalised* chi-square (the penalty being a
     Gaussian prior on the *magnitude* offset `M_j = -2.5 log₁₀(a_j)` centred
     on a "relative calibration" scatter `relative_calib` and an
     "overall calibration" scatter tying the group mean `M_0` back to zero) —
     this is a hierarchical/empirical-Bayes calibration model: individual
     datasets are allowed their own offset, but those offsets are themselves
     regularised toward a common value with a Gaussian prior, so that with few
     data points per band the offsets don't run away to unphysical values.
  3. If `phot_rescale_errors=True`, re-estimate the error-rescaling factor as
     `err_fac_j = √(χ²_j / n)` — i.e. force the reduced chi-square of each
     band/dataset combination toward 1, then account for this rescaling in the
     log-likelihood via the correct Gaussian normalisation-with-unknown-scale
     term `logL += -n·log(√(χ²_j/n)) - n/2` (this is the *marginal* likelihood
     of a Gaussian with an analytically profiled-out unknown variance scale —
     equivalent to a Student-t-like correction, not simply `-0.5χ²`, because
     the error bars themselves are being fit).
  4. Iterate 1–3 until the total `logL` converges (`ΔlogL < 0.001`).

  This lets you fit heterogeneous multi-instrument, multi-night photometry
  without having to hand-tune per-night zero points beforehand.

- **`spec_loglike`** — delegates the actual chi-square/rescaling computation
  to `Icarus.Spectroscopy.Spectroscopy.Calc_logL` (in the vendored package),
  but assembles this pipeline's specific set of "hyperparameters"
  (`data_cov_h/l` — off-diagonal data-covariance nuisance parameters modelling
  correlated noise between adjacent spectral pixels; `rescale_*` — a
  systematics-rescaling model for the spectral continuum) and optional
  absorption/emission "extra line" parameter sets (arbitrary Gaussian
  absorption/emission features superimposed on the model spectrum, e.g. to
  model interstellar absorption or emission contamination not captured by the
  atmosphere grid) from the flat parameter dictionary into the array shapes
  `Calc_logL` expects.

- **`LogLikelihood(x)`** — the single function that dynesty/pymultinest/
  ultranest actually call every sampling iteration. Lazily initialises the
  Icarus model objects on first call (important for multiprocessing: each
  worker process needs its own compiled Icarus objects, which can't be
  pickled/shared across processes, hence "initiate ... within each process").
  Converts `x → p` via `cube_to_pars`, evaluates `logprior_derivedpars`, then
  RV/photometric/spectroscopic log-likelihoods (short-circuiting to `-1e90` on
  any failure/invalid value), combines them (optionally via the
  `Wphot/Wspec/Wrv` mixing weights), adds in an optional GMM-prior score
  (`self.gmm_prior.score(...)`, i.e. `log P_GMM(θ_subset)` from a fitted
  sklearn Gaussian Mixture used as an informative joint prior — see
  `Calc2DGMM` in `Spectro_Utils.py`), and prints a verbose per-evaluation log
  line (useful for watching a long-running fit's progress in real time, though
  it makes the log files enormous).

- **`plot_model`, `cal_quantiles`, `cal_derived_samples`,
  `get_derived_samples`, `plot_MCMC`** — post-processing/visualisation: draw
  data + best-fit model light curves (with the same iterative
  calibration-offset logic as `phot_loglike`, since the plotted model needs
  the same per-band offsets as the likelihood used), draw the companion's
  temperature map at several phases via `Plot_star_surface.Plot_companion`,
  plot chi-square residuals per band, compute posterior quantiles
  (`corner.quantile`, typically 95% credible intervals), and produce full
  corner plots (via the `corner` package) with prior curves overlaid using
  `param_priors`.

**Data flow.** `IcarusMCMC` is instantiated directly (rarely) or, more
commonly, subclassed by `IcarusNestedBase` in `Spectro_Nested_Base.py`. It
imports `Icarus`, `Icarus.Utils.Flux`, `Plot_star_surface.Plot_companion`, and
essentially everything public from `Spectro_Utils.py`. `LogLikelihood` and
`inv_CDF_prior_transform` are the two entry points that get handed directly to
the external sampler libraries as callback functions.

---

### `Spectro_Nested_Base.py` — `IcarusNestedBase`: shared nested-sampling scaffolding

**What it does.** Subclasses `IcarusMCMC`, adding everything that's common to
*all three* nested samplers but not part of the "pure Bayesian model" itself:
output-directory management, settings persistence (so a run can be resumed or
re-loaded later without re-specifying every argument), MPI-aware printing, and
a large, shared plotting/derived-parameter-calculation layer that goes beyond
what `Spectro_Core.py` provides (in particular, out-of-core / cached derived
parameter computation for potentially millions of posterior samples).

**Physics & Math.** Mostly inherited from `IcarusMCMC` (§ above); this file's
own novel content is statistical bookkeeping rather than new physics:

- **`LOWER_PERCENTILES`/`UPPER_PERCENTILES`** — precomputed 1σ/2σ/3σ one-sided
  Gaussian percentiles (`0.1587, 0.0228, 0.00135` and their complements) used
  to report asymmetric credible intervals at three confidence levels
  simultaneously for every derived parameter.
- **`get_reproducible_attr`** — packages every constructor argument and
  derived/processed attribute needed to exactly reconstruct an `IcarusMCMC`
  object later (used by `save_settings`/`load_settings`/`read` in the
  subclasses) — this is what makes `IcarusNestedSamplers.read(output_file)`
  possible months after a fit finished.
- **`cal_derived_samples`** (overriding the simpler one in `Spectro_Core.py`)
  — computes derived-parameter posterior samples for potentially very large
  sample sets (dynesty/pymultinest can produce 10⁵–10⁶ samples), with a
  **disk-cache mechanism** (`*_derived_params.npz`) so that expensive derived
  parameters (especially the ones requiring rebuilding the Icarus surface once
  per sample, like `tday`/`R_c`/`psr_eclipse_width` — flagged in
  `USED_STAR_PARAMS`/`RC_DEPENDENT_PARAMS`) are only computed once and reused
  across repeated plotting calls. Computes quantile-based posterior summaries
  (median plus lower/upper 1σ/2σ/3σ uncertainties) for every derived quantity,
  weighted by the nested-sampler's importance `weights`.
- **`derive_params_with_star` / `calc_star_params`** — the "physics that needs
  a live `Star` object" branch of derived-parameter calculation: for each
  posterior sample, rebuild the Icarus surface at the sampled parameters and
  read off `Hemispheric_temperature` at four canonical phases (`tday` at
  phase 0.5, `tnight` at 0, `tdusk`/`tdawn` at 0.25/0.75 — i.e. the four
  "cardinal" viewing geometries: sub-pulsar point substellar heating maximum,
  anti-pulsar point, and the two quadrature points), the companion radius
  `R_c`, the Roche-lobe "volume-averaged" filling factor `va_filling`, and the
  eclipse width via `Star.Terminator()` + `Eclipse.Point_source_eclipse_width`
  — all identical physics to `derive_pars` in `Spectro_Utils.py`, just
  batched efficiently over an entire posterior sample array instead of one
  parameter set at a time.
- **`plot_likelihoods`** — a diagnostic corner plot overlaying three
  differently-coloured point clouds on the same axes: the full posterior
  (black), reweighted by *only* the photometric likelihood (blue), and
  reweighted by *only* the RV likelihood (red) — this visually shows whether
  the photometric and RV data are pulling the fit toward consistent or
  conflicting regions of parameter space (a classic tension diagnostic).
- **`_plot_run_dyplot`** — wraps `dynesty.plotting`'s `runplot` (evidence/
  likelihood/live-point-count vs. iteration — the standard nested-sampling
  run diagnostic), `traceplot` (parameter values vs. iteration, coloured by
  the whole run's progress — checks for convergence and multi-modality), and
  `cornerplot`/`cornerpoints`.

**Data flow.** `run()`, `save_settings()`, `load_sampler()`, `plot_run()` are
all declared here as `NotImplementedError` stubs that the three concrete
sampler subclasses in `Spectro_Nested_Samplers.py` must implement — this is
the (implicit, Python-duck-typed) abstract-base-class pattern used throughout
this codebase in lieu of `abc.ABC`.

---

### `Spectro_Nested_Samplers.py` — the three concrete sampler backends

**What it does.** Defines `IcarusNestedSamplers` (a factory/dispatcher, *not*
a real class hierarchy member — its `__new__` returns an instance of one of
the other three classes based on a `sampler=` keyword, a "class acting as a
function" pattern) plus the three real implementations:
`PymultinestSampler`, `DynestySampler`, `UltraNestSampler`, each wrapping one
external nested-sampling library.

**Physics & Math.** No new physics beyond §1.4 (nested sampling / evidence);
this file is glue code translating between this codebase's parameter/likelihood
conventions and each library's specific API:

- **`PymultinestSampler`** wraps `pymultinest.Solver`; `LogLikelihood` and
  the *prior* are supplied implicitly by inheriting from `Solver` (PyMultiNest
  expects subclasses to define methods literally named `LogLikelihood` and
  `Prior` — hence the `Prior = inv_CDF_prior_transform` class-attribute alias
  seen in `Spectro_Core.py`). After a run, `load_sampler` reads MultiNest's
  binary output via `pymultinest.Analyzer`, computes the posterior probability
  from `like = exp(-0.5·(Δχ² from min))` (an unnormalised, but likelihood-ratio
  correct, posterior weight) multiplied by the priors of any parameters using
  a non-uniform prior shape that MultiNest itself doesn't natively weight for
  plotting (a subtlety: MultiNest samples in the transformed unit-cube prior
  space, so its own internal weighting already accounts for the prior — this
  re-multiplication is specifically to get *display* weights matching
  `dynesty`'s convention for the shared plotting code).
- **`DynestySampler`** wraps `dynesty.DynamicNestedSampler` /
  `dynesty.NestedSampler` (static vs. dynamic — dynamic nested sampling
  adaptively allocates more live points to the regions/likelihood-ranges
  that most reduce the *posterior* uncertainty, as opposed to static nested
  sampling's fixed live-point count throughout — see Higson et al. 2019),
  supports checkpoint/restore for interrupted long runs, and can run in a
  multiprocessing pool (`dynesty.pool.Pool`) for parallel likelihood
  evaluation across CPU cores.
- **`UltraNestSampler`** wraps `ultranest.ReactiveNestedSampler` (which
  automatically determines the number of live points needed for a target
  evidence-uncertainty tolerance, "reactive" in the sense of adjusting its
  point count on the fly), with an optional slice-sampling step method
  (`SliceSampler` — a more efficient sampling proposal for high-dimensional
  or strongly-correlated posteriors, since naive rejection sampling within
  the likelihood-constrained prior region becomes exponentially inefficient
  as dimensionality grows).
- **`get_file_prefix` / `simple_read` / `read_old_pymulnest_dir`** — pure
  file-system archaeology: guess which sampler produced a given output
  directory by checking for characteristic output-file suffixes (e.g.
  PyMultiNest's `_ev.dat`, dynesty's `_checkpoint.pkl`, UltraNest's `.hdf5`),
  and migrate old-format settings files into the current schema.

**Data flow.** `IcarusNestedSamplers(sampler='dynesty', ...)` (or
`'pymultinest'`/`'ultranest'`) is the typical user-facing entry point,
dispatching to the corresponding concrete class. Each class's `.run()` sets up
that library's specific keyword arguments, then calls the library's
`run_nested()`/MultiNest `Solver.__init__` (which runs immediately)/UltraNest
`.run()`; each library repeatedly calls back into `self.LogLikelihood` (from
`Spectro_Core.py`) and `self.inv_CDF_prior_transform` (or the `Prior` alias)
during the run.

---

### `MCMC.py` — legacy low-level Metropolis–Hastings / affine-invariant MCMC (no Icarus dependency)

**What it does.** A **generic, physics-agnostic** MCMC toolkit (predates the
nested-sampling approach entirely, written 2011): given *any* likelihood
function, runs either single-chain Metropolis-Hastings or a multi-walker
affine-invariant ensemble sampler (the same algorithm `emcee` implements) to
generate posterior samples. It knows nothing about Icarus, binaries, or
stellar physics — it's pure MCMC machinery, historically applied to Icarus fits
via a user-supplied `lhd_func` closure (see the `Emcee_Multinest_Utils*.py`
files below, which supply that closure).

**Physics & Math.**

- **`Mh_mcmc`** — classic single-point **Metropolis–Hastings** with a
  symmetric multivariate-normal proposal `q(y|x) = N(x, Σ)` (so the
  Metropolis-Hastings correction ratio simplifies to the plain Metropolis
  acceptance ratio, since `q(y|x)=q(x|y)` for a symmetric proposal):
  ```
  accept with probability  min(1, exp(-β·(P(y) - P(x))/2))
  ```
  where `P = -2 ln(likelihood·prior)` (note the *deviance*-style `-2 log`
  convention, matching the classic chi-square convention rather than the
  `+log` convention used in `Spectro_Core.py` — a purely historical
  difference in sign/scale convention that a reader should not confuse with a
  different algorithm). `beta` is an inverse-temperature parameter enabling
  simulated-annealing-style flattened/sharpened target distributions (`β<1`
  flattens the posterior, useful for improving mixing in early
  burn-in/exploration; `β=1` recovers the true posterior). Supports **Gibbs
  sampling** (stepping one parameter at a time, `ind=` argument) as well as
  full joint proposals.
- **`Stretch_mcmc` / `Stretch_mcmc_multi` / `Stretch_mcmc_multi_disk`** —
  implement the **Goodman & Weare (2010) affine-invariant ensemble sampler**
  (the algorithm underlying `emcee`): maintain an ensemble of `L` "walkers";
  to update walker `X_j`, pick a different walker `X_k` at random from the
  ensemble and propose
  ```
  Y = X_j + Z·(X_k - X_j)
  ```
  with the stretch factor `Z` drawn from `g(Z) ∝ 1/√Z` for `Z ∈ [1/a, a]` (and
  zero outside), where `a` (`self.scale`) is a tunable "stretch scale"
  parameter. This proposal is *affine-invariant*: it performs equally well on
  posteriors with arbitrarily stretched/rotated/correlated parameter
  covariance without needing to tune a per-parameter step-size covariance
  matrix (unlike `Mh_mcmc`'s fixed `cov`), which is why it historically
  displaced simple Metropolis-Hastings for many-parameter astrophysical fits.
  The acceptance probability for the stretch move includes an extra
  `Z^(n-1)` Jacobian factor (`n` = number of parameters being updated) beyond
  the usual likelihood ratio, correcting for the non-uniform density induced
  by the `Y=X_j+Z(X_k-X_j)` change of variables — `Stretch_mcmc_multi` further
  supports parallelising the per-walker likelihood evaluations across
  `ncpu` worker processes.
- **`Reconnect_mh_mcmc` / `Reconnect_stretch_mcmc`** — re-open a previously
  written MCMC output file and resume iterating from its last recorded state
  (reading the last `niter` rows to reconstruct the walker ensemble).
- **`Scaling_proposal(current_rate, target_rate)`** — implements *adaptive
  proposal scaling*: nudges the proposal's step-size/stretch-scale up or down
  based on whether the empirical acceptance rate is above or below a target
  (commonly ~0.234 for high-dimensional Metropolis, or ~0.5 for stretch-move —
  the classic "optimal acceptance rate" results from MCMC theory), by scaling
  proportionally to `current_rate/target_rate`.

**Data flow.** Not imported by any currently-live file in this pipeline
(confirmed by repo-wide search — see the dead-code audit report); it is
retained as documented "legacy" infrastructure (per CLAUDE.md) that the
`Emcee_Multinest_Utils*.py` scripts historically built on, prior to those
scripts switching to the (also-legacy, but Icarus-aware) `emcee`-based
approach and eventually to the modern `dynesty`-based `Spectro_Core.py` stack.

---

### `MCMC_utils.py` — legacy MCMC diagnostics (currently **unimportable under Python 3**)

**What it does — and why it can't run.** This file cannot even be parsed by
a Python 3 interpreter: it contains Python-2-only syntax at two points —
line 112, `raise ImportError, 'SciPy must be installed...'` (Python 2's
comma-based raise syntax, replaced by `raise ImportError(...)` in Python 3),
and line 381, a bare `print "..."` statement (Python 2's print-statement,
replaced by the `print(...)` function in Python 3). Nothing in the repository
imports this module, so this breakage has zero practical impact on any
current fit — but the *content*, read as plain text, documents a set of
classic Bayesian/frequentist MCMC diagnostics that were evidently used
alongside `MCMC.py` in the pre-`emcee`, pre-`dynesty` era of this project.

**Physics & Math (as documented in the source, despite being unrunnable).**

- **`AIC(lnlhd, k)`** — Akaike Information Criterion,
  `AIC = 2k - 2 ln(L_max)`, a frequentist model-selection score trading off
  goodness-of-fit against model complexity `k` (number of free parameters);
  lower AIC is preferred, with differences of >10 considered "very strong"
  evidence against the higher-AIC model (per the docstring's cited rule of
  thumb).
- **`AICc`** — the finite-sample-size-corrected AIC,
  `AICc = AIC + 2k(k+1)/(n-k-1)`, which more strongly penalises extra
  parameters when the sample size `n` is not much larger than `k` (AIC
  itself is only asymptotically valid as `n → ∞`).
- **`BIC`** — Bayesian/Schwarz Information Criterion,
  `BIC = k·ln(n) - 2 ln(L_max)`; unlike AIC, its complexity penalty grows
  with sample size, making it asymptotically consistent (picks the true
  model with probability → 1 as `n → ∞` if the true model is among those
  compared) but more conservative (favours simpler models) than AIC for
  large `n`.
- **`Autocorr`/`Autocorrs`** — the sample lag-`k` autocorrelation of an MCMC
  chain, `ρ(k) = ⟨(x_i - μ)(x_{i+k} - μ)⟩ / Var(x)` — the basic diagnostic
  for how many steps are needed between "independent" samples.
- **`Batch_means`** — implements the batch-means method (Flegal, Haran &
  Jones 2007) for estimating a frequentist confidence interval on the Monte
  Carlo standard error of a chain average `E[f(x)]`: split the (post-burn-in)
  chain of length `n` into `a = n/b` batches of length `b = n^θ` (θ=0.5 by
  default — the theoretically justified batch-size scaling), compute the
  batch means `Y_i`, estimate the variance of the overall mean from the
  *between-batch* variance of `Y_i` (`σ² = b/(a-1) Σ(Y_i - mean)²` — using
  batch-to-batch variance rather than naive sample variance correctly accounts
  for within-chain autocorrelation), and report a Student-t confidence
  interval half-width `t_{q,a-1}·σ/√n`.
- **`Gelman_Rubin(chains)`** — the classic **R-hat** multi-chain convergence
  diagnostic (Gelman & Rubin 1992): compares the *between-chain* variance of
  chain means to the *within-chain* variance; `R-hat ≈ 1` indicates the
  chains have converged to (and are indistinguishable samples of) the same
  target distribution, while `R-hat ≫ 1` indicates the chains are still
  exploring different regions (non-convergence, or a genuinely multi-modal
  posterior that individual chains haven't fully explored).
- **`Geweke`/`Geweke_old`** — the Geweke (1992) single-chain convergence
  diagnostic: compares the mean of an early segment of the chain (default:
  first 10%) to the mean of a late segment (default: last 50%) via a
  z-score-like statistic, computed at several points along the chain
  (`intervals=20`); a converged chain should show this z-score fluctuating
  near zero with no trend, since early and late segments should be sampling
  the same stationary distribution.
- **`Quantiles`, `Confidence_interval`** — straightforward percentile-based
  posterior summaries.
- **`Kde2d`, `Plot2d_hexbin`, `Plot2d_hist`, `Plot2d_kde`** — 2D posterior
  visualisation helpers (kernel density estimation, hexbin density plots,
  simple 2D histograms) — precursors to the modern `corner`-package-based
  plotting used throughout `Spectro_Core.py`/`Spectro_Nested_Base.py`.
- **`Thin_and_burn`, `Read_data`** — chain post-processing: discard a
  burn-in period and "thin" the chain (keep every `n`-th sample) to reduce
  storage and mitigate autocorrelation before further analysis.

**Data flow.** None — unimportable, unreferenced. Documented here purely
per the task's request to explain what the (non-functional) code was meant
to do.

---

### `Emcee_Multinest_Utils.py`, `Emcee_Multinest_Utils2.py`, `Emcee_Multinest_Utils_Spectro.py` — the legacy `emcee`/PyMultiNest fitting family

**What they do.** Three successive, **independently evolved** (not simple
copy/paste duplicates of each other — confirmed by symbol-set comparison in
the earlier dead-code audit) implementations of essentially the same idea as
`Spectro_Core.py`, but built around `emcee`'s ensemble sampler and/or
PyMultiNest directly, predating the unified `dynesty`-based `IcarusMCMC`
class. Each defines its own `class IcarusMCMC` (a naming collision that is
harmless in practice since none of the three modules is ever imported
alongside another — they are used as standalone, mutually-exclusive
scripts/notebooks). `Emcee_Multinest_Utils2.py` adds real additional
capability over `Utils.py` (a fully-worked-out **generalised least-squares /
GLS "systematics" solver** for photometric datasets, see below);
`Emcee_Multinest_Utils_Spectro.py` further adds full spectroscopic-fitting
support and a Gaussian-Mixture-Model-based joint prior, making it the most
feature-complete of the three legacy variants (and closest in spirit to the
modern `Spectro_Core.py`, which superseded all three).

**Physics & Math.** The core Bayesian machinery — `cube_to_pars`,
`value_to_CDF_prior`/`inv_CDF_prior_transform`, `LogLikelihood`,
`rv_loglike`, `phot_loglike`, `param_priors`, `derive_pars` calls, `flat_gauss`
priors, autocorrelation-based MCMC convergence diagnostics (`_auto_window`,
`acor` — using emcee's own `emcee.autocorr.function` to estimate the
normalised autocorrelation function `ρ(t)`, then the integrated
autocorrelation time via Sokal's automated-windowing method:
```
τ(M) = 2·Σ_{t=0}^{M} ρ(t) - 1
```
truncated at the smallest window `M` satisfying `M < c·τ(M)` for a constant
`c` (here `c=10`) — this is the standard trick for taming the otherwise
very noisy full-chain-length autocorrelation sum, exactly matching emcee's
own recommended `integrated_time` procedure) — are essentially the same
statistical content as `Spectro_Core.py`, described in full above, just
written directly for the `emcee`/PyMultiNest APIs instead of dynesty's. Two
functions specific to `Emcee_Multinest_Utils2.py` add genuinely new math not
present in `Spectro_Core.py`:
- **`get_matrices`, `penalised_chi2`, `solve_normal_equations`,
  `line_search`, `check_linearity`, `solve_lstsq`** — implement a
  **linearised, iteratively-reweighted least-squares "systematics" model**:
  rather than treating photometric calibration offsets as simple scalar
  per-band nuisance parameters (as `Spectro_Core.py`'s `phot_loglike` does),
  this variant fits a *linear basis of systematic trends* (e.g. polynomial or
  spline detrending functions) simultaneously with the physical model, via
  the classic **generalised least-squares normal equations**
  `(XᵀC⁻¹X + G⁻¹β)·b = XᵀC⁻¹y` (where `X` is the design matrix of systematic
  basis functions, `C` the data covariance, and `G⁻¹β` a Tikhonov/ridge-style
  regularisation term with regularisation strength `β` that shrinks the
  systematics coefficients toward zero — preventing the flexible systematics
  model from simply overfitting the astrophysical signal itself), with a
  **line search** over the regularisation strength `β` (`line_search`) to
  find the value that best balances fitting real systematics against
  absorbing genuine astrophysical signal (checked via `check_linearity`,
  which tests whether the systematics-corrected residuals are still
  consistent with the assumed linear model).
- **`surftemp_log_evidence`, `surface_element_lightcurves`** — an alternative
  spherical-harmonic-temperature-map likelihood path that evaluates the
  evidence/likelihood contribution surface-element by surface-element rather
  than only at the level of the total integrated flux — a more detailed (and
  more expensive) way of constraining the *spatial* temperature distribution
  directly from resolved light-curve morphology, beyond what a low-order
  spherical harmonic fit alone would capture.
- **`_GMM_wrapper` and `gmm_prior`** (`Emcee_Multinest_Utils_Spectro.py`) —
  the same Gaussian-Mixture-Model informative-prior mechanism later adopted
  by `Spectro_Core.py`.

**Data flow.** Each file is self-contained and standalone (imports `Icarus`
and `Spectro_Utils` directly, defines its own complete `IcarusMCMC`
implementing both the emcee-style multi-walker sampling loop and,
optionally, a PyMultiNest-compatible `Prior`/`LogLikelihood` pair). None of
the three imports or is imported by `Spectro_Core.py`/`Spectro_Nested_*.py` —
they are historical, parallel implementations, kept per CLAUDE.md as
intentional reference/legacy code rather than being merged or deleted.

---

### `icarus_model.py` — signal-to-noise simulation and standalone light-curve plotting CLI

**What it does.** A command-line script (`optparse`-based) that builds a
single Icarus `Photometry`/`Photometry_temperature` object directly from
user-specified orbital parameters (not fit to any data — purely a forward
simulation/visualisation tool), plots the resulting theoretical light curve
and companion-surface temperature map, and optionally simulates what
*observed* photometry would look like for a given telescope/instrument
combination by adding realistic photon-counting noise.

**Physics & Math.**

- **`simulate(phases, model, band, inst, texp, period)`** — given a
  theoretical magnitude light curve, resamples it at the actual exposure
  cadence (`nexp = floor(period/texp)` exposures per orbit), converts
  magnitude to flux (`flux = 10^(-0.4·mag) × 3631×10⁻²³` — the AB-magnitude
  flux-density zero point, in erg/s/cm²/Hz), computes the per-exposure
  signal-to-noise via `StoN`, and adds Gaussian photon noise
  (`np.random.normal(flux, flux/SN)`) to produce a simulated noisy dataset.
- **`StoN(model, filt, texp, inst, seeing, airmass, sky)`** — a fairly
  complete CCD-photometry signal-to-noise-ratio calculator, hard-coding
  instrument parameters (zero points `ZP`, read noise `RON`, gain, dark
  current, plate scale) for ULTRACAM, ULTRACAM-WHT, and HiPERCAM, and sky
  brightness for dark/grey/bright conditions in `ugriz`. The core physics:
  ```
  aperture radius  = k · seeing            (k encodes a fixed aperture-to-seeing ratio)
  flux fraction in aperture = 1 - exp(-0.5·(r_ap/seeing)²)   (Gaussian PSF curve of growth)
  signal (counts) = flux_frac · 10^(-0.4·(mag + extinction·airmass - ZP)) · t_exp
  S/N = signal·gain / √(read_noise² · n_pix + sky·gain + signal·gain + dark)
  ```
  i.e. the standard CCD photometry noise budget combining Poisson noise on
  the source and sky background, fixed-pattern read noise (scaled by the
  number of pixels in the aperture), and dark current, with atmospheric
  extinction (`EXTINCTION[band]·airmass`, the classic Bouguer-Beer law
  applied to magnitudes) dimming the source before the S/N calculation.
- The rest of the script (after the `simulate`/`StoN` definitions) is a
  top-level script body: parses CLI options for `q`, `A1`/`K2` (from which
  `q` and `k1` can alternatively be derived via the mass-function algebra,
  mirroring `derive_pars` in `Spectro_Utils.py` but inlined here), builds the
  Icarus parameter dictionary, evaluates `Get_flux_theoretical` to get a
  smooth theoretical light curve plus (if data exist) overplots the actual
  photometric data, prints the implied pulsar mass via the mass function, and
  finally draws a multi-phase companion surface-temperature figure via
  `Plot_star_surface.Plot_companion`.

**Data flow.** Standalone script; imports `Icarus.Photometry`,
`Plot_star_surface.Plot_companion`. Not imported by anything else — meant to
be run directly, e.g. `python icarus_model.py -q 0.1 ...`.

---

### `Plot_star_surface.py` — companion surface temperature-map visualisation

**What it does.** Renders the companion star's projected 2D silhouette,
coloured by surface temperature, either as it appears in the sky (with the
pulsar's position also drawn, `in_orbit=True`) or centred on its own centre of
mass. Used throughout the pipeline (`Spectro_Core.plot_model`, `icarus_model.py`)
wherever a "cartoon" of the irradiated star needs to be drawn alongside a light
curve fit.

**Physics & Math.** No new physics beyond what's already computed by the
Icarus `Star` object (`logteff`, `_Mu` for line-of-sight visibility,
`Eclipse.Observer_3Dprojection` for projecting 3D surface-element coordinates
onto the sky plane given the orbital inclination and phase) — this file is
purely the *rendering* layer:

- **`scatter_to_2Dgrid`** — resamples an irregular scatter of `(x,y,v)`
  surface-element points onto a regular grid via cubic interpolation
  (`scipy.interpolate.griddata`), needed because the underlying stellar
  surface tessellation (icosahedral or HEALPix, from the vendored `Icarus`
  package) is not a regular grid in projected sky coordinates.
- **`plot_companion_scatter`** — draws each visible surface element as an
  individual scatter point coloured by temperature (marked **obsolete** in
  its own docstring, superseded by the below).
- **`Plot_companion`** — the modern version: instead of scatter points,
  colours each surface *triangle/patch* directly using
  `matplotlib.collections.PatchCollection`/`Poly3DCollection`-style polygon
  fills computed from the mesh's actual vertex geometry (`ic.vertices`,
  `ic.r_vertices`), which produces much smaller, cleaner-looking figures than
  the scatter approach. Draws optional temperature contour lines and a
  dashed line marking the day/night terminator (`ic.coschi` sign change,
  i.e. where the irradiating flux's angle of incidence crosses zero).
- **`Plot_companion3D`** — a full 3D rendering using
  `mpl_toolkits.mplot3d.art3d.Poly3DCollection`.
- **`plot_companion_contour_old`** — a third, explicitly-marked-obsolete
  scatter+contour variant, superseded by `Plot_companion`
  (**removed** in the recent dead-code cleanup, since its own docstring
  self-identified it as obsolete and it had zero remaining references).

**Data flow.** Imported directly by `Spectro_Core.py` (`plot_model`,
`plot_best_model` pathways) and `icarus_model.py`. Takes an already
surfaced Icarus `Star`/`Photometry`-family object as input; produces
matplotlib axes as output (no files written directly — callers save the
figure).

---

### Atmosphere-grid preparation scripts

These files convert *raw* stellar-atmosphere model grids (as published by
external modelling groups, in whatever native format each group uses) into
the HDF5 format the vendored `Icarus.Atmosphere` classes
(`AtmoGridPhot`/`AtmoGridSpectro`/`AtmoGridDoppler`) expect. They share one
recurring physical operation — **filter/bandpass integration** — applied to
different raw grids, so it is explained once here and referenced by each file
below.

**Shared physics: band integration.** Given a stellar atmosphere model's
specific intensity spectrum `I_ν(λ)` or `I_λ(λ)` (as a function of wavelength,
at a fixed temperature/gravity/limb angle `μ`), and a filter's dimensionless
transmission curve `T(λ)`, the photometric flux through that filter is:

```
F_band = ∫ I(λ)·T(λ)·λ dλ  /  ∫ T(λ)·λ dλ         (AB / photon-counting system)
   or
F_band = ∫ I(λ)·T(λ) dλ    /  ∫ T(λ) dλ            (ST / energy-counting system)
```

(the extra factor of `λ` in the AB-system integral accounts for the fact
that photon-counting detectors register a rate proportional to photon flux,
`∝ energy_flux/hν ∝ energy_flux · λ`, whereas the ST/energy system integrates
raw energy flux directly) — this is exactly what
`Icarus.Utils.Filter.Band_integration` (called by `Make_Photometry_Files_*.Band_integration`
in every file below) computes, and it is the discretised form of the
standard synthetic-photometry integral used throughout stellar atmosphere
modelling (e.g. Bessell & Murphy 2012). The **pivot wavelength**
(`Filter.Pivot_wavelength`, used to store a representative wavelength for
each synthetic photometric band) is defined as
`λ_pivot = √(∫T(λ)λdλ / ∫T(λ)λ⁻¹dλ)`, the wavelength at which AB and ST
magnitude systems' flux conversions agree.

**Doppler boosting.** `Doppler_Boosting_Gottingen.py` and
`Make_Photometry_Files_ATLAS9.py`'s `Band_integration` compute a slightly
different quantity: rather than the flux itself, they evaluate the
band-integrated flux at a small grid of trial Doppler velocities
`v ∈ [-500, +500]` km/s, then fit a **linear** relation
`F_boosted(v)/F(0) ≈ 1 + b·v` via `Icarus.Utils.Misc.Fit_linear`, storing the
slope `b` as the "Doppler boosting factor" grid. This linearised
`(1 + b·v)` approximation captures the leading-order relativistic
**Doppler-boosting** effect (the combination of relativistic beaming and the
spectral-band-integrated blueshift/redshift changing the *apparent* flux of a
moving source — an `O(v/c)` correction that becomes measurable for the
several-hundred-km/s orbital velocities typical of these compact binaries),
without needing to redo a full non-linear Doppler calculation at every model
evaluation.

- **`Atlas_Reader.py`** — reads ATLAS9/SYNTHE's native Fortran unformatted
  binary output format directly via Python's `struct` module (manually
  parsing the record-length-prefixed/suffixed Fortran binary record
  structure, including the header block containing `TEFF`, `GLOG`
  (`log g`), limb angles `ANGLE`, and the specific-intensity array itself),
  converts frequency-domain intensity `I_ν` [erg/cm²/s/Hz/sr] to wavelength
  domain `I_λ` [erg/cm²/s/Å/sr] via the standard Jacobian
  `I_λ = I_ν · c / λ²` (with an extra `×10¹⁰` unit-conversion factor for
  cm→Å), and writes either a generic HDF5 dump (`WriteHDF5`) or a proper
  Icarus-compatible `AtmoGridSpectro` object (`WriteHDF5Icarus`, taking the
  log of the intensity since Icarus internally stores/interpolates
  atmosphere grids in log-flux space for numerical-precision and
  smoothness reasons).
- **`Make_Photometry_Files_ATLAS9.py`** — reads pre-converted ATLAS9 HDF5
  spectroscopic grids (produced by `Atlas_Reader.py`), band-integrates them
  through dozens of named filters (Bessell, SDSS, HST/WFPC2 — hard-coded in
  the `__main__` block) using the shared `Band_integration` logic above, and
  writes out `AtmoGridPhot` HDF5 files, one per filter, each carrying the
  filter's zero point (`-48.6` for AB, `-21.1` for ST — the standard
  magnitude-system zero-point constants), extinction coefficient, and pivot
  wavelength in its metadata.
- **`Make_Photometry_Files_BTSettl.py`** — the same band-integration
  operation but for the BT-Settl (`AGSS2009`/`BTSettl7`) model family, which
  is distributed as large ASCII tables rather than binary/HDF5; includes
  extra ASCII-cleanup helpers (`Fix_exponentials` — BT-Settl's Fortran output
  sometimes omits the `E` in exponential notation, e.g. `1.234-99` instead of
  `1.234E-99`, which this function repairs via string manipulation before
  the file can be parsed as floating point; `Trim_negative` — removes
  unphysical negative-flux artefacts sometimes present in the raw grid;
  `Read_header` — parses the specific BT-Settl ASCII header format) plus its
  own Doppler-boosting variant (`Doppler_boosting_BTSettl`).
- **`Make_Photometry_Files_CIFIST2011_2015.py`** — the same pattern for the
  CIFIST2011/2015 BT-Settl grid variant, additionally applying a
  limb-darkening interpolation (`ld_interp`, from `Limb_darkening_Claret.py`
  below) during the integration since this particular grid family only
  provides intensity at a single (disk-centre) viewing angle and needs the
  Claret 4-parameter limb-darkening law to synthesise the full `μ`-dependence.
- **`Make_Photometry_Files_Gottingen.py`** — the same pattern applied to the
  Gottingen PHOENIX-ACES-AGSS-COND spectral-intensity grids (native FITS
  format, per-temperature/gravity files, each containing the intensity at
  several `μ` values directly — no limb-darkening-law approximation needed
  since actual multi-angle intensities are provided).

**`Specint_CIFIST2011_2015_JBand.py`, `Specint_Gottingen.py`,
`Specint_Gottingen_linear.py`, `Specint_IRTF.py`** — parallel scripts that
prepare *spectroscopic* (not photometric) atmosphere grids from the same raw
model families for use by `Icarus.Atmosphere.AtmoGridSpectro`/`AtmoGridDoppler`,
i.e. they interpolate/resample the raw spectra onto a common, regularly
spaced wavelength axis (linear or log-linear — hence `_linear` in one
filename) suitable for the spectroscopic-fitting pipeline (`spec_loglike`,
`SpecRV`), rather than reducing each spectrum to a single band-integrated
flux number. `Specint_IRTF.py` and `Specint_CIFIST2011_2015_JBand.py`
additionally rely on `Limb_darkening_Claret.py`'s interpolator and (as noted
in the dead-code audit) both contain an already-broken import
(`AtmoGridSpec` no longer exists under that name in the vendored `Atmo.py`
after an incomplete rename upstream — left untouched per the user's decision
to leave already-broken code alone).

**`Trim_CIFIST2011_2015.py`, `Trim_Gottingen.py`** — small utility scripts
that load an already-prepared `AtmoGridDoppler`/`AtmoGridPhot` HDF5 file and
call its `.Trim()` method (defined in the vendored `Icarus.Atmosphere.Atmo`)
to cut the grid down to a smaller temperature/gravity range before
re-saving — used to shrink large master grids down to just the parameter
range relevant for a specific target, reducing memory/disk usage during
fitting.

**`Visualise_grid.py`, `Generate_HiRes_Specint_Gottingen.py`,
`fits_to_h5.py`, `Atlas_Combine_Mu.py`, `AB_to_Vega.py`** — smaller,
single-purpose utilities:
- **`Visualise_grid`** — given arrays of `(temp, logg)` grid-point
  coordinates, builds a boolean 2D "is this grid cell populated" mask
  (useful for spotting holes/gaps in a model grid before running a fit that
  might try to interpolate across a missing region) and optionally plots it.
- **`Generate_HiRes_Specint_Gottingen.py`** — reads a Gottingen-format
  specific-intensity FITS file, resamples it to a specified
  higher/different spectral resolution, and visualises grid coverage (same
  `Visualise_grid` logic, duplicated locally).
- **`fits_to_h5.make_h5`** — a minimal FITS→HDF5 reformatting shim for a
  simple `(temp, logg)`-indexed grid.
- **`Atlas_Combine_Mu.py`** — combines separately-computed ATLAS9 outputs at
  different limb angles `μ` into one merged multi-angle grid file (a
  file-merging utility with essentially no independent physics of its own,
  it just concatenates arrays read from several input files along the `μ`
  axis).
- **`AB_to_Vega.py`** — a short, mostly-commented-out script (the live code
  is minimal) intended to convert a photometric grid's zero point from the
  AB magnitude system to the Vega magnitude system by adding the
  appropriate AB-minus-Vega zero-point offset (`f0` values, in Jy, per
  band) for a handful of near-infrared filters — recording
  `zp_Vega = -2.5·log10(f0 × 10⁻²³)` (i.e. converting a given Vega flux
  zero-point in Jansky into the corresponding AB-system magnitude zero point,
  which is then stored as the grid's new reference zero point).

---

### `Limb_darkening_Claret.py` — Claret 4-parameter limb-darkening law

**What it does.** Implements the non-linear 4-coefficient limb-darkening law
of Claret (2000/2011), used wherever an atmosphere grid provides intensity
only at disk centre (`μ=1`) and the full angular dependence must be
approximated analytically rather than read directly off a multi-angle grid
(e.g. `Make_Photometry_Files_CIFIST2011_2015.py`, `Specint_CIFIST2011_2015_JBand.py`,
`Specint_IRTF.py`).

**Physics & Math.**

- **`Limb_darkening(mu, coeff)`** — Claret's 4-term non-linear law
  (Claret 2000, Eq. 5):
  ```
  I(μ)/I(1) = 1 - Σ_{k=1}^{4} a_k·(1 - μ^(k/2))
  ```
  where `μ = cos γ` is the cosine of the angle between the line of sight and
  the local surface normal, and `a_1..a_4` are tabulated coefficients
  (functions of `T_eff`, `log g`, metallicity, and filter) — this
  4-parameter form is markedly more flexible than the classical linear
  (`1-u(1-μ)`) or quadratic limb-darkening laws, better matching detailed
  stellar-atmosphere model intensity profiles especially near the limb
  (`μ→0`).
- **`Interpolate_limb_darkening(ld, mu, Filt, ...)`** — builds an
  interpolator over the tabulated `(logg, Teff)` coefficient grid (using
  `scipy.interpolate.RegularGridInterpolator` when the grid is a complete
  rectangular `logg × Teff` array, or `LinearNDInterpolator` for irregular/
  incomplete coverage), returning `I(μ)` at arbitrary `(logg, Teff)` via
  `Limb_darkening`. Optionally **flux-normalises** the result by dividing by
  `∫₀¹ I(μ)·μ dμ` (the standard `μ`-weighted average intensity — physically,
  this is the factor by which the disk-integrated flux differs from the
  central intensity for a Lambertian-like emitter; normalising ensures that
  applying the limb-darkening law doesn't change the *total* integrated flux
  of the atmosphere model, only its angular distribution).
- **`Read`, `Parse_raw`, `Merge_tables`, `Sift`** — table I/O and
  reformatting utilities for Claret's published coefficient tables (which
  are distributed as blocks of 5 lines per grid point — 4 coefficient lines
  plus a goodness-of-fit "merit" line — that `Parse_raw` reshapes into one
  row per grid point with a 4-element coefficient array column), plus a
  flexible multi-criterion row-selection function `Sift` (e.g. select only
  rows matching particular metallicity or filter values).

**Data flow.** A near-identical (but independently maintained, per the
dead-code audit — see CLAUDE.md's note on the legacy pair)
`Limb_darkening_Claret_legacy.py` previously existed alongside this file but
was removed in the recent dead-code cleanup after being confirmed to have
zero references anywhere in the repository; this (non-legacy) file remains
actively imported by three of the atmosphere-preparation scripts documented
above.

---

## Part 3 — Summary: how it all fits together

```
                     ┌─────────────────────────┐
 raw model grids ──▶ │ Make_Photometry_Files_*  │──▶ AtmoGridPhot .h5
 (ATLAS9/BTSettl/    │ Specint_*, Atlas_Reader  │──▶ AtmoGridSpectro .h5
  Gottingen/IRTF)     │ Doppler_Boosting_*       │──▶ AtmoGridDoppler .h5
                     │ (uses Limb_darkening_    │
                     │  Claret.py where needed) │
                     └───────────┬──────────────┘
                                 │  (consumed as *_atmo_fln by)
                                 ▼
        ┌───────────────────────────────────────────────────┐
        │  Spectro_Core.IcarusMCMC                           │
        │   - builds Icarus Photometry/Spectroscopy/SpecRV   │
        │   - cube_to_pars, get_icarus_params                │
        │   - phot_loglike / spec_loglike / rv_loglike        │
        │   - LogLikelihood, inv_CDF_prior_transform          │
        │   (uses Spectro_Utils.py for priors/units/derive_pars,│
        │    Plot_star_surface.py for temperature maps)       │
        └───────────────────────┬─────────────────────────────┘
                                 │  subclassed by
                                 ▼
        ┌───────────────────────────────────────────────────┐
        │  Spectro_Nested_Base.IcarusNestedBase              │
        │   - output dir / settings persistence               │
        │   - cached derived-parameter posterior calculation  │
        │   - shared corner/trace/run diagnostic plotting      │
        └───────────────────────┬─────────────────────────────┘
                                 │  subclassed by (via factory)
                                 ▼
        ┌───────────────┬───────────────┬───────────────────┐
        │ DynestySampler│PymultinestSam.│ UltraNestSampler   │
        │  (dynesty)    │ (pymultinest) │  (ultranest)       │
        └───────────────┴───────────────┴───────────────────┘
                     [Spectro_Nested_Samplers.py]

  (legacy, parallel path, not connected to the above):
  MCMC.py (generic MH / stretch-move samplers, no Icarus knowledge)
     ▲
     │ historically driven by
  Emcee_Multinest_Utils.py / Utils2.py / Utils_Spectro.py
     (each independently reimplements cube_to_pars/loglike/derive_pars
      for the emcee + PyMultiNest APIs)

  MCMC_utils.py — MCMC diagnostics (AIC/BIC, Gelman-Rubin, Geweke,
     batch-means) — unimportable under Python 3, unreferenced

  icarus_model.py, Plot_star_surface.py — standalone visualisation /
     signal-to-noise simulation, used by the above and runnable alone
```


---

