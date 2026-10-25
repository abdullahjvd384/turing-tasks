# force-clamp-diffusion-mfpt-extrapolation

Predict, from exposure-averaged and noisy force-clamp recordings of one molecule at three forces, the mean
first-passage time of its extension at two forces outside the recorded range. The extension is a one-dimensional
diffusion whose free-energy profile and position-dependent diffusivity have unspecified form, and whose diffusivity
switches at unrecorded times between two levels (dynamic disorder). The deliverable is a program, graded on six
hidden datasets.

## Difficulty

An inverse problem for a Smoluchowski operator with a hidden Markov modulation, followed by an extrapolation in the
tilt. Version 1 of this task (no disorder) was solved by a frontier model with the exact method; version 2 adds the
structure that method cannot represent.

- **Dynamic disorder that no histogram shows.** The diffusivity is $ a(t) D(q) $ with $ a(t) $ an unrecorded two-state
  Markov process (values 1 and $ \lambda $, holding times of a few hundred ms). Both substates have the same
  equilibrium density, so every static check sees nothing; the disorder appears only as bursts of fast and slow
  motion. A one-substate model (any flexible $ D(q) $) fits the recorded frames well and its own simulations validate
  it.
- **The first-passage time changes regime across the extrapolation.** When crossing is faster than switching, the
  substate is frozen during a passage (quenched: $ \langle T(a) \rangle $); when slower, it averages out (annealed:
  $ T(\langle a \rangle) $). The recorded forces sit between the two queries, so any one-substate model, even one
  calibrated exactly on the recorded times, misses both queries by construction, and the textbook averages miss too.
- **Inherited from version 1:** the exposure average needs the joint law of the frame average and the end state
  (Feynman-Kac: the Fourier inverse of $ [\exp(\Delta Q + iuX)]_{ij} $), the landscape has an intermediate state so
  the rate-limiting barrier switches with force, and $ D $ varies along $ q $.

The correct likelihood is a forward-backward over (substate, cell) with an exact exposure kernel per substate, and
the answer is the first-passage time of the switching chain (a coupled linear system). An expert needs several days
to derive, implement and validate this.
