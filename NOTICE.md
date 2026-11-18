# Provenance

This deployment snapshot comes from jaxlyx's CRF_V1 release 2.1, with the
configuration selected on November 18, 2026 and the ratio/behavior annotation
editor added that day. The distribution version is 2.1.1; the mathematical
model remains CRF 2.1.

The fitted anatomy contains 191 head-neuron identities from the curated
116-animal atlas. Activity priors summarize labeled public recordings,
including WormWideWeb/Atanas–Kim and the additional activity cohorts used
by the original fit. Only fitted parameters and small evaluation summaries
are distributed. Individual worms' recordings, imaging movies, manual
annotations, fluorescence time series and training observation banks are
not part of this repository.

The CRF design follows the work discussed in eLife 60321 and subsequent
project development. The bundled model manifest records the source
configuration and resource hashes. Third-party Python libraries are installed
as dependencies and retain their own licenses.

Performance in the notebooks is attributed to the named, saved experiments.
Held-out results from a training-only fit do not become an independent test
of the bundled full-data deployment fit.
