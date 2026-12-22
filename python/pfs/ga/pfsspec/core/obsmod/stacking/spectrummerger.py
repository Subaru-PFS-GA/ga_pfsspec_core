import numpy as np

from ... import Spectrum


class SpectrumMerger():
    # Base class for merging spectra from multiple arms

    def __init__(self, trace=None, orig=None):
        if not isinstance(orig, SpectrumMerger):
            self.trace = trace
            self.spectrum_type = Spectrum
        else:
            self.trace = trace if trace is not None else orig.trace
            self.spectrum_type = orig.spectrum_type

    def add_args(self, config, parser):
        super().add_args(config, parser)
    
    def init_from_args(self, script, config, args):
        if self.trace is not None:
            self.trace.init_from_args(script, config, args)

    def merge(self, spectra: dict):
        """
        Merge spectra from multiple arms into a single spectrum.

        Parameters
        ----------
        spectra : dict
            Dict of Spectrum objects
        """

        # TODO: we currently assume that each arm has only one spectrum
        assert all([len(spectra[arm]) == 1 for arm in spectra])

        is_flux_calibrated = True
        has_sky = True
        has_line = True
        mask_flags = None

        for arm in spectra:
            assert len(spectra[arm]) == 1
            s = spectra[arm][0]
            is_flux_calibrated &= s.is_flux_calibrated
            has_sky &= s.flux_sky is not None
            has_line &= (s.line is not None or (self.normalize_cont and s.cont is not None))
            mask_flags = mask_flags if mask_flags is not None else s.mask_flags

        # Sort arms by wavelength
        sorted_arms = sorted(spectra.keys(), key=lambda arm: np.min(spectra[arm][0].wave))

        def concatenate_vectors(vfunc):
            if all(vfunc(spectra[arm][0]) is not None for arm in sorted_arms):
                return np.concatenate([vfunc(spectra[arm][0]) for arm in sorted_arms])
            else:
                return None

        # Create a new Spectrum object
        spec = self.spectrum_type()

        # No guarantee of uniform binning across arms
        spec.binning = None
        spec.is_wave_regular = False
        spec.is_wave_lin = False
        spec.is_wave_log = False

        spec.is_flux_calibrated = is_flux_calibrated
        spec.mask_flags = mask_flags

        # Concatenate spectra from different arms
        # TODO: figure out how to iterate over all vectors in the Spectrum class
        spec.wave = concatenate_vectors(lambda s: s.wave)
        spec.wave_edges = concatenate_vectors(lambda s: s.wave_edges)
        spec.flux = concatenate_vectors(lambda s: s.flux)
        spec.flux_err = concatenate_vectors(lambda s: s.flux_err)
        spec.flux_sky = concatenate_vectors(lambda s: s.flux_sky)
        spec.flux_model = concatenate_vectors(lambda s: s.flux_model)
        spec.line = concatenate_vectors(lambda s: s.line)
        spec.line_err = concatenate_vectors(lambda s: s.line_err)
        spec.line_model = concatenate_vectors(lambda s: s.line_model)
        spec.corr = concatenate_vectors(lambda s: s.flux_corr)
        spec.mask = concatenate_vectors(lambda s: s.mask)
        spec.weight = concatenate_vectors(lambda s: s.weight)
        spec.cont = concatenate_vectors(lambda s: s.cont)
        spec.cont_corr = concatenate_vectors(lambda s: s.cont_corr)

        if self.trace is not None:
            self.trace.on_finish_merge(spec)

        return spec