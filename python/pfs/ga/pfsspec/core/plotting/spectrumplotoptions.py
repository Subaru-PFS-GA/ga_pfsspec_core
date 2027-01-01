MISSING = object()

class SpectrumPlotOptions():
    def __init__(
        self,
        plot_flux = MISSING,
        plot_flux_err = MISSING,
        plot_flux_corr = MISSING,
        plot_flux_model = MISSING,
        plot_flux_residual = MISSING,
        plot_line = MISSING,
        plot_line_err = MISSING,
        plot_line_model = MISSING,
        plot_line_residual = MISSING,
        plot_cont = MISSING,
        plot_mask = MISSING,
        plot_nan = MISSING,
        flux_calibrated = MISSING,
        print_snr = MISSING,
        print_params = MISSING,
        apply_flux_corr = MISSING,
        match_flux = MISSING,
        normalize_cont = MISSING,
        mask_bits = MISSING,
        wlim = MISSING,
        auto_limits = MISSING,
        label = MISSING,
        orig=None):

        self.reset()

        if isinstance(orig, SpectrumPlotOptions):
            self.merge(orig)

        self.plot_flux = plot_flux if plot_flux is not MISSING else self.plot_flux
        self.plot_flux_err = plot_flux_err if plot_flux_err is not MISSING else self.plot_flux_err
        self.plot_flux_corr = plot_flux_corr if plot_flux_corr is not MISSING else self.plot_flux_corr
        self.plot_flux_model = plot_flux_model if plot_flux_model is not MISSING else self.plot_flux_model
        self.plot_flux_residual = plot_flux_residual if plot_flux_residual is not MISSING else self.plot_flux_residual
        self.plot_line = plot_line if plot_line is not MISSING else self.plot_line
        self.plot_line_err = plot_line_err if plot_line_err is not MISSING else self.plot_line_err
        self.plot_line_model = plot_line_model if plot_line_model is not MISSING else self.plot_line_model
        self.plot_line_residual = plot_line_residual if plot_line_residual is not MISSING else self.plot_line_residual
        self.plot_cont = plot_cont if plot_cont is not MISSING else self.plot_cont
        self.plot_mask = plot_mask if plot_mask is not MISSING else self.plot_mask
        self.plot_nan = plot_nan if plot_nan is not MISSING else self.plot_nan
        self.flux_calibrated = flux_calibrated if flux_calibrated is not MISSING else self.flux_calibrated
        self.print_snr = print_snr if print_snr is not MISSING else self.print_snr
        self.print_params = print_params if print_params is not MISSING else self.print_params
        self.apply_flux_corr = apply_flux_corr if apply_flux_corr is not MISSING else self.apply_flux_corr
        self.match_flux = match_flux if match_flux is not MISSING else self.match_flux
        self.normalize_cont = normalize_cont if normalize_cont is not MISSING else self.normalize_cont
        self.mask_bits = mask_bits if mask_bits is not MISSING else self.mask_bits
        self.wlim = wlim if wlim is not MISSING else self.wlim
        self.auto_limits = auto_limits if auto_limits is not MISSING else self.auto_limits
        self.label = label if label is not MISSING else self.label

    def reset(self):
        self.plot_flux = None
        self.plot_flux_err = None
        self.plot_flux_corr = None
        self.plot_flux_model = None
        self.plot_flux_residual = None
        self.plot_line = None
        self.plot_line_err = None
        self.plot_line_model = None
        self.plot_line_residual = None
        self.plot_cont = None
        self.plot_mask = None
        self.plot_nan = None
        self.flux_calibrated = None
        self.print_snr = None
        self.print_params = None
        self.apply_flux_corr = None
        self.match_flux = None
        self.normalize_cont = None
        self.mask_bits = None
        self.wlim = None
        self.auto_limits = False
        self.label = None

    def merge(self, other):
        if other is not None:
            self.plot_flux = other.plot_flux if other.plot_flux is not None else self.plot_flux
            self.plot_flux_err = other.plot_flux_err if other.plot_flux_err is not None else self.plot_flux_err
            self.plot_flux_corr = other.plot_flux_corr if other.plot_flux_corr is not None else self.plot_flux_corr
            self.plot_flux_model = other.plot_flux_model if other.plot_flux_model is not None else self.plot_flux_model
            self.plot_flux_residual = other.plot_flux_residual if other.plot_flux_residual is not None else self.plot_flux_residual
            self.match_flux = other.match_flux if other.match_flux is not None else self.match_flux
            self.plot_line = other.plot_line if other.plot_line is not None else self.plot_line
            self.plot_line_err = other.plot_line_err if other.plot_line_err is not None else self.plot_line_err
            self.plot_line_model = other.plot_line_model if other.plot_line_model is not None else self.plot_line_model
            self.plot_line_residual = other.plot_line_residual if other.plot_line_residual is not None else self.plot_line_residual
            self.plot_cont = other.plot_cont if other.plot_cont is not None else self.plot_cont
            self.plot_mask = other.plot_mask if other.plot_mask is not None else self.plot_mask
            self.plot_nan = other.plot_nan if other.plot_nan is not None else self.plot_nan
            self.flux_calibrated = other.flux_calibrated if other.flux_calibrated is not None else self.flux_calibrated
            self.print_snr = other.print_snr if other.print_snr is not None else self.print_snr
            self.print_params = other.print_params if other.print_params is not None else self.print_params
            self.apply_flux_corr = other.apply_flux_corr if other.apply_flux_corr is not None else self.apply_flux_corr
            self.normalize_cont = other.normalize_cont if other.normalize_cont is not None else self.normalize_cont
            self.mask_bits = other.mask_bits if other.mask_bits is not None else self.mask_bits
            self.wlim = other.wlim if other.wlim is not None else self.wlim
            self.auto_limits = other.auto_limits if other.auto_limits is not None else self.auto_limits
            self.label = other.label if other.label is not None else self.label

        return self

    @staticmethod
    def fluxed_spectrum():
        return SpectrumPlotOptions(
            plot_flux = True,
            plot_flux_err = True,
            plot_flux_corr = False,
            plot_flux_model = False,
            plot_flux_residual = False,
            plot_line = False,
            plot_line_err = False,
            plot_line_model = False,
            plot_line_residual = False,
            plot_cont = False,
            plot_mask = False,
            plot_nan = False,
            flux_calibrated = True,
            print_snr = False,
            print_params = True,            # Only printed when the spectrum has them
            apply_flux_corr = False,
            match_flux = None,
            normalize_cont = False,
            mask_bits = None,               # Use the default mask bits of the spectrum
        )

    @staticmethod
    def normalized_spectrum():
        return SpectrumPlotOptions(
            plot_flux = False,
            plot_flux_err = False,
            plot_flux_corr = False,
            plot_flux_model = False,
            plot_flux_residual = False,
            plot_line = True,
            plot_line_err = True,
            plot_line_model = False,
            plot_line_residual = False,
            plot_cont = False,
            plot_mask = False,
            plot_nan = False,
            flux_calibrated = False,
            print_snr = False,
            print_params = True,            # Only printed when the spectrum has them
            apply_flux_corr = False,
            match_flux = None,
            normalize_cont = False,
            mask_bits = None,               # Use the default mask bits of the spectrum
        )

    @staticmethod
    def fluxed_template():
        return SpectrumPlotOptions(
            plot_flux = True,
            plot_flux_err = False,
            plot_flux_corr = False,
            plot_flux_model = False,
            plot_flux_residual = False,
            plot_line = False,
            plot_line_err = False,
            plot_line_model = False,
            plot_line_residual = False,
            plot_cont = False,
            plot_mask = False,
            plot_nan = False,
            flux_calibrated = True,
            print_snr = False,
            print_params = False,
            apply_flux_corr = False,
            match_flux = None,
            normalize_cont = False,
            mask_bits = None,               # Use the default mask bits of the spectrum
        )

    @staticmethod
    def normalized_template():
        return SpectrumPlotOptions(
            plot_flux = False,
            plot_flux_err = False,
            plot_flux_corr = False,
            plot_flux_model = False,
            plot_flux_residual = False,
            plot_line = True,
            plot_line_err = False,
            plot_line_model = False,
            plot_line_residual = False,
            plot_cont = False,
            plot_mask = False,
            plot_nan = False,
            flux_calibrated = False,
            print_snr = False,
            print_params = False,
            apply_flux_corr = False,
            match_flux = None,
            normalize_cont = False,
            mask_bits = None,               # Use the default mask bits of the spectrum
        )