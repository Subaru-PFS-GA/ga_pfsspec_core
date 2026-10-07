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
        print_snr = MISSING,
        apply_flux_corr = MISSING,
        normalize_cont = MISSING,
        mask_bits = MISSING,
        orig=None):

        self.plot_flux = plot_flux if plot_flux is not MISSING else None
        self.plot_flux_err = plot_flux_err if plot_flux_err is not MISSING else None
        self.plot_flux_corr = plot_flux_corr if plot_flux_corr is not MISSING else None
        self.plot_flux_model = plot_flux_model if plot_flux_model is not MISSING else None
        self.plot_flux_residual = plot_flux_residual if plot_flux_residual is not MISSING else None
        self.plot_line = plot_line if plot_line is not MISSING else None
        self.plot_line_err = plot_line_err if plot_line_err is not MISSING else None
        self.plot_line_model = plot_line_model if plot_line_model is not MISSING else None
        self.plot_line_residual = plot_line_residual if plot_line_residual is not MISSING else None
        self.plot_cont = plot_cont if plot_cont is not MISSING else None
        self.plot_mask = plot_mask if plot_mask is not MISSING else None
        self.plot_nan = plot_nan if plot_nan is not MISSING else None
        self.print_snr = print_snr if print_snr is not MISSING else None
        self.apply_flux_corr = apply_flux_corr if apply_flux_corr is not MISSING else None
        self.normalize_cont = normalize_cont if normalize_cont is not MISSING else None
        self.mask_bits = mask_bits if mask_bits is not MISSING else None

        if isinstance(orig, SpectrumPlotOptions):
            self.merge(orig)

    def merge(self, other):
        self.plot_flux = self.plot_flux if self.plot_flux is not None else other.plot_flux
        self.plot_flux_err = self.plot_flux_err if self.plot_flux_err is not None else other.plot_flux_err
        self.plot_flux_corr = self.plot_flux_corr if self.plot_flux_corr is not None else other.plot_flux_corr
        self.plot_flux_model = self.plot_flux_model if self.plot_flux_model is not None else other.plot_flux_model
        self.plot_flux_residual = self.plot_flux_residual if self.plot_flux_residual is not None else other.plot_flux_residual
        self.plot_line = self.plot_line if self.plot_line is not None else other.plot_line
        self.plot_line_err = self.plot_line_err if self.plot_line_err is not None else other.plot_line_err
        self.plot_line_model = self.plot_line_model if self.plot_line_model is not None else other.plot_line_model
        self.plot_line_residual = self.plot_line_residual if self.plot_line_residual is not None else other.plot_line_residual
        self.plot_cont = self.plot_cont if self.plot_cont is not None else other.plot_cont
        self.plot_mask = self.plot_mask if self.plot_mask is not None else other.plot_mask
        self.plot_nan = self.plot_nan if self.plot_nan is not None else other.plot_nan
        self.print_snr = self.print_snr if self.print_snr is not None else other.print_snr
        self.apply_flux_corr = self.apply_flux_corr if self.apply_flux_corr is not None else other.apply_flux_corr
        self.normalize_cont = self.normalize_cont if self.normalize_cont is not None else other.normalize_cont
        self.mask_bits = self.mask_bits if self.mask_bits is not None else other.mask_bits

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
            print_snr = False,
            apply_flux_corr = False,
            normalize_cont = False,
            mask_bits = 0xFFFFFFFF,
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
            print_snr = False,
            apply_flux_corr = False,
            normalize_cont = False,
            mask_bits = 0xFFFFFFFF,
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
            print_snr = False,
            apply_flux_corr = False,
            normalize_cont = False,
            mask_bits = 0xFFFFFFFF,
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
            print_snr = False,
            apply_flux_corr = False,
            normalize_cont = False,
            mask_bits = 0xFFFFFFFF,
        )