from types import SimpleNamespace
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

from .. import Spectrum
from ..util import *
from ..util.args import *
from .diagram import Diagram
from .specaxis import SpecAxis
from .fluxaxis import FluxAxis
from . import styles
from .spectrumplotoptions import SpectrumPlotOptions

class SpectrumPlot(Diagram):

    Z_ORDER_MASKED_FLUX = 2.0
    Z_ORDER_FLUX_ERR = 2.1
    Z_ORDER_FLUX = 2.5
    Z_ORDER_MODEL = 2.6
    Z_ORDER_MASK = 2.7
    Z_ORDER_SHADE = 2.8

    def __init__(
            self,
            ax: plt.Axes = None,
            diagram_axes = None,
            title = None,
            options = None,
            orig=None):

        if not isinstance(orig, SpectrumPlot):
            self.options = options if options is not None else SpectrumPlotOptions.fluxed_spectrum()

            self.auto_limits_mask_min = 10              # Minimum number of unmasked pixels
            self.auto_limits_flux_quantile = 0.95
            self.auto_limits_err_quantile = 0.95
            self.auto_limits_residual_quantile = 0.95
            self.auto_limits_error_max = 0.5
        else:
            self.options = options if options is not None else orig.options

            self.auto_limits_mask_min = orig.auto_limits_mask_min
            self.auto_limits_flux_quantile = orig.auto_limits_flux_quantile
            self.auto_limits_err_quantile = orig.auto_limits_err_quantile
            self.auto_limits_residual_quantile = orig.auto_limits_residual_quantile
            self.auto_limits_error_max = orig.auto_limits_error_max

        if diagram_axes is None:
            if SpectrumPlot.is_flux_normalized(None, self.options):
                diagram_axes = [SpecAxis('nm'), FluxAxis('normalized')]
            elif self.options.flux_calibrated:
                diagram_axes = [SpecAxis('nm'), FluxAxis('nJy')]
            else:
                diagram_axes = [SpecAxis('nm'), FluxAxis('ADU')]
        
        super().__init__(ax, title=title, diagram_axes=diagram_axes, orig=orig)

        # Special axes for the mask and plotting the flux correction function
        self._mask_ax = None
        self._corr_ax = None

        # Horizontal line at zero to guide the eye when plotting residuals
        self._zero_line = None

        self._validate()

    def _validate(self):
        pass

    def apply(self, *args, **kwargs):
        super().apply(*args, **kwargs)

        # Factor out the power of 10 from large flux values so that the tick labels fit the margin
        self._ax.ticklabel_format(axis='y', style='sci', scilimits=(-4, 4), useMathText=True)

    def _get_limits(
            self,
            wave,
            mask, /,
            scale_to_flux = [],
            scale_to_err = [],
            scale_to_line = [],
            scale_to_residual = []):
        
        mask = mask if mask is not None else np.full_like(wave, True, dtype=bool)
        mask &= np.isfinite(wave)
        
        wmin = None
        wmax = None
        fmin = None
        fmax = None

        def safe_min(a, b):
            if a is None:
                return b
            if b is None:
                return a
            return min(a, b)

        def safe_max(a, b):
            if a is None:
                return b
            if b is None:
                return a
            return max(a, b)
        
        if np.sum(mask) >= self.auto_limits_mask_min:
            fmin = None
            fmax = None

            for flux in scale_to_flux:
                mask &= np.isfinite(flux)
                q = np.quantile(flux[mask], self.auto_limits_flux_quantile)
                offset = 2 * (1 - self.auto_limits_flux_quantile)
                fmin = safe_min(fmin, -offset * q)
                fmax = safe_max(fmax, (1 + offset) * q)

            for err in scale_to_err:
                mask &= np.isfinite(err)
                q = np.quantile(err[mask], self.auto_limits_err_quantile)
                offset = 2 * (1 - self.auto_limits_err_quantile)
                fmin = safe_min(fmin, -offset * q)
                fmax = safe_max(fmax, (1 + offset) * q)

            # Continuum-normalized spectra
            for line in scale_to_line:
                fmin = safe_min(fmin, -0.1)
                fmax = safe_max(fmax, 1.1)

            for res in scale_to_residual:
                mask &= np.isfinite(res)
                q = np.quantile(np.abs(res[mask]), self.auto_limits_residual_quantile)
                offset = 2 * (1 - self.auto_limits_residual_quantile)

                # Use symmetric limits for plotting the residual
                fmax = safe_max(fmax, (1 + offset) * q)
                fmin = -fmax
                

        if np.sum(mask) >= self.auto_limits_mask_min:
            wmin, wmax = np.quantile(wave[mask], (0.0, 1.0))
            offset = (wmax - wmin) * 0.05
            wmin -= offset
            wmax += offset

        return wmin, wmax, fmin, fmax
    
    def _get_wave_mask(self, spectrum, wlim):
        # The limits are always in Angstroms, regardless of the unit of the axis
        if wlim is not None:
            wave_mask = (spectrum.wave >= wlim[0]) & (spectrum.wave <= wlim[1])
        else:
            wave_mask = np.full_like(spectrum.wave, True, dtype=bool)

        return wave_mask

    @staticmethod
    def is_flux_calibrated(spectrum, options):
        """
        Determine if the plotted flux is in physical units. When the flux correction is applied to
        the flux, it can convert uncalibrated flux to physical units.
        """

        if options.apply_flux_corr and options.match_flux == 'template' and \
           spectrum.flux_corr is not None and spectrum.is_flux_corr_calibrated is not None:
            return spectrum.is_flux_corr_calibrated
        else:
            return spectrum.is_flux_calibrated is None or spectrum.is_flux_calibrated

    @staticmethod
    def is_flux_normalized(spectrum, options):
        """
        Determine if the plotted flux is continuum-normalized, hence it has no unit. This is the case
        when the flux is divided by the continuum, or only the normalized flux, i.e. `line` and its
        error, model or residual, is plotted. If `spectrum` is None, assume that it has a continuum.
        """

        if options.plot_flux or options.plot_flux_err or options.plot_flux_model or \
           options.plot_flux_residual or options.plot_cont:

            # Without a continuum, the flux is plotted as it is
            return bool(options.normalize_cont) and (spectrum is None or spectrum.cont is not None)
        else:
            return bool(options.plot_line or options.plot_line_err or options.plot_line_model or options.plot_line_residual)

    def _get_vectors(
            self,
            spectrum, /,
            apply_flux_corr = False,
            match_flux = None,
            normalize_cont = False,
            mask_bits = None):
        
        mask_flags = spectrum.mask_flags
        plot_mask = spectrum.mask_as_bool(bits=mask_bits)
        bit_mask = spectrum.mask_as_int()
        wave, _ = spectrum.wave_in_unit(self.axes[0].unit)

        # Flux correction is a wavelength-dependent factor. Either correct the observation to match
        # the template or the other way around. It can also convert the flux to physical units, in which
        # case the flux is uncalibrated but the model and the corrected flux are calibrated.
        flux_calibrated = spectrum.is_flux_calibrated is None or spectrum.is_flux_calibrated
        model_calibrated = flux_calibrated if spectrum.is_flux_corr_calibrated is None else spectrum.is_flux_corr_calibrated

        flux, flux_err = spectrum.flux, spectrum.flux_err
        flux_model = spectrum.flux_model
        cont = spectrum.cont
        flux_corr = spectrum.flux_corr

        if apply_flux_corr and flux_corr is not None and match_flux == 'template':
            flux = flux / flux_corr
            flux_err = flux_err / flux_corr if flux_err is not None else None
            calibrated = model_calibrated
        else:
            calibrated = flux_calibrated

            # Bring the calibrated model to the level of the uncalibrated flux
            if flux_corr is not None and model_calibrated != flux_calibrated:
                level = np.nanmedian(flux_corr)
            else:
                level = 1.0

            cont = level * cont if cont is not None else None
            if flux_model is not None:
                if apply_flux_corr and flux_corr is not None and match_flux == 'spectrum':
                    flux_model = flux_model * flux_corr
                else:
                    flux_model = level * flux_model

        # Uncalibrated flux cannot be converted to physical units and the unit cancels when the flux is
        # normalized with the continuum
        if calibrated and self.axes[1].unit != 'normalized':
            flux, flux_err, flux_model, cont = [
                Spectrum._flux_in_unit(spectrum.wave, v, self.axes[1].unit)
                for v in [flux, flux_err, flux_model, cont]
            ]

        # Normalize with the continuum, the continuum has a unit
        if normalize_cont and cont is not None:
            flux = flux / cont
            flux_err = flux_err / cont if flux_err is not None else None
            flux_model = flux_model / cont if flux_model is not None else None

        if flux is not None and flux_model is not None:
            flux_residual = flux - flux_model
        else:
            flux_residual = None

        if spectrum.line is not None:
            line = spectrum.line
        elif flux is not None and cont is not None:
            line = flux / cont
        else:
            line = None

        if spectrum.line_err is not None:
            line_err = spectrum.line_err
        elif flux_err is not None and cont is not None:
            line_err = flux_err / cont
        else:
            line_err = None

        if spectrum.line_model is not None:
            line_model = spectrum.line_model
        else:
            line_model = None

        if line is not None and line_model is not None:
            line_residual = line - line_model
        else:
            line_residual = None

        return SimpleNamespace(
            wave = wave,
            flux = flux,
            flux_err = flux_err,
            flux_corr = flux_corr,
            flux_model = flux_model,
            flux_residual = flux_residual,
            line = line,
            line_err = line_err,
            line_model = line_model,
            line_residual = line_residual,
            cont = cont,
            plot_mask = plot_mask,
            bit_mask = bit_mask,
            mask_flags = mask_flags,
            snr = spectrum.snr
        )
        
    def __get_mask_axis(self, mask, mask_flags, include_nan=False):
        """
        Create a right axis to display mask bits with labels.

        Parameters
        ----------
        mask : numpy.ndarray
            Mask array. Its dtype is used to determine the maximum number of bits.
        mask_flags : dict
            Dictionary with mask bit labels.
        include_nan : bool
            Include a label for NaN and INF values.

        Returns
        -------
        tuple
            Mask axis and maximum bit index to display.
        """

        # r is the maximum bit index to display on the mask axis
        r = 0
        if mask is None:
            r = 1
        elif mask.dtype == bool:
            r = 1
        elif mask.dtype == np.int32 or mask.dtype == np.uint32 or \
             mask.dtype == np.int64 or mask.dtype == np.uint64:
            
            # Find most significant bit of the mask
            allbits = np.bitwise_or.reduce(mask.astype(np.uint64))
            for i in range(64, 0, -1):
                if (allbits & np.uint64(1 << (i - 1))) != 0:
                    r = i - 1
                    break

            # Find the most significant bit in mask_flags
            if mask_flags is not None:
                for i in mask_flags:
                    if i > r:
                        r = i
        else:
            raise NotImplementedError()
        
        if self._mask_ax is None:
            self._mask_ax = self._ax.twinx()

            ymax = r + 1 if include_nan else r
            self._mask_ax.set_ylim(-1, ymax + 1)

            # Add labels to the axis if mask_flags is provided
            ticks = []
            labels = []

            if include_nan:
                ticks.append(0)
                labels.append('NAN or INF')

            if mask_flags is not None:
                for i in range(r + 1):
                    if i in mask_flags:
                        ticks.append(i + 1 if include_nan else i)
                        labels.append(mask_flags[i])

            if len(ticks) > 0:
                self._mask_ax.set_yticks(ticks, labels)
                self._mask_ax.tick_params(axis='y', which='both', **styles.mask_label_font())

        return self._mask_ax, r

    def get_corr_axis(self):
        """
        Get the axis for plotting the flux correction function.

        Returns
        -------
        matplotlib.axes.Axes
            Axis for plotting the flux correction function.
        """

        if self._corr_ax is None:
            self._corr_ax = self._ax.twinx()

            # Remove ticks and labels and the even the axis lines
            self._corr_ax.set_yticks([])
            self._corr_ax.set_ylabel('')
            for spine in self._corr_ax.spines.values():
                spine.set_visible(False)

        return self._corr_ax

    def plot_zero_line(self):
        """
        Draw a horizontal line at zero to guide the eye. The line is drawn only once, even if
        multiple spectra are plotted.
        """

        if self._zero_line is None:
            style = styles.thin_line(**styles.solid_line(color='black'))
            self._zero_line = self._ax.axhline(0.0, zorder=SpectrumPlot.Z_ORDER_MODEL,
                                               **styles.sanitize_style(**style))

        return self._zero_line

    def plot_spectrum(
            self,
            spectrum, /,
            options = None,
            s = None,
            **kwargs):
        
        """
        Plot a spectrum.

        Parameters
        ----------
        spectrum : Spectrum
            A spectrum object to plot with at least the wave and flux attributes set.
        options : SpectrumPlotOptions, optional
            Plotting options for the spectrum. If None, default options are used.
        kwargs : dict
            These are passed to the matplotlib plotting functions.
        """

        options = options if options is not None else self.options

        def apply_slice(vector):
            if s is not None:
                if isinstance(vector, list):
                    return [v[s] if v is not None else None for v in vector]
                else:
                    return vector[s] if vector is not None else None
            else:
                return vector
            
        def safe_plot(wave, value, mask, ax=None, **kwargs):
            # Only plot if there are unmasked pixels, otherwise plot limits
            # would be set to weird values

            ax = ax if ax is not None else self._ax

            x = apply_slice(wave)
            if mask is not None:
                y = apply_slice(np.where(mask, value, np.nan))
            else:
                y = apply_slice(value)

            if np.any(~np.isnan(x) & ~np.isinf(x) & ~np.isnan(y) & ~np.isinf(y)):
                return self.plot(ax, x, y, **kwargs)
            else: 
                return None
            
        def plot_residual(residual):
            # Plot everything in gray first, then the unmasked pixels in color, the same
            # way as the flux is plotted
            l = safe_plot(vectors.wave[wave_mask],
                          residual[wave_mask],
                          None,
                          zorder=SpectrumPlot.Z_ORDER_MASKED_FLUX,
                          **styles.alpha_line(**styles.lightgray_line(**style)))
            
            l2 = safe_plot(vectors.wave[wave_mask],
                           residual[wave_mask],
                           mask[wave_mask],
                           zorder=SpectrumPlot.Z_ORDER_FLUX,
                           **styles.alpha_line(**style))
            
            return l2 if l2 is not None else l

        style = styles.extra_thin_line(**styles.solid_line(**kwargs))

        vectors = self._get_vectors(
            spectrum,
            apply_flux_corr = options.apply_flux_corr,
            match_flux = options.match_flux,
            normalize_cont = options.normalize_cont,
            mask_bits = options.mask_bits)
        wave_mask = self._get_wave_mask(spectrum, options.wlim)
        
        # Apply wavelength mask to the spectrum mask
        if vectors.plot_mask is not None:
            mask = vectors.plot_mask & wave_mask
        else:
            mask = wave_mask
            
        if np.size(apply_slice(vectors.wave)) == 0:
            return None 

        m = None
        l = None
        ss = style

        scale_to_flux = []
        scale_to_err = []
        scale_to_line = []
        scale_to_residual = []
    
        if options.plot_flux and vectors.flux is not None:
            scale_to_flux.append(vectors.flux)

            # First iteration: plot everything in gray if plotting mask is requested
            # Second iteration: plot unmasked pixels in color
            for i in range(2):
                if i == 0 and mask is not None:
                    ss = styles.lightgray_line(**style)
                    zorder = SpectrumPlot.Z_ORDER_MASKED_FLUX
                    m = None
                elif i == 0:
                    # No mask, continue with plotting unmasked spectrum
                    continue
                elif i == 1:
                    ss = style
                    zorder = SpectrumPlot.Z_ORDER_FLUX
                    m = mask[wave_mask] if mask is not None else None
                else:
                    raise NotImplementedError()

                l = safe_plot(vectors.wave[wave_mask],
                              vectors.flux[wave_mask],
                              m,
                              zorder=zorder,
                              **styles.alpha_line(**ss))

        # Plot flux error
        if options.plot_flux_err and vectors.flux_err is not None:
            scale_to_err.append(vectors.flux_err)

            l2 = safe_plot(vectors.wave[wave_mask],
                           vectors.flux_err[wave_mask],
                           None,
                           zorder=SpectrumPlot.Z_ORDER_FLUX_ERR,
                           **styles.alpha_line(**styles.blue_line(**style)))
            l = l if l is not None else l2

        # Plot flux correction vector
        if options.plot_flux_corr and vectors.flux_corr is not None:
            # scale_to_flux.append(vectors.flux_corr)

            l2 = safe_plot(vectors.wave[wave_mask],
                           vectors.flux_corr[wave_mask],
                           None,
                           ax=self.get_corr_axis(),
                           zorder=SpectrumPlot.Z_ORDER_MODEL,
                           **styles.green_line(**style))
            l = l if l is not None else l2

        # Plot flux model
        if options.plot_flux_model and vectors.flux_model is not None:
            scale_to_flux.append(vectors.flux_model)

            l2 = safe_plot(vectors.wave[wave_mask],
                           vectors.flux_model[wave_mask],
                           None,
                           zorder=SpectrumPlot.Z_ORDER_MODEL,
                           **styles.red_line(**style))
            l = l if l is not None else l2

        # Plot flux residual
        if options.plot_flux_residual and vectors.flux_residual is not None:
            scale_to_residual.append(vectors.flux_residual)
            self.plot_zero_line()

            l2 = plot_residual(vectors.flux_residual)
            l = l if l is not None else l2

        # Plot line
        if options.plot_line and vectors.line is not None:
            scale_to_line.append(vectors.line)

            # First iteration: plot masked pixels in gray if mask exists
            # Second iteration: plot unmasked pixels in color
            for i in range(2):
                if i == 0 and mask is not None:
                    ss = styles.darkgray_line(**style)
                    zorder = SpectrumPlot.Z_ORDER_MASKED_FLUX
                    mm = None
                elif i == 0:
                    # No mask, continue to plotting unmasked line
                    continue
                elif i == 1:
                    ss = style
                    zorder = SpectrumPlot.Z_ORDER_FLUX
                    mm = mask[wave_mask] if mask is not None else None
                else:
                    raise NotImplementedError()

                l2 = safe_plot(vectors.wave[wave_mask],
                               vectors.line[wave_mask],
                               mm,
                               zorder=zorder,
                               **styles.alpha_line(**ss))
                l = l if l is not None else l2

        # Plot line error
        if options.plot_line_err and vectors.line_err is not None:
            scale_to_err.append(vectors.line_err)

            l2 = safe_plot(vectors.wave[wave_mask],
                           vectors.line_err[wave_mask],
                           None,
                           zorder=SpectrumPlot.Z_ORDER_FLUX_ERR,
                           **styles.alpha_line(**styles.blue_line(**style)))
            l = l if l is not None else l2

        # Plot line model
        if options.plot_line_model and vectors.line_model is not None:
            scale_to_line.append(vectors.line_model)

            l2 = safe_plot(vectors.wave[wave_mask],
                           vectors.line_model[wave_mask],
                           None,
                           zorder=SpectrumPlot.Z_ORDER_MODEL,
                           **styles.red_line(**style))
            l = l if l is not None else l2

        # Plot line residual
        if options.plot_line_residual and vectors.line_residual is not None:
            scale_to_residual.append(vectors.line_residual)
            self.plot_zero_line()

            l2 = plot_residual(vectors.line_residual)
            l = l if l is not None else l2

        # Plot continuum
        if options.plot_cont and vectors.cont is not None:
            scale_to_flux.append(vectors.cont)

            l2 = safe_plot(vectors.wave[wave_mask],
                           vectors.cont[wave_mask],
                           None,
                           zorder=SpectrumPlot.Z_ORDER_MODEL,
                           **styles.red_line(**style))
            l = l if l is not None else l2

        if options.plot_mask or options.plot_nan:
            # Create a secondary axis for the mask on the right
            mask_ax, mask_r = self.__get_mask_axis(vectors.bit_mask, vectors.mask_flags, options.plot_nan)

        # Plot the mask bits
        if options.plot_mask and vectors.bit_mask is not None:
            for i in range(mask_r + 1):
                mm = np.where(vectors.bit_mask & (1 << i), i, np.nan)
                if options.plot_nan:
                    mm += 1
                self.plot(mask_ax,
                          vectors.wave[wave_mask],
                          mm[wave_mask],
                          zorder=SpectrumPlot.Z_ORDER_MASK,
                          **styles.mask_line(**styles.solid_line()))

        # Plot where the flux is NaN or infinite
        if options.plot_nan and vectors.flux is not None:
            # TODO: what if we don't plot the mask?)
            mm = np.where(np.isnan(vectors.flux) | np.isinf(vectors.flux), 0, np.nan)
            self.plot(mask_ax,
                      vectors.wave[wave_mask],
                      mm[wave_mask],
                      zorder=SpectrumPlot.Z_ORDER_MASK,
                      **styles.blue_line(**styles.solid_line(**ss)))

        # Calculate the limits
        m = mask

        # If there is data that's not masked, calculate the limits based on it
        if m is None or np.sum(m) > 0:
            wmin, wmax, fmin, fmax = self._get_limits(
                apply_slice(vectors.wave),
                apply_slice(mask),
                scale_to_flux = apply_slice(scale_to_flux),
                scale_to_err = apply_slice(scale_to_err),
                scale_to_line = apply_slice(scale_to_line),
                scale_to_residual = apply_slice(scale_to_residual))
        else:
            wmin, wmax, fmin, fmax = None, None, None, None

        # Print the SNR
        if options.print_snr and vectors.snr is not None:
            self.text(self._ax, vectors.wave.mean(), 0.3 * (fmax - fmin),
                      f'S/N = {vectors.snr:0.2f}',
                      horizontalalignment='center',
                      verticalalignment='top',
                      fontsize=8)

        # Set limits
        if options.auto_limits:
            if np.sum(m) == 0:
                # The entire spectrum is masked
                self.update_limits(0, (None, None))
                self.update_limits(1, (None, None))
            else:
                # Update min and max
                self.update_limits(0, (wmin, wmax))
                self.update_limits(1, (fmin, fmax))

        self.apply()

        return l
        
    def shade_wave_ranges(self, ranges, **kwargs):
        # Shade the masked regions

        style = styles.red_shade(**kwargs)

        if ranges is not None:
            for (wmin, wmax) in ranges:
                wmin = Spectrum._wave_in_unit(wmin, self.axes[0].unit)
                wmax = Spectrum._wave_in_unit(wmax, self.axes[0].unit)
                self._ax.axvspan(wmin, wmax, zorder=SpectrumPlot.Z_ORDER_SHADE, **style)