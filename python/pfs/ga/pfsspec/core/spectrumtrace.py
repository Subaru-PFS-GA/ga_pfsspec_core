import os
import textwrap
import numpy as np

from pfs.ga.pfsspec.core.plotting import (
    SpectrumPlot, SpectrumPlotOptions, SpecAxis, FluxAxis
)
from pfs.ga.pfsspec.core.util.plot import format_value_error

class SpectrumTrace():
    """
    Mixin to provide trace functionality to Spectrum processing trace objects.
    """

    # Notation of the parameters on the plots, in the order of printing
    PARAM_LABELS = {
        'T_eff': r'$T_\mathrm{eff}$',
        'log_g': r'$\log g$',
        'M_H': r'[M/H]',
        'Fe_H': r'[Fe/H]',
        'a_M': r'[$\alpha$/M]',
        'C': r'C',                          # Carbon parameter of the GK2025 grid, this is not [C/M]
        'C_M': r'[C/M]',
        'O_M': r'[O/M]',
        'ebv': r'$E(B-V)$',
        'v_los': r'$v_\mathrm{los}$',
    }

    # Units of the parameters on the plots, parameters not listed here have no unit
    PARAM_UNITS = {
        'T_eff': r'K',
        'v_los': r'km/s',
    }

    def __init__(self):
        self.wave_axis_unit = 'nm'
        self.flux_axis_unit = 'nJy'         # Only for calibrated flux, otherwise ADU, or no unit when normalized

    def add_args(self, config, parser):
        pass

    def init_from_args(self, script, config, args):
        self.wave_axis_unit = args.get('wave_axis_unit', self.wave_axis_unit)
        self.flux_axis_unit = args.get('flux_axis_unit', self.flux_axis_unit)

    def _get_param_label(self, name):
        """
        Return the notation of a parameter to be used on the plots, or its name if there is none defined.
        """

        return SpectrumTrace.PARAM_LABELS.get(name, name)

    def _get_param_axis_label(self, name):
        """
        Return the notation of a parameter with its unit, if there is any, to be used as an axis label.
        """

        label = self._get_param_label(name)
        return f'{label} [{SpectrumTrace.PARAM_UNITS[name]}]' if name in SpectrumTrace.PARAM_UNITS else label

    def _format_param(self, name, value, err=None):
        """
        Format the best fit value of a parameter for printing, with its notation, error and unit.
        """

        text = f'{self._get_param_label(name)} = ${format_value_error(value, err)}$'
        return f'{text} {SpectrumTrace.PARAM_UNITS[name]}' if name in SpectrumTrace.PARAM_UNITS else text

    def _get_param_color(self, flags):
        """
        Return the color to print a parameter with, red if there are any flags raised for it.
        """

        return 'red' if flags else 'black'

    def _format_params(self, params_fit, params_err=None, params_flags=None, ncols=4):
        """
        Format the best fit parameters for printing, `ncols` parameters in each line. Parameters with
        flags are printed in red.
        """

        params_err = params_err if params_err is not None else {}
        params_flags = params_flags if params_flags is not None else {}

        # Parameters without a defined notation come last
        names = [ p for p in SpectrumTrace.PARAM_LABELS if p in params_fit ]
        names += [ p for p in params_fit if p not in SpectrumTrace.PARAM_LABELS ]

        lines = []
        for i, p in enumerate(names):
            if i % ncols == 0:
                lines.append([])
            else:
                lines[-1].append((',  ', 'black'))
            lines[-1].append((
                self._format_param(p, params_fit[p], params_err.get(p)),
                self._get_param_color(params_flags.get(p))
            ))

        return lines

    def _format_flags(self, flags, width=85):
        """
        Format the names of the flags for printing, in multiple lines if longer than `width` characters.
        """

        return textwrap.wrap('Flags: ' + (', '.join(flags) if len(flags) > 0 else 'OK'), width=width)

    def _get_subtitle(self, spectra, options):
        """
        Return the lines to be printed under the title of the page: the best fit parameters and the flags,
        from the first spectrum which has them.
        """

        if options.print_params:
            for s in spectra:
                if s is not None and s.params_fit is not None:
                    lines = self._format_params(s.params_fit, s.params_err, s.params_flags)
                    if s.fit_flags is not None:
                        lines += self._format_flags(s.fit_flags)
                    return lines

        return None

    def _plot_spectrum(
            self,
            key,
            arm=None,
            spectrum = None,
            template = None,
            plot_spectrum = True,
            plot_template = True,
            plot_residual = True,
            options = None,
            wave_include = None,
            wave_exclude = None,
            title = None,
            page_options=None,
            **kwargs):

        # TODO: remove args plot_spectrum etc.
        #       check calls in tempfittrace and update
        
        """
        Plot a single spectrum, optinally along with a template.
        """

        options = SpectrumPlotOptions.fluxed_spectrum().merge(options)

        f = self.get_diagram_page(key, 1, 1, 1,
                                  title=title,
                                  subtitle=self._get_subtitle([ spectrum ], options),
                                  page_options=page_options)

        # By default, assume calibrated flux
        options.flux_calibrated = True
        for s in [spectrum, template]:
            if s is not None and not SpectrumPlot.is_flux_calibrated(s, options):
                options.flux_calibrated = False
        
        p, ax = self.__create_spectrum_plot(f, 0, 0, 0, spectrum, options=options)

        if plot_spectrum and spectrum is not None:
            self.__plot_spectrum_impl(p, arm,  spectrum,
                                      options = options)
            
        if plot_template and template is not None:
            raise NotImplementedError("Template plotting is deprecated")
            self.__plot_template_impl(
                p, arm,
                template,
                options = SpectrumPlotOptions(
                    orig = options,
                    plot_flux = False,
                    plot_flux_err = False,
                    plot_flux_model = True,
                ),
                **kwargs)
            
        if plot_residual and spectrum is not None and template is not None:
            raise NotImplementedError("Residual plotting is deprecated")
            self.__plot_residual_impl(p, arm,
                                      spectrum, template,
                                      apply_flux_corr,
                                      normalize_cont,
                                      plot_mask, mask_bits,
                                      wlim, auto_limits)

        # TODO: Add SNR, exp time, obs date
        if spectrum is not None:
            p.title = spectrum.get_name()
        elif template is not None:
            p.title = template.get_name()

        if wave_include is not None:
            p.shade_wave_ranges(wave_include, facecolor='green')

        if wave_exclude is not None:
            p.shade_wave_ranges(wave_exclude, facecolor='red')

        p.apply()

        f.match_limits()
        
    def _plot_spectra(
            self,
            key,
            spectra = None,
            options = None,
            wave_include = None,
            wave_exclude = None,
            title = None,
            single_plot = False,
            nrows=4,
            ncols=1,
            page_options=None,
            **kwargs):
        
        """
        Plot a set of spectra, each in its own plot arranged in a grid format.

        Parameters
        ----------
        key : str
            Key to identify the diagram page.
        spectra : dict of Spectrum or dict of list of Spectrum
            Dictionary of spectra, where the keys are the arms and the values are the spectra.
        options : SpectrumPlotOptions
            Options for plotting the spectra.
        wave_include : list of list of float
            List of wavelength ranges to include in the mask. Will be plotted as shaded regions.
        wave_exclude : list of list of float
            List of wavelength ranges to exclude from the mask. Will be plotted as shaded regions.
        title : str
            Title of the diagram.
        single_plot : bool
            Whether to plot all spectra in a single plot.
        nrows : int
            Number of rows in the grid.
        ncols : int
            Number of columns in the grid.
        page_options : dict
            Options for the diagram page.
        """

        options = SpectrumPlotOptions.fluxed_spectrum().merge(options)

        def get_plot(p):
            if p is None:
                options.flux_calibrated = SpectrumPlot.is_flux_calibrated(spectrum, options)
                p, ax = self.__create_spectrum_plot(f, j, k, l, spectrum, options=options)
                
            return p
        
        # Total number of exposures
        nexp = np.max([ len(spectra[arm]) for arm in spectra.keys() ])

        if single_plot:
            npages = 1
        else:
            npages = int(np.ceil(nexp / (ncols * nrows)))

        # Spectra are either dict of lists or dict of dicts
        all_spectra = [ s for arm in spectra
                        for s in (spectra[arm].values() if isinstance(spectra[arm], dict) else spectra[arm]) ]

        f = self.get_diagram_page(key, npages, nrows, ncols,
                                  title=title,
                                  subtitle=self._get_subtitle(all_spectra, options),
                                  page_options=page_options)
        
        if single_plot:
            indexes = nexp * [(0, 0, 0)]
        else:
            indexes = np.ndindex((npages, nrows, ncols))
       
        for i, (j, k, l) in enumerate(indexes):
            if i == nexp:
                break

            p, ax = None, None
            for arm in spectra.keys():
                # Spectra are either dict of lists or dict of dicts
                if spectra is None:
                    spectrum = None
                elif isinstance(spectra[arm], dict):
                    keys = list(sorted(spectra[arm].keys()))
                    if i < len(keys):
                        spectrum = spectra[arm][keys[i]]
                    else:
                        spectrum = None
                elif isinstance(spectra[arm], list):
                    if i < len(spectra[arm]):
                        spectrum = spectra[arm][i]
                    else:
                        spectrum = None
                else:
                    raise NotImplementedError()
                                
                # Initialize the plot when plotting the first spectrum
                if spectrum is not None:
                    p = get_plot(p)

                    self.__plot_spectrum_impl(
                        p, arm, spectrum,
                        options = options,
                        **kwargs)
                    
                    p.title = spectrum.get_name()

            if p is not None:
                if wave_include is not None:
                    p.shade_wave_ranges(wave_include, facecolor='green')

                if wave_exclude is not None:
                    p.shade_wave_ranges(wave_exclude, facecolor='red')

                p.apply()

        f.match_limits()

    def __create_spectrum_plot(
            self,
            f, j, k, l,
            spectrum,
            options = None,
            title = None):
        
        # Uncalibrated flux cannot be converted to physical units and normalized flux has no unit
        if SpectrumPlot.is_flux_normalized(spectrum, options):
            flux_axis_unit = 'normalized'
        elif options.flux_calibrated:
            flux_axis_unit = self.flux_axis_unit
        else:
            flux_axis_unit = 'ADU'

        p = SpectrumPlot(
            diagram_axes = [
                SpecAxis(self.wave_axis_unit),
                FluxAxis(flux_axis_unit)
            ],
            options = options,
            title = title
        )

        ax = f.add_diagram((j, k, l), p)

        return p, ax

    def __plot_spectrum_impl(
            self,
            p,
            arm,
            spectrum,
            options = None,
            s = None,
            **kwargs):
        
        # TODO: define arm color in styles
        if spectrum is not None:
            p.plot_spectrum(
                spectrum,
                options = options,
                s = s,
                **kwargs)

    # TODO: match params of __plot_spectrum_impl
    def __plot_template_impl(self, p, arm,
                             template,
                             apply_flux_corr,
                             normalize_cont,
                             plot_mask, mask_bits,
                             wlim, auto_limits,
                             **kwargs):
        
        if template is not None:
            p.plot_template(template,
                            apply_flux_corr=apply_flux_corr,
                            normalize_cont=normalize_cont,
                            plot_mask=plot_mask, mask_bits=mask_bits,
                            wlim=wlim,
                            **kwargs)

    def __plot_residual_impl(self, p, arm,
                              spectrum, template,
                              apply_flux_correction,
                              normalize_cont,
                              plot_mask, mask_bits,
                              wlim, auto_limits,
                              **kwargs):
        
        if spectrum is not None and template is not None:
            p.plot_residual(spectrum, template,
                            apply_flux_correction=apply_flux_correction,
                            plot_mask=plot_mask, mask_bits=mask_bits,
                            wlim=wlim, auto_limits=auto_limits,
                            **kwargs)

    def _save_spectrum_history(self, filename, spectrum):
        """
        Save the processing history of a spectrum
        """
        if spectrum.history is not None:

            filename = filename.format(id=self.id)

            fn = os.path.join(self.logdir, filename)
            self.make_outdir(fn)
            spectrum.history.save(fn)
