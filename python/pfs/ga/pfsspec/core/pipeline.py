import numpy as np
from scipy.interpolate import interp1d

from .sampling import Parameter
from .physics import Physics
from .pfsobject import PfsObject
from .spectrum import Spectrum
from .obsmod.psf import GaussPsf, LogWaveGaussPsf, PcaPsf
from .obsmod.resampling import Binning, Interp1dResampler, FluxConservingResampler

class Pipeline(PfsObject):
    """
    Implements a basic spectrum processing pipeline with minimum functionality
    to redshift, convolve, resample and normalize spectra. These are intended to
    perform basic operations during model spectrum import and not to simulate
    observations.
    """

    def __init__(self, orig=None):
        super().__init__(orig=orig)

        if not isinstance(orig, Pipeline):
            self.skip_stage = []                # Skip stages of the pipeline

            self.restframe = False          # When true, use value from spectra to convert to restframe
            self.redshift = None            # When true, use value from spectra to shift to certain redshift,
                                            # when value, use value to redshift spectrum to
            self.conv = None                # Convolution method
            self.conv_sigma = None          # Gaussian convolution sigma in wavelength units
            self.conv_fwhm = None           # Gaussian convolution FWHM in wavelength units
            self.conv_resolution = None     # Convolution to a given resolution
            self.conv_gauss = None

            self.psf = None                 # PSF to be used for convolution
            self.psf_initialized = False    # Set to true once the PSF is initialized for the first spectrum
            
            self.wave = None                # When set, resample to this grid
            self.wave_edges = None
            self.wave_lin = False
            self.wave_log = False
            self.wave_bins = None
            self.wave_binsize = None        # When set, use this binsize to determine number of bins
            self.wave_resolution = None     # When set, use this resolution to determine binsize
            self.wave_align = None          # Align center by default
            self.wave_to_air = False        # When true, convert vacuum to air wavelengths
            self.wave_to_vac = False        # When true, convert air to vacuum wavelengths
            
            self.wave_resampler = FluxConservingResampler()

            self.norm = None                # Post process normalization method
            self.norm_wave = None           # Post process normalization wavelength range
        else:
            self.skip_stage = orig.skip_stage

            self.restframe = orig.restframe
            self.redshift = orig.redshift

            self.conv_sigma = orig.conv_sigma
            self.conv_fwhm = orig.conv_fwhm
            self.conv_resolution = orig.conv_resolution
            self.conv_gauss = orig.conv_gauss

            self.psf = orig.psf
            self.psf_initialized = orig.psf_initialized

            self.wave = orig.wave
            self.wave_edges = orig.wave_edges
            self.wave_lin = orig.wave_lin
            self.wave_log = orig.wave_log
            self.wave_bins = orig.wave_bins
            self.wave_binsize = orig.wave_binsize
            self.wave_resolution = orig.wave_resolution
            self.wave_align = orig.wave_align
            self.wave_to_air = orig.wave_to_air
            self.wave_to_vac = orig.wave_to_vac
            
            self.wave_resampler = orig.wave_resampler
            
            self.norm = orig.norm
            self.norm_wave = orig.norm_wave

    def add_args(self, parser):
        parser.add_argument('--skip-stage', type=int, nargs='*', default=[], help='Skip stages of the pipeline.\n')

        parser.add_argument('--restframe', action='store_true', help='Convert to rest-frame.\n')
        parser.add_argument('--conv-sigma', type=float, help='Gaussian convolution sigma in AA.\n')
        parser.add_argument('--conv-fwhm', type=float, help='Gaussian convolution FWHM in AA.\n')
        parser.add_argument('--conv-resolution', type=float, help='Gaussian convolution to resolution.\n')
        parser.add_argument('--conv-gauss', type=str, help='Convolve using a Gauss PSF file.\n')

        parser.add_argument('--wave', type=float, nargs=2, default=None, help='Wavelength range.\n')
        parser.add_argument('--wave-bins', type=int, help='Number of wavelength bins.\n')
        parser.add_argument('--wave-binsize', type=float, help='Wavelength bin size.\n')
        parser.add_argument('--wave-lin', action='store_true', help='Linear wavelength binning.\n')
        parser.add_argument('--wave-log', action='store_true', help='Logarithmic wavelength binning.\n')

        parser.add_argument('--wave-resolution', type=float, help='When logarithmic binning is used, set binsize from resolution.\n')
        parser.add_argument('--wave-align', type=str, choices=['edges', 'center'], help='Align edge or center.\n')
        parser.add_argument('--wave-to-air', action='store_true', help='Convert wavelengths to air.\n')
        parser.add_argument('--wave-to-vac', action='store_true', help='Convert wavelengths to vacuum.\n')
        
        parser.add_argument('--wave-resampler', type=str, default='rebin', choices=['interp', 'rebin'], help='Flux resampler.\n')

        parser.add_argument('--norm', type=str, default=None, help='Normalization method\n')
        parser.add_argument('--norm-wave', type=float, nargs=2, default=[4200, 6500], help='Normalization method\n')

    def init_from_args(self, config, args, sampler=None):
        self.skip_stage = self.get_arg('skip_stage', self.skip_stage, args)

        self.restframe = self.get_arg('restframe', self.restframe, args)
            
        self.conv_sigma = self.get_arg('conv_sigma', self.conv_sigma, args)
        self.conv_fwhm = self.get_arg('conv_fwhm', self.conv_fwhm, args)
        self.conv_resolution = self.get_arg('conv_resolution', self.conv_resolution, args)
        self.conv_gauss = self.get_arg('conv_gauss', self.conv_gauss, args)

        # If only wave limits are specified, the input grid will be truncated
        # If the number of bins are specified as well, resampling will be done
        self.wave = self.get_arg('wave', self.wave, args)
        self.wave_bins = self.get_arg('wave_bins', self.wave_bins, args)
        self.wave_binsize = self.get_arg('wave_binsize', self.wave_binsize, args)
        self.wave_lin = self.get_arg('wave_lin', self.wave_lin, args)
        self.wave_log = self.get_arg('wave_log', self.wave_log, args)
        self.wave_resolution = self.get_arg('wave_resolution', self.wave_resolution, args)
        self.wave_align = self.get_arg('wave_align', self.wave_align, args)
        self.wave_to_air = self.get_arg('wave_to_air', self.wave_to_air, args)
        self.wave_to_vac = self.get_arg('wave_to_vac', self.wave_to_vac, args)

        # Resampling is on, calculate the grid
        if self.wave is not None:
            self.wave, self.wave_edges, _ = self.get_wave_grid()

        resampler = self.get_arg('wave_resampler', None, args)
        if resampler == 'interp':
            self.wave_resampler = Interp1dResampler()
        elif resampler == 'rebin' or resampler is None:
            self.wave_resampler = FluxConservingResampler()
        else:
            raise NotImplementedError()
        
        self.norm = self.get_arg('norm', self.norm, args)
        self.norm_wave = self.get_arg('norm_wave', self.norm_wave, args)

    def init_sampler_parameters(self, sampler):
        """
        Initialize additional axes (parameters) that will be sampled.
        """

        sampler.add_parameter(Parameter('z'))
        sampler.add_parameter(Parameter('rv'))
      
    def is_constant_wave(self):
        # Returns true when the wavelength grid is the same for all processed spectra
        return not self.restframe and self.redshift is None

    def get_wave(self, spec: Spectrum = None, **kwargs):
        """
        Return the output wavelength grid. If resampling, the final grid is returned.
        """

        if isinstance(self.wave, np.ndarray):
            # self.wave is set to an array, resampling at the end of the pipeline
            return self.wave, self.wave_edges, None
        elif spec is not None:
            # a spectrum is passed in, take wave grid from it
            return self.get_wave_spec(spec, **kwargs)
        else:
            raise Exception('Wavelength grid cannot be determined. Define binning on the command line or use a pipeline which defines a detector.')
        
    def get_wave_count(self, spec=None, **kwargs):
        """
        Return the length of the output wavelength grid. If resampling, the length of the
        final grid is returned.
        """

        if isinstance(self.wave, np.ndarray):
            return self.wave.shape[0]
        elif spec is not None:
            centers, _ = self.get_wave_spec(spec, **kwargs)
            return centers.shape[0]
        else:
            raise Exception('Wavelength grid cannot be determined. Define binning on the command line or use a pipeline which defines a detector.')

    def get_wave_grid(self):
        if self.wave_lin and self.wave_log:
            raise ValueError("Only one of --wave-lin and --wave-log must be specified.")
        
        if (self.wave_lin or self.wave_log) and (self.wave is None or \
                                                 self.wave_bins is None and \
                                                 self.wave_binsize is None and \
                                                 self.wave_resolution is None):
            
            raise ValueError("--wave and --wave-bins must be specified when --wave-lin or --wave-log is set.")
        
        if self.wave_bins is not None and not self.wave_lin and not self.wave_log:
            raise ValueError("--wave-lin or --wave-log must be specified when --wave-bin is set.")

        if self.wave_log and self.wave_resolution is not None and self.wave_bins is not None:
            raise ValueError("Only one of --wave-bins and --wave-resolution must be specified when --wave-log is set.")

        if self.wave_log and self.wave_resolution is not None:
            wave, wave_edges = Binning.generate_wave_bins(
                self.wave[0], self.wave[1],
                binning='log',
                resolution=self.wave_resolution,
                align=self.wave_align)
        elif self.wave_log or self.wave_lin:
            wave, wave_edges = Binning.generate_wave_bins(
                self.wave[0], self.wave[1],
                nbins=self.wave_bins,
                binsize=self.wave_binsize,
                binning='lin' if self.wave_lin else 'log',
                align=self.wave_align)
        else:
            raise ValueError("No wavelength limits are specified.")

        return wave, np.stack([wave_edges[:-1], wave_edges[1:]]), None
    
    def get_wave_spec(self, spec, **kwargs):
        # Take the grid from the spectrum but limit it to the range
        if spec.wave is not None and spec.wave_edges is not None:
            pass
        elif spec.wave is not None:
            pass
        else:
            raise ValueError("Spectrum does not specify a wave grid.")

        # TODO: implement logic to restframe/redshift grid and then truncate to limit
        raise NotImplementedError()

    def run(self, spec, **kwargs):
        self.run_step_restframe(spec, **kwargs)
        self.run_step_redshift(spec, **kwargs)
        self.run_step_convolution(spec, **kwargs)
        self.run_step_air_vacuum(spec, **kwargs)
        self.run_step_resample(spec, **kwargs)
        self.run_step_normalize(spec, **kwargs)

    def run_step_restframe(self, spec: Spectrum, **kwargs):
        # If the spectrum is already redshifted, convert it to restframe
        spec.set_restframe()

    def run_step_redshift(self, spec: Spectrum, **kwargs):
        if self.is_arg('rv', kwargs):
            rv = self.get_arg('rv', None, kwargs)
            z = Physics.vel_to_z(rv)
        elif self.is_arg('z', kwargs):
            z = self.get_arg('z', None, kwargs)
        elif self.is_arg('redshift', kwargs):
            z = self.get_arg('redshift', None, kwargs)
        else:
            z = None

        if z is not None and not np.isnan(z) and z != 0.0:
            spec.apply_redshift(z)

    def run_step_air_vacuum(self, spec, **kwargs):
        if self.wave_to_air and not self.wave_to_vac:
            spec.vac_to_air()
        elif self.wave_to_vac and not self.wave_to_air:
            spec.air_to_vac()
        elif self.wave_to_air and self.wave_to_vac:
            raise ValueError("Both wave_to_air and wave_to_vac cannot be true.")

    def run_step_resample(self, spec, **kwargs):
        if self.wave is not None:
            wave, wave_edges, _ = self.get_wave()
            spec.apply_resampler(self.wave_resampler, wave, wave_edges)

            if self.wave_lin or self.wave_log:
                spec.is_wave_regular = True
                spec.is_wave_lin = self.wave_lin
                spec.is_wave_log = self.wave_log

    #region Convolution

    def init_psf(self, spec):

        # TODO: how do we know that the wave vector is constant?

        psf = None

        if self.conv_sigma is not None:
            psf = GaussPsf(sigma=self.conv_sigma)
        elif self.conv_fwhm is not None:
            sigma = self.conv_fwhm / (2 * np.sqrt(2 * np.log(2)))
            psf = GaussPsf(sigma=sigma)
        elif self.conv_resolution is not None and spec.is_wave_log:
            # The kernel is the same for every pixel when the binning is logarithmic,
            # no need for the PCA
            self.psf = LogWaveGaussPsf(R=self.conv_resolution)
        elif self.conv_resolution is not None:
            # Create an interpolated gauss kernel to degrade resolution
            # take resolution from the spectrum
            def sigma_R(wave, R):
                fwhm = wave / R
                return fwhm / (2 * np.sqrt(2 * np.log(2)))
            wave = self.wave[::100]
            sigma = sigma_R(wave, self.conv_resolution)
            psf = GaussPsf(wave=wave, sigma=sigma)
        elif self.conv_gauss is not None:
            # Load tabulated kernel file from disk
            psf = GaussPsf(reuse_kernel=False)
            psf.load(self.conv_gauss, format='h5')

            # Calculate kernel sigma from target sigma
            if spec.resolution is not None:
                input_dlam = psf.wave / spec.resolution
                input_sigma = input_dlam / (2 * np.sqrt(2 * np.log(2)))
                # Calculate kernel sigma
                psf.sigma = np.sqrt(psf.sigma**2 - input_sigma**2)
                psf.init_ip()

        # Precompute PCA for faster convolution
        if psf is not None:
            size = psf.get_optimal_size(spec.wave)
            self.psf = PcaPsf.from_psf(psf, spec.wave, size=size, truncate=5)

    def run_step_convolution(self, spec, **kwargs):
        if not self.psf_initialized:
            self.init_psf(spec)
            self.psf_initialized = True

        # Convolve with a PSF
        if self.psf is not None:
            spec.convolve_psf(self.psf)

    #endregion

    def run_step_normalize(self, spec, **kwargs):
        # TODO: rewrite these to classes?
        # Normalization in wavelength range overrides previous normalization
        wave = self.norm_wave or (spec.wave[0], spec.wave[-1])
        if self.norm == 'none':
            pass
        elif self.norm == 'median':
            spec.normalize_in([wave], np.median, value=0.5)
        elif self.norm == 'mean':
            spec.normalize_in([wave], np.mean, value=0.5)
        elif self.norm == 'integral':
            # TODO: This is not integral flux but sum of flux only!
            #       It only works when binning is linear       
            spec.normalize_in([wave], np.sum, value=1.0)
        elif self.norm is not None:
            raise NotImplementedError()

    def set_if_valid_param(self, spec, name, **kwargs):
        if name in kwargs and kwargs[name] is not None and not np.isnan(kwargs[name]):
            setattr(spec, name, kwargs[name])