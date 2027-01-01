from .diagramaxis import DiagramAxis

class FluxAxis(DiagramAxis):
    def __init__(self, unit, limits=None, orig=None):
        super().__init__(limits=limits, orig=orig)

        if not isinstance(orig, FluxAxis):
            self.__unit = unit
        else:
            self.__unit = unit or orig.__unit

        if self.__unit == 'nJy':
            self.label = r'$F_\nu$ [nJy]'
        elif self.__unit in [ 'fnu', 'erg s-1 cm-2 Hz-1' ]:
            self.label = r'$F_\nu$ [erg s$^{-1}$ cm$^{-2}$ Hz$^{-1}$]'
        elif self.__unit in [ 'flam', 'erg s-1 cm-2 A-1', 'cgs_A']:
            self.label = r'$F_\lambda$ [erg s$^{-1}$ cm$^{-2}$ $\AA^{-1}$]'
        elif self.__unit == 'ADU':
            self.label = r'$F$ [ADU]'
        elif self.__unit == 'normalized':
            # Continuum-normalized flux has no unit. The flux is stored as F_lambda but the ratio would be
            # the same for F_nu.
            self.label = r'$F_\lambda / F_\mathrm{c}$'
        else:
            raise NotImplementedError()

        self._validate()

    def _validate(self):
        pass

    def __get_unit(self):
        return self.__unit

    unit = property(__get_unit)