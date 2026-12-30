"""Render the four manuscript figures and all seven supplemental figures."""

import matplotlib as mpl
import matplotlib.pyplot as plt
from plot_friction import friction
from plot_method import method
from plot_observables import observables
from plot_style import RESULTS, STYLE
from plot_vacf import vacf_panel
from plot_water import gradient, temperature
from supplementary import SUPP_STYLE, SUPPLEMENTARY


def main():
    output = RESULTS / "figures"
    output.mkdir(parents=True, exist_ok=True)
    panels = [
        ("prl_method", method),
        ("water_gradient", gradient),
        ("prl_observables", observables),
        ("water_temperature", temperature),
        ("prl_friction", friction),
        ("liquid_water_vacf_2ps", vacf_panel),
    ]
    for figures, style, dpi in [(panels, STYLE, 200), (SUPPLEMENTARY, SUPP_STYLE, 300)]:
        for name, draw in figures:
            with mpl.rc_context(style):
                if draw is vacf_panel:
                    mpl.rcParams["path.simplify"] = False
                fig = draw()
                for ext in ("pdf", "svg"):
                    fig.savefig(output / f"{name}.{ext}", dpi=dpi)
                plt.close(fig)
            print(output / f"{name}.pdf")


if __name__ == "__main__":
    main()
