"""Check the optional plotting dependency in a fresh Python interpreter."""

import subprocess
import sys
from textwrap import dedent


def test_core_runs_without_matplotlib_and_plot_explains_installation():
    script = dedent(
        """
        import importlib
        import sys
        from importlib.abc import MetaPathFinder
        from pkgutil import walk_packages

        attempts = []

        class NoMatplotlib(MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                if fullname.split(".")[0] == "matplotlib":
                    attempts.append(fullname)
                    raise ModuleNotFoundError("matplotlib unavailable", name=fullname)

        sys.meta_path.insert(0, NoMatplotlib())
        import pyqcc
        from pyqcc.plotting import plot_control_chart

        for module in walk_packages(pyqcc.__path__, pyqcc.__name__ + "."):
            importlib.import_module(module.name)
        result = pyqcc.xbar([[1, 3], [4, 6]])
        assert result.statistics == (2.0, 5.0)
        capability = pyqcc.process_capability(result, [0, 7])
        smooth = pyqcc.ewma([1, 2, 4])
        sums = pyqcc.cusum([2, 3, 4])
        counts = pyqcc.u([1, 2, 3], sizes=[10, 20, 30])
        waits = pyqcc.qcc([2, 3, 6], type="g", confidence_level=0.95)
        assert "g control chart" in pyqcc.format_summary(waits)
        check = pyqcc.overdispersion_test([1, 4, 7])
        assert "poisson" in pyqcc.format_summary(check)
        assert pyqcc.stats_g([2, 3, 4]).center == 3
        t2 = pyqcc.mqcc([[1, 2], [3, 4], [2, 5], [4, 1], [0, 2]])
        region = pyqcc.ellipse_chart(t2, ngrid=12)
        oc = pyqcc.oc_curves(result, n=[2, 4])
        table = pyqcc.pareto_analysis({"scratch": 3, "chip": 2})
        for fitted in (t2, region, oc, table):
            assert pyqcc.format_summary(fitted)
        assert not attempts
        assert not any(m.split(".")[0] == "matplotlib" for m in sys.modules)

        for render, fitted in ((plot_control_chart, counts), (plot_control_chart, waits),
                              (pyqcc.plot_capability, capability),
                              (pyqcc.plot_ewma, smooth), (pyqcc.plot_cusum, sums),
                              (pyqcc.plot_mqcc, t2), (pyqcc.plot_ellipse, region),
                              (pyqcc.plot_oc_curves, oc), (pyqcc.plot_pareto, table)):
            try:
                render(fitted)
            except ImportError as exc:
                assert "pyqcc[plot]" in str(exc), str(exc)
            else:
                raise AssertionError("Expected ImportError when matplotlib is missing")
        assert attempts
        """
    )
    subprocess.run([sys.executable, "-I", "-c", script], check=True)
