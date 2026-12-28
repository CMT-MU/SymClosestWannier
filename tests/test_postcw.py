"""
postcw (analyzer) on the graphene_pz example, which has no seedname.mmn: the tight-binding optical conductivity.
"""

import os
import shutil

import numpy as np
import pytest

from symclosestwannier.analyzer.analyzer import analyzer
from symclosestwannier.cw.cw_creator import cw_creator
from symclosestwannier.cw.cw_info import _needs_mmn, _needs_uHu
from symclosestwannier.cw.cw_model import CWModel

from conftest import EXAMPLES_DIR
from test_symmetrization import KET_AMN


# ==================================================
def test_postcw_computes_and_writes_the_response(make_case):
    """
    postcw computes the responses before writing them (calc_response was not called), and the tight-binding
    approximation needs no seedname.mmn (it was read for every berry task, and Band always built the position operator).
    """
    seedname = "graphene_pz"
    workdir = make_case(seedname, extra="write_info_data = true\nuse_tb_approximation = true\nverbose = false")
    with open(workdir / f"{seedname}.win", "a") as fp:
        fp.write("\nberry = true\nberry_task = kubo\nberry_kmesh = 6 6 1\nkubo_freq_max = 6.0\nkubo_freq_step = 0.5\n")
        fp.write("kubo_smr_fixed_en_width = 0.2\n")
    assert not (workdir / f"{seedname}.mmn").exists()

    cw_creator(seedname)
    analyzer(seedname)

    data = np.loadtxt(workdir / f"{seedname}-kubo_S_xx.dat")
    # frequencies 0, 0.5, ..., 6.0: kubo_freq_max is included, as in wannier90
    assert data.shape == (13, 3)
    np.testing.assert_allclose(data[:, 0], np.linspace(0.0, 6.0, 13))
    assert np.all(np.isfinite(data))
    assert np.abs(data[:, 2]).max() > 1.0


# ==================================================
def test_postcw_berry_kmesh_defaults_to_kmesh(make_case):
    """
    without berry_kmesh, postcw uses kmesh, as in wannier90 (it used a 1x1x1 mesh).
    """
    seedname = "graphene_pz"
    results = []
    for dirname, mesh in (("explicit", "berry_kmesh = 6 6 1"), ("inherited", "kmesh = 6 6 1")):
        workdir = make_case(
            seedname, extra="write_info_data = true\nuse_tb_approximation = true\nverbose = false", dirname=dirname
        )
        with open(workdir / f"{seedname}.win", "a") as fp:
            fp.write(f"\nberry = true\nberry_task = kubo\n{mesh}\nkubo_freq_max = 6.0\nkubo_freq_step = 0.5\n")
            fp.write("kubo_smr_fixed_en_width = 0.2\n")
        cw_creator(seedname)
        analyzer(seedname)
        results.append(np.loadtxt(workdir / f"{seedname}-kubo_S_xx.dat"))

    assert np.abs(results[0][:, 2]).max() > 1.0  # 0 on a 1x1x1 mesh
    np.testing.assert_allclose(results[1], results[0], rtol=1e-12, atol=0.0)


# ==================================================
def _flags(**kwargs):
    d = dict(
        calc_spreads=False,
        write_mmn=False,
        write_rmn=False,
        write_tb=False,
        tb_position=False,
        berry=False,
        berry_task="",
        use_tb_approximation=False,
        gyrotropic=False,
    )
    d.update(kwargs)
    return d


class _Win:
    def __init__(self, **kwargs):
        for k in ("eval_K", "eval_C", "eval_D", "eval_Dw", "eval_NOA"):
            setattr(self, k, kwargs.get(k, False))


def test_needs_mmn():
    assert not _needs_mmn(_flags())
    assert _needs_mmn(_flags(berry=True, berry_task="ahc"))
    assert not _needs_mmn(_flags(berry=True, berry_task="kubo", use_tb_approximation=True))
    assert _needs_mmn(_flags(write_tb=True))
    assert not _needs_mmn(_flags(write_tb=True, write_rmn=True, tb_position=True))
    assert _needs_mmn(_flags(gyrotropic=True))


def test_needs_uHu():
    assert not _needs_uHu(_flags(berry=True, berry_task="ahc"), _Win())
    assert _needs_uHu(_flags(berry=True, berry_task="morb"), _Win())
    assert not _needs_uHu(_flags(gyrotropic=True), _Win())
    assert _needs_uHu(_flags(gyrotropic=True), _Win(eval_K=True))


# ==================================================
@pytest.mark.parametrize("seedname, atol", [("ch4_sl", 1e-6), ("graphene_pz", 0.03)])
def test_postcw_uses_symmetrized_hamiltonian(multipie_model, make_case, seedname, atol):
    """
    postcw gives the symmetrized H(R) in the order of ket_amn to the responses.
    ch4_sl: explicit ket_amn, in an order different from that of the SAMBs. graphene_pz: ket_amn = auto.
    """
    extra = (
        "write_info_data = true\nuse_tb_approximation = true\nsymmetrization = true\n"
        f"mp_outdir = ./{seedname}\nmp_seedname = {seedname}\nket_amn = {KET_AMN[seedname]}"
    )
    mpdir = multipie_model(os.path.join(EXAMPLES_DIR, seedname, f"{seedname}.py"), seedname)
    workdir = make_case(seedname, extra=extra)
    (workdir / seedname).mkdir()
    shutil.copy(mpdir / seedname / f"{seedname}.pkl", workdir / seedname)

    cw_creator(seedname)
    _, data, samb_info = CWModel.read_info_data(f"{seedname}.hdf5")
    res, _ = analyzer(seedname)

    assert len(samb_info["ket"]) == len(data["Hr"][0])
    Hr = np.array(data["Hr"])
    np.testing.assert_allclose(res["HH_R"], Hr, rtol=0, atol=atol)
    assert np.abs(res["HH_R"] - Hr).max() > 0  # not the Hamiltonian before the symmetrization
