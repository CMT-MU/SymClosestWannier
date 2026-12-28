"""
symmetrization with the SAMB of the model inputs of others/examples, created with the installed MultiPie: the symmetrized Hamiltonian
seedname_hr_sym.dat.cw has the same eigenvalues as seedname_hr.dat.cw within the truncation of the model.
"""

import os
import shutil

import numpy as np
import pytest
from multipie import MaterialModel

from symclosestwannier.cw.cw_creator import cw_creator
from symclosestwannier.util.utility import ket_samb_list

from conftest import EXAMPLES_DIR, read_hr_dat
from test_write_tb import read_tb_dat

KET_AMN = {
    "ch4_sl": "[[C,1,0,s],[C,1,1,pz],[C,1,1,px],[C,1,1,py],[H,1,0,s],[H,2,0,s],[H,4,0,s],[H,3,0,s]]",
    "graphene_pz": "auto",
}


# ==================================================
def read_hr_sym_dat(filename, tmp_path):
    """
    read seedname_hr_sym.dat.cw, which has a header before the hr.dat format.
    """
    with open(filename) as fp:
        lines = fp.readlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("# written"))
    body = tmp_path / "hr_sym.dat"
    body.write_text("".join(lines[start:]))

    return read_hr_dat(str(body))


# ==================================================
def eigenvalues(ndegen, irvec, Hr, k):
    phase = np.exp(2j * np.pi * k @ irvec.T) / ndegen
    return np.linalg.eigvalsh(np.einsum("kr,rmn->kmn", phase, Hr))


# ==================================================
@pytest.mark.parametrize("seedname, atol", [("ch4_sl", 1e-6), ("graphene_pz", 0.03)])
def test_symmetrized_hamiltonian(multipie_model, make_case, tmp_path, seedname, atol):
    """
    ch4_sl: H(0) is fully symmetric, so the eigenvalues agree.
    graphene_pz: the SAMBs cover up to the 20th neighbor, the rest of H(R) is dropped (max. deviation 18 meV).
    """
    extra = f"write_hr = true\nsymmetrization = true\nmp_outdir = ./{seedname}\nmp_seedname = {seedname}\nket_amn = {KET_AMN[seedname]}"
    mpdir = multipie_model(os.path.join(EXAMPLES_DIR, seedname, f"{seedname}.py"), seedname)
    workdir = make_case(seedname, extra=extra)
    (workdir / seedname).mkdir()
    shutil.copy(mpdir / seedname / f"{seedname}.pkl", workdir / seedname)

    cw_creator(seedname)

    hr = read_hr_dat(str(workdir / f"{seedname}_hr.dat.cw"))
    hr_sym = read_hr_sym_dat(workdir / seedname / f"{seedname}_hr_sym.dat.cw", tmp_path)

    k = np.random.default_rng(0).random((20, 3))
    np.testing.assert_allclose(eigenvalues(*hr_sym, k), eigenvalues(*hr, k), rtol=0, atol=atol)


# ==================================================
def test_write_tb_with_symmetrization(multipie_model, make_case, tmp_path):
    """
    seedname_tb_sym.dat.cw has H(R) of seedname_hr_sym.dat.cw, and r(R) of seedname_tb.dat.cw in the ket order of the SAMBs.
    (tb_position = true, since the examples have no seedname.mmn. The order of ket_amn differs from that of the SAMBs.)
    """
    seedname = "ch4_sl"
    extra = (
        "write_hr = true\nwrite_tb = true\ntb_position = true\nsymmetrization = true\n"
        f"mp_outdir = ./{seedname}\nmp_seedname = {seedname}\nket_amn = {KET_AMN[seedname]}"
    )
    mpdir = multipie_model(os.path.join(EXAMPLES_DIR, seedname, f"{seedname}.py"), seedname)
    workdir = make_case(seedname, extra=extra)
    (workdir / seedname).mkdir()
    shutil.copy(mpdir / seedname / f"{seedname}.pkl", workdir / seedname)

    cw_creator(seedname)

    _, ndegen, irvec, _, Ar = read_tb_dat(workdir / f"{seedname}_tb.dat.cw")
    _, ndegen_sym, irvec_sym, Hr_sym, Ar_sym = read_tb_dat(workdir / seedname / f"{seedname}_tb_sym.dat.cw")
    np.testing.assert_array_equal(irvec_sym, irvec)
    np.testing.assert_array_equal(ndegen_sym, ndegen)

    _, irvec_hr, Hr = read_hr_sym_dat(workdir / seedname / f"{seedname}_hr_sym.dat.cw", tmp_path)
    np.testing.assert_array_equal(irvec_sym, irvec_hr)
    np.testing.assert_allclose(Hr_sym, Hr, rtol=0, atol=1e-7)

    ket_amn = [ket.split(",") for ket in KET_AMN[seedname][2:-2].split("],[")]
    mm = MaterialModel(topdir=str(workdir))
    mm.load(seedname)
    ket_samb = [[str(x) for x in ket] for ket in ket_samb_list(mm)]
    idx = [ket_amn.index(ket) for ket in ket_samb]
    assert idx != sorted(idx)
    np.testing.assert_allclose(Ar_sym, Ar[:, :, idx][:, :, :, idx], rtol=0, atol=1e-7)
    assert len(np.unique(np.diagonal(Ar_sym[:, np.flatnonzero((irvec == 0).all(axis=1))[0]], axis1=1, axis2=2).T, axis=0)) == 5
