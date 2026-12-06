import datetime
import os

from symclosestwannier import __version__
from symclosestwannier.util.header import cwin_info


# ==================================================
def cw_open_msg():
    dt_now = datetime.datetime.now()
    now = dt_now.strftime("%Y/%m/%d %H:%M:%S")

    msg = f"""
             +---------------------------------------------------+
             |                                                   |
             |                SymClosestWannier                  |
             |                                                   |
             +---------------------------------------------------+
             |                                                   |
             |         Welcome to the Symmetry-Adapted           |
             |        Closest Wannier Tight-Binding code         |
             |    https://github.com/CMT-MU/SymClosestWannier    |
             |                                                   |
             |                                                   |
             |        SymClosestWannier Developer Group:         |
             |          Rikuto Oiwa      (RIKEN)                 |
             |          Hiroaki Kusunose (Meiji Univ.)           |
             |                                                   |
             |    For more detailed information,                 |
             |    please check the code documentation and the    |
             |    README on the GitHub page of the code          |
             |                                                   |
             |  Please cite                                      |
             |                                                   |
             |  [ref] "Symmetry-adapted closest Wannier modeling |
             |         based on complete multipole basis set"    |
             |        Rikuto Oiwa, Akane Inda, Satoru Hayami,    |
             |        Takuya Nomoto, Ryotaro Arita,              |
             |        Hiroaki Kusunose,                          |
             |        Phys. Rev. B 112, 035116 (2025)            |
             |                                                   |
             |  in any publications arising from the use of      |
             |  this code. For the method please cite            |
             |                                                   |
             |  [ref] "Closest Wannier functions to              |
             |         a given set of localized orbitals"        |
             |         Taisuke Ozaki,                            |
             |         Phys. Rev. B 110, 125115, (2024).         |
             |                                                   |
             |  [ref] "Symmetry-adapted modeling for             |
             |         molecules and crystals"                   |
             |  Hiroaki Kusunose, Rikuto Oiwa, and Satoru Hayami |
             |         Phys. Rev. B 107, 195118 (2023)           |
             |                                                   |
             |                                                   |
             | Copyright (c) 2023-                               |
             |     The SymClosestWannier Developer Group and     |
             |        individual contributors                    |
             |                                                   |
             |         Release: {__version__:<33}|
             |                                                   |
             | This program is free software; you can            |
             | redistribute it and/or modify it under the terms  |
             | of the GNU General Public License as published by |
             | the Free Software Foundation; either version 2 of |
             | the License, or (at your option) any later version|
             |                                                   |
             | This program is distributed in the hope that it   |
             | will be useful, but WITHOUT ANY WARRANTY; without |
             | even the implied warranty of MERCHANTABILITY or   |
             | FITNESS FOR A PARTICULAR PURPOSE. See the GNU     |
             | General Public License for more details.          |
             |                                                   |
             | You should have received a copy of the GNU General|
             | Public License along with this program; if not,   |
             | write to the Free Software Foundation, Inc.,      |
             | 675 Mass Ave, Cambridge, MA 02139, USA.           |
             |                                                   |
             +---------------------------------------------------+
             |    Execution started on {now}       |
             +---------------------------------------------------+
    """

    return msg


# ==================================================
def cw_start_msg(seedname):
    msg = f"""

*----------------------------------------------------------------------------*
       Starting a new SymClosestWannier calculation of ''{seedname}''
*----------------------------------------------------------------------------*

"""

    return msg


# ==================================================
def cw_end_msg():
    msg = """

*----------------------------------------------------------------------------*
                             cw_model: All done
*----------------------------------------------------------------------------*

"""

    return msg


# ==================================================
def cw_start_output_msg():
    msg = """

*----------------------------------------------------------------------------*
                               Output results
*----------------------------------------------------------------------------*

"""

    return msg


# ==================================================
def cw_end_output_msg():
    msg = """

*----------------------------------------------------------------------------*
                              Output: All done
*----------------------------------------------------------------------------*

"""

    return msg


# ==================================================
def system_msg(cwi):
    A = cwi["A"]
    B = cwi["B"]
    V = cwi["unit_cell_volume"]

    atoms_frac = cwi["atoms_frac"]
    atoms_cart = cwi["atoms_cart"]

    mp_grid = cwi["mp_grid"]
    num_k = cwi["num_k"]

    msg = f"""

                                   ------
                                   SYSTEM
                                   ------

                            Lattice Vectors (Ang)
                a_1    {'{:>.6f}'.format(A[0][0])}   {'{:>.6f}'.format(A[0][1])}   {'{:>.6f}'.format(A[0][2])}
                a_2    {'{:>.6f}'.format(A[1][0])}   {'{:>.6f}'.format(A[1][1])}   {'{:>.6f}'.format(A[1][2])}
                a_3    {'{:>.6f}'.format(A[2][0])}   {'{:>.6f}'.format(A[2][1])}   {'{:>.6f}'.format(A[2][2])}

                Unit Cell Volume:      {'{:>.5f}'.format(V)}  (Ang^3)

                      Reciprocal-Space Vectors (Ang^-1)
                b_1    {'{:>.6f}'.format(B[0][0])}   {'{:>.6f}'.format(B[0][1])}   {'{:>.6f}'.format(B[0][2])}
                b_2    {'{:>.6f}'.format(B[1][0])}   {'{:>.6f}'.format(B[1][1])}   {'{:>.6f}'.format(B[1][2])}
                b_3    {'{:>.6f}'.format(B[2][0])}   {'{:>.6f}'.format(B[2][1])}   {'{:>.6f}'.format(B[2][2])}

    """

    msg += """
*----------------------------------------------------------------------------*
|   Site       Fractional Coordinate          Cartesian Coordinate (Ang)     |
+----------------------------------------------------------------------------+
    """

    msg += "".join(
        [
            f"""
  {X}   {i}   {'{:>.5f}'.format(vf[0])}   {'{:>.5f}'.format(vf[1])}   {'{:>.5f}'.format(vf[2])}    |    {'{:>.5f}'.format(vc[0])}   {'{:>.5f}'.format(vc[1])}   {'{:>.5f}'.format(vc[2])}
    """
            for ((X, i), vf), vc in zip(atoms_frac.items(), atoms_cart.values())
        ]
    )

    msg += """
*----------------------------------------------------------------------------*
"""

    msg += f"""

                                ------------
                                K-POINT GRID
                                ------------

              Grid size =  {mp_grid[0]} x {mp_grid[1]} x {mp_grid[2]}      Total points = {num_k}
"""

    return msg


def relative_outdir(cwi, key):
    """
    outdir or mp_outdir relative to the directory of seedname.cwin, as written to seedname.cwout and seedname.hdf5,
    so that the outputs do not contain the absolute path of the directory where they were created.

    Args:
        cwi (dict): input parameters with the absolute outdir/mp_outdir and cwin_dir.
        key (str): "outdir" or "mp_outdir".

    Returns:
        str: relative path (unchanged if cwin_dir is not known).
    """
    v = cwi[key]
    cwin_dir = cwi.get("cwin_dir")
    if cwin_dir is None or not os.path.isabs(v):
        return v

    return os.path.relpath(v, cwin_dir)


# ==================================================
def cwin_msg(cwi):

    label_width = 35
    value_width = 36

    msg = """
                               --------------
                               CLOSESTWANNIER
                               --------------
    """

    msg += "\n*----------------------------------------------------------------------------*\n"

    for k in cwin_info.keys():
        if cwi[k] == None:
            continue
        if k == "ket_amn":
            msg += f"| {k:<{label_width}} : {"":>{value_width}} |\n"
            for ket in cwi[k]:
                msg += f"| {"":<{label_width}}   {str(ket):>{value_width}} |\n"
        elif k in ("outdir", "mp_outdir"):
            msg += f"| {k:<{label_width}} : {relative_outdir(cwi, k):>{value_width}} |\n"
        else:
            msg += f"| {k:<{label_width}} : {str(cwi[k]):>{value_width}} |\n"

    msg += "*----------------------------------------------------------------------------*"

    return msg


# ==================================================
def cw_start_msg_w90(seedname):
    msg = f"""

*----------------------------------------------------------------------------*
     Starting a new calculation of ''{seedname}'' from Wannier90 output
*----------------------------------------------------------------------------*

"""

    return msg


# ==================================================
def cw_start_set_operators_msg():
    msg = f"""

*----------------------------------------------------------------------------*
                             Setting operators
*----------------------------------------------------------------------------*

"""

    return msg


# ==================================================
def cw_end_set_operators_msg():
    msg = f"""

*----------------------------------------------------------------------------*
                         Setting operators: All done
*----------------------------------------------------------------------------*

"""

    return msg


# ==================================================
def cw_start_response_msg():
    msg = """

*----------------------------------------------------------------------------*
                                cw_response
*----------------------------------------------------------------------------*

"""

    return msg


# ==================================================
def cw_end_response_msg():
    msg = """

*----------------------------------------------------------------------------*
                            cw_response: All done
*----------------------------------------------------------------------------*

"""

    return msg


# ==================================================
def cw_start_expectation_msg():
    msg = """

*----------------------------------------------------------------------------*
                                cw_expectation
*----------------------------------------------------------------------------*

"""

    return msg


# ==================================================
def cw_end_expectation_msg():
    msg = """

*----------------------------------------------------------------------------*
                            cw_expectation: All done
*----------------------------------------------------------------------------*

"""

    return msg


# ==================================================
def cw_start_band_msg():
    msg = """

*----------------------------------------------------------------------------*
                                   cw_band
*----------------------------------------------------------------------------*

"""

    return msg


# ==================================================
def cw_end_band_msg():
    msg = """

*----------------------------------------------------------------------------*
                              cw_band: All done
*----------------------------------------------------------------------------*

"""

    return msg


# ==================================================
def postcw_end_msg():
    msg = """

*----------------------------------------------------------------------------*
                              postcw: All done
*----------------------------------------------------------------------------*

"""

    return msg
