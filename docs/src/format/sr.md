# seedname_sr.dat.cw

A Japanese version is [here](sr_ja.md).

- Overlap matrix elements in real-space
- header (as `seedname_hr.dat` of Wannier90): the date, num_wann, nrpts (number of lattice points), and the degeneracy of each lattice point (15 in a line).
- n1 n2 n3 a b re(S_{ab}(R)) im(S_{ab}(R))
    - $S_{ab}(R)$ : $\langle \phi_{a}(0)|\phi_{b}(R)\rangle$.
    - $\phi_{a}(R)$ : non-orthogonalized pseudo atomic orbital.
    - R = (n1,n2,n3) : lattice points (crystal coordinate, nj: integer).
