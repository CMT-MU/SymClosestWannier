# seedname_hr.dat.cw

A Japanese version is [here](hr_ja.md).

- Hamiltonian matrix elements in real-space
- header (as `seedname_hr.dat` of Wannier90): the date, num_wann, nrpts (number of lattice points), and the degeneracy of each lattice point (15 in a line).
- n1 n2 n3 a b re(H_{ab}(R)) im(H_{ab}(R))
    - $H_{ab}(R)$ : $\langle \phi_{a}(0)|H|\phi_{b}(R)\rangle$.
    - $\phi_{a}(R)$ : orthogonalized pseudo atomic orbital.
    - R = (n1,n2,n3) : lattice points (crystal coordinate, nj: integer).
