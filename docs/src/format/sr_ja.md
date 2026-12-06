---
orphan: true
---

# seedname_sr.dat.cw

英語版は[こちら](sr.md)です。

- 実空間の重なり行列の要素
- ヘッダ（Wannier90 の `seedname_hr.dat` と同じ）：日付、num_wann、nrpts（格子点の数）、各格子点の縮重度（1 行に 15 個）。
- n1 n2 n3 a b re(S_{ab}(R)) im(S_{ab}(R))
    - $S_{ab}(R)$：$\langle \phi_{a}(0)|\phi_{b}(R)\rangle$。
    - $\phi_{a}(R)$：直交化していない擬原子軌道。
    - R = (n1,n2,n3)：格子点（結晶座標、nj は整数）。
