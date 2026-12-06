---
orphan: true
---

# seedname_hr.dat.cw

英語版は[こちら](hr.md)です。

- 実空間のハミルトニアンの行列要素
- ヘッダ（Wannier90 の `seedname_hr.dat` と同じ）：日付、num_wann、nrpts（格子点の数）、各格子点の縮重度（1 行に 15 個）。
- n1 n2 n3 a b re(H_{ab}(R)) im(H_{ab}(R))
    - $H_{ab}(R)$：$\langle \phi_{a}(0)|H|\phi_{b}(R)\rangle$。
    - $\phi_{a}(R)$：直交化した擬原子軌道。
    - R = (n1,n2,n3)：格子点（結晶座標、nj は整数）。
